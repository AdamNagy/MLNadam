from contextlib import contextmanager
from datetime import datetime, timezone
import os
from pathlib import Path
import shutil
import sqlite3
import subprocess
import sys
from uuid import uuid4

import psutil

from .model_catalog import MODELS_DIR, load_model, resolve_model
from .training_dataset import read_dataset
from .training_schemas import TrainingJob, TrainingRequest

TRAINING_DIR = Path(__file__).resolve().parents[1] / "training-runs"


class TrainingConflict(ValueError):
    pass


@contextmanager
def job_database(runs_dir: Path):
    runs_dir.mkdir(parents=True, exist_ok=True)
    connection = sqlite3.connect(runs_dir / "jobs.sqlite3", timeout=30)
    connection.row_factory = sqlite3.Row
    try:
        connection.execute(
            "CREATE TABLE IF NOT EXISTS jobs "
            "(id TEXT PRIMARY KEY, data TEXT NOT NULL, pid INTEGER, process_started REAL)"
        )
        # Serializes starts/publishing across requests, workers, and API restarts.
        connection.execute("BEGIN IMMEDIATE")
        with connection:
            yield connection
    finally:
        connection.close()


def save_job(connection: sqlite3.Connection, job: TrainingJob) -> None:
    connection.execute("UPDATE jobs SET data = ? WHERE id = ?", (job.model_dump_json(), job.id))


def read_job(connection: sqlite3.Connection, job_id: str) -> TrainingJob:
    record = connection.execute("SELECT * FROM jobs WHERE id = ?", (job_id,)).fetchone()
    if record is None:
        raise LookupError("Training job not found.")
    job = TrainingJob.model_validate_json(record["data"])
    if job.status == "running":
        alive = False
        if record["pid"] is not None:
            try:
                process = psutil.Process(record["pid"])
                alive = (
                    process.create_time() == record["process_started"]
                    and process.is_running()
                    and process.status() != psutil.STATUS_ZOMBIE
                )
            except psutil.NoSuchProcess:
                pass
        if not alive:
            job.status = "failed"
            job.error = "Training process stopped unexpectedly. See the training log."
            save_job(connection, job)
    return job


def list_jobs() -> list[TrainingJob]:
    with job_database(TRAINING_DIR) as connection:
        ids = connection.execute("SELECT id FROM jobs ORDER BY rowid DESC").fetchall()
        return [read_job(connection, record["id"]) for record in ids]


def start_training(request: TrainingRequest) -> TrainingJob:
    source = resolve_model(request.model_name)
    if load_model(source).task != "classify":
        raise ValueError("Training is only supported for classification models.")
    dataset_root, _ = read_dataset(request.dataset)

    with job_database(TRAINING_DIR) as connection:
        for record in connection.execute("SELECT id FROM jobs").fetchall():
            if read_job(connection, record["id"]).status == "running":
                raise TrainingConflict("A training job is already running.")
        job = TrainingJob(
            id=uuid4().hex, request=request, created_at=datetime.now(timezone.utc).isoformat()
        )
        job_dir = TRAINING_DIR / job.id
        job_dir.mkdir()
        # Snapshot weights so inference and later replacements cannot change this run.
        shutil.copyfile(source, job_dir / "base.pt")
        connection.execute(
            "INSERT INTO jobs (id, data) VALUES (?, ?)", (job.id, job.model_dump_json())
        )
        environment = {
            **os.environ,
            "PYTHONUNBUFFERED": "1",
            "PYTHONIOENCODING": "utf-8",
            "YOLO_AUTOINSTALL": "false",
            "YOLO_OFFLINE": "true",
        }
        try:
            with (job_dir / "training.log").open("wb") as log:
                process = subprocess.Popen(
                    [
                        sys.executable, "-B", "-m", "src.training_worker",
                        str(TRAINING_DIR), job.id, str(dataset_root.parent),
                    ],
                    cwd=Path(__file__).resolve().parents[1],
                    env=environment,
                    stdout=log,
                    stderr=subprocess.STDOUT,
                )
            connection.execute(
                "UPDATE jobs SET pid = ?, process_started = ? WHERE id = ?",
                (process.pid, psutil.Process(process.pid).create_time(), job.id),
            )
        except (OSError, psutil.NoSuchProcess) as exc:
            job.status = "failed"
            job.error = f"Unable to start training: {exc}"
            save_job(connection, job)
        return job


def get_job(job_id: str) -> TrainingJob:
    with job_database(TRAINING_DIR) as connection:
        return read_job(connection, job_id)


def get_log(job_id: str) -> str:
    job = get_job(job_id)
    log_path = TRAINING_DIR / job.id / "training.log"
    if not log_path.exists() and job.status == "failed":
        return job.error or "Training failed before a log could be created."
    with log_path.open("rb") as log:
        log.seek(0, os.SEEK_END)
        log.seek(max(0, log.tell() - 16000))
        return log.read().decode("utf-8", errors="replace")


def publish_job(job_id: str, name: str) -> TrainingJob:
    with job_database(TRAINING_DIR) as connection:
        job = read_job(connection, job_id)
        if job.status != "completed":
            raise TrainingConflict("Only a completed job can be published.")
        if job.published_model is not None:
            raise TrainingConflict("This job has already been published.")
        checkpoint = TRAINING_DIR / job.id / "run" / "weights" / "best.pt"
        destination = MODELS_DIR / f"{name}.pt"
        if destination.exists():
            raise TrainingConflict("A model with that name already exists.")

        temporary = MODELS_DIR / f".publish-{uuid4().hex}.tmp"
        try:
            shutil.copyfile(checkpoint, temporary)
            # Linking a complete file publishes atomically, without overwriting.
            try:
                os.link(temporary, destination)
            except FileExistsError as exc:
                raise TrainingConflict("A model with that name already exists.") from exc
        finally:
            temporary.unlink(missing_ok=True)
        job.published_model = destination.name
        save_job(connection, job)
        return job
