from pathlib import Path
import sys
import traceback

import torch
from ultralytics import YOLO
from ultralytics.models.yolo.classify.train import ClassificationTrainer
from ultralytics.nn.modules import Classify

from .training import job_database, read_job, save_job
from .training_dataset import prepare_dataset


def train(runs_dir: Path, job_id: str, datasets_dir: Path) -> None:
    with job_database(runs_dir) as connection:
        job = read_job(connection, job_id)
    job_dir = runs_dir / job.id
    try:
        prepare_dataset(job.request.dataset, job_dir / "dataset", datasets_dir)
        model = YOLO(str(job_dir / "base.pt"))
        if model.task != "classify" or not isinstance(model.model.model[-1], Classify):
            raise ValueError("Training requires a YOLO classification model.")
        freeze = len(model.model.model) - 1 if job.request.head_only else 0

        def progress(trainer: ClassificationTrainer) -> None:
            with job_database(runs_dir) as connection:
                current = read_job(connection, job_id)
                current.epoch = min(trainer.epoch + 1, job.request.epochs)
                current.top1 = float(trainer.metrics["metrics/accuracy_top1"])
                current.top5 = float(trainer.metrics["metrics/accuracy_top5"])
                save_job(connection, current)

        def limit_cpu_threads(_runner: object) -> None:
            torch.set_num_threads(2)

        model.add_callback("on_fit_epoch_end", progress)
        model.add_callback("on_pretrain_routine_end", limit_cpu_threads)
        model.add_callback("on_val_start", limit_cpu_threads)
        metrics = model.train(
            data=str(job_dir / "dataset"), epochs=job.request.epochs,
            imgsz=job.request.imgsz, device="cpu", batch=8, workers=0,
            freeze=freeze, project=str(job_dir), name="run",
            optimizer="AdamW", lr0=0.001, plots=False, seed=0,
        )
        if not (job_dir / "run" / "weights" / "best.pt").is_file():
            raise RuntimeError("Training did not produce a best.pt checkpoint.")
        if metrics is None:
            raise RuntimeError("Training did not return validation metrics.")
        with job_database(runs_dir) as connection:
            current = read_job(connection, job_id)
            current.status = "completed"
            current.top1 = float(metrics.top1)
            current.top5 = float(metrics.top5)
            save_job(connection, current)
    except Exception as exc:
        # The process boundary must persist failures, not leave a job running forever.
        traceback.print_exc()
        with job_database(runs_dir) as connection:
            current = read_job(connection, job_id)
            current.status = "failed"
            current.error = f"{type(exc).__name__}: {exc}"
            save_job(connection, current)
        raise


if __name__ == "__main__":
    train(Path(sys.argv[1]), sys.argv[2], Path(sys.argv[3]))
