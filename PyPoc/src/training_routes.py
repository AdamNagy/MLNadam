from fastapi import APIRouter, HTTPException

from .model_catalog import ModelNotFoundError
from .training import TrainingConflict, get_job, get_log, list_jobs, publish_job, start_training
from .training_dataset import list_datasets
from .training_schemas import DatasetDetails, PublishRequest, TrainingJob, TrainingRequest

router = APIRouter(tags=["Training"])


@router.get("/datasets")
def datasets() -> list[DatasetDetails]:
    return list_datasets()


@router.get("/training/jobs")
def training_jobs() -> list[TrainingJob]:
    return list_jobs()


@router.post("/training/jobs", status_code=202)
def create_job(request: TrainingRequest) -> TrainingJob:
    try:
        return start_training(request)
    except ModelNotFoundError as exc:
        raise HTTPException(status_code=404, detail="Base model not found.") from exc
    except TrainingConflict as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@router.get("/training/jobs/{job_id}")
def training_job(job_id: str) -> TrainingJob:
    try:
        return get_job(job_id)
    except LookupError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc


@router.get("/training/jobs/{job_id}/log")
def training_log(job_id: str) -> dict[str, str]:
    try:
        return {"log": get_log(job_id)}
    except LookupError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc


@router.post("/training/jobs/{job_id}/publish")
def publish_training_job(job_id: str, request: PublishRequest) -> TrainingJob:
    try:
        return publish_job(job_id, request.name)
    except LookupError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except TrainingConflict as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc
