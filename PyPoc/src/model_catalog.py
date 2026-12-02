from functools import lru_cache
from pathlib import Path

from ultralytics import YOLO

from .schemas import ModelDetails

MODELS_DIR = Path(__file__).resolve().parents[1] / "models"


class ModelNotFoundError(LookupError):
    pass


def list_model_filenames() -> list[str]:
    return sorted(
        path.name
        for path in MODELS_DIR.iterdir()
        if path.suffix.lower() == ".pt" and path.is_file()
    )


def resolve_model(model_name: str) -> Path:
    filename = model_name if model_name.lower().endswith(".pt") else f"{model_name}.pt"
    if filename not in list_model_filenames():
        raise ModelNotFoundError(model_name)

    path = MODELS_DIR / filename
    if path.resolve().parent != MODELS_DIR.resolve():
        raise ModelNotFoundError(model_name)
    return path


@lru_cache(maxsize=4)
def load_model(path: Path) -> YOLO:
    return YOLO(str(path))


def list_model_details() -> list[ModelDetails]:
    models = []
    for filename in list_model_filenames():
        try:
            path = resolve_model(filename)
        except ModelNotFoundError:
            continue
        models.append(ModelDetails(name=filename, task=load_model(path).task))
    return models
