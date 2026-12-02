from pathlib import Path
from shutil import copyfile
from tempfile import TemporaryDirectory
from threading import Lock

from ultralytics import YOLO

from .model_catalog import MODELS_DIR, resolve_model

ONNX_MODELS_DIR = MODELS_DIR.parent / "onnx-models"
_export_lock = Lock()


def export_to_onnx(model_name: str) -> tuple[Path, bool]:
    """Return the ONNX path and whether an existing export was reused."""
    source = resolve_model(model_name)
    destination = ONNX_MODELS_DIR / source.with_suffix(".onnx").name
    with _export_lock:
        if destination.is_file():
            return destination, True

        ONNX_MODELS_DIR.mkdir(exist_ok=True)
        # Ultralytics writes beside the weights; stage both files before publishing.
        with TemporaryDirectory(dir=ONNX_MODELS_DIR) as staging_dir:
            staged_weights = Path(staging_dir) / source.name
            copyfile(source, staged_weights)
            exported = YOLO(str(staged_weights)).export(format="onnx", simplify=False)
            Path(exported).replace(destination)

    return destination, False
