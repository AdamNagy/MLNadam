import hashlib
from pathlib import Path, PurePosixPath
import re
import shutil

import cv2
from pydantic import ValidationError

from .prediction import InvalidImageError, decode_image
from .training_schemas import DatasetDetails, DatasetManifest, SimpleName

DATASETS_DIR = Path(__file__).resolve().parents[1] / "datasets"


class DatasetError(ValueError):
    pass


def read_dataset(name: str, datasets_dir: Path | None = None) -> tuple[Path, DatasetManifest]:
    datasets_dir = datasets_dir if datasets_dir is not None else DATASETS_DIR
    if not re.fullmatch(SimpleName, name):
        raise DatasetError("Invalid dataset name.")
    root = (datasets_dir / name).resolve()
    if root.parent != datasets_dir.resolve() or not root.is_dir():
        raise DatasetError("Dataset folder not found.")
    manifest_path = root / "labels.json"
    if not manifest_path.is_file() or manifest_path.resolve().parent != root:
        raise DatasetError("The dataset needs a labels.json file.")
    try:
        manifest = DatasetManifest.model_validate_json(manifest_path.read_text(encoding="utf-8"))
    except ValidationError as exc:
        raise DatasetError(f"Invalid labels.json: {exc}") from exc

    classes = {"train": set(), "val": set()}
    seen_paths = set()
    seen_content: dict[str, str] = {}
    for entry in manifest.images:
        path = image_path(root, entry.file)
        if path in seen_paths:
            raise DatasetError(f"Image listed more than once: {entry.file}")
        seen_paths.add(path)
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        if digest in seen_content and seen_content[digest] != entry.split:
            raise DatasetError(f"Identical image occurs in both train and val: {entry.file}")
        seen_content[digest] = entry.split
        classes[entry.split].add(entry.label)

    if len(classes["train"]) < 2:
        raise DatasetError("At least two classes are required.")
    if classes["train"] != classes["val"]:
        raise DatasetError("Every class needs at least one train image and one val image.")
    return root, manifest


def image_path(root: Path, filename: str) -> Path:
    relative = PurePosixPath(filename)
    if not filename or "\\" in filename or ":" in filename or relative.is_absolute() or ".." in relative.parts:
        raise DatasetError(f"Use a relative image path with / separators: {filename}")
    path = root.joinpath(*relative.parts).resolve()
    if not path.is_relative_to(root) or not path.is_file():
        raise DatasetError(f"Image not found inside the dataset: {filename}")
    return path


def describe_dataset(name: str) -> DatasetDetails:
    try:
        _, manifest = read_dataset(name)
    except (DatasetError, OSError, UnicodeError) as exc:
        return DatasetDetails(name=name, error=str(exc))
    return DatasetDetails(
        name=name,
        classes=sorted({entry.label for entry in manifest.images}),
        train_count=sum(entry.split == "train" for entry in manifest.images),
        val_count=sum(entry.split == "val" for entry in manifest.images),
    )


def list_datasets() -> list[DatasetDetails]:
    if not DATASETS_DIR.exists():
        return []
    return [
        describe_dataset(path.name)
        for path in sorted(DATASETS_DIR.iterdir())
        if path.is_dir()
    ]


def prepare_dataset(name: str, destination: Path, datasets_dir: Path | None = None) -> None:
    root, manifest = read_dataset(name, datasets_dir)
    destination.mkdir()
    shutil.copyfile(root / "labels.json", destination / "labels.json")
    for index, entry in enumerate(manifest.images):
        source = image_path(root, entry.file)
        target = destination / entry.split / entry.label / f"{index:06d}.png"
        target.parent.mkdir(parents=True, exist_ok=True)
        try:
            image = decode_image(source.read_bytes())
            success, encoded = cv2.imencode(".png", image)
            if not success:
                raise DatasetError(f"Cannot encode image {entry.file}.")
        except (InvalidImageError, cv2.error) as exc:
            raise DatasetError(f"Cannot decode image {entry.file}: {exc}") from exc
        target.write_bytes(encoded.tobytes())
