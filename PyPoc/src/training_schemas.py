from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

SimpleName = r"^[A-Za-z0-9][A-Za-z0-9_-]{0,63}$"


class LabeledImage(BaseModel):
    model_config = ConfigDict(extra="forbid")

    file: str
    label: str = Field(pattern=SimpleName)
    split: Literal["train", "val"]


class DatasetManifest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    images: list[LabeledImage] = Field(min_length=1)


class DatasetDetails(BaseModel):
    name: str
    classes: list[str] = Field(default_factory=list)
    train_count: int = 0
    val_count: int = 0
    error: str | None = None


class TrainingRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    model_name: str
    dataset: str = Field(pattern=SimpleName)
    epochs: int = Field(default=20, ge=1, le=100)
    imgsz: int = Field(default=224, ge=32, le=512, multiple_of=32)
    head_only: bool = True


class TrainingJob(BaseModel):
    id: str
    status: Literal["running", "completed", "failed"] = "running"
    request: TrainingRequest
    created_at: str
    epoch: int = 0
    top1: float | None = None
    top5: float | None = None
    error: str | None = None
    published_model: str | None = None


class PublishRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    name: str = Field(pattern=SimpleName)
