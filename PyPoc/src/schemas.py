from typing import Annotated, Literal

from pydantic import BaseModel, Field

YoloTask = Literal["detect", "classify", "segment", "semantic", "pose", "obb", "depth"]


class ModelDetails(BaseModel):
    name: str
    task: YoloTask


class BoundingBox(BaseModel):
    x1: float
    y1: float
    x2: float
    y2: float


class Detection(BaseModel):
    class_name: str = Field(serialization_alias="class")
    confidence: float
    box: BoundingBox


class DetectionResponse(BaseModel):
    filename: str | None
    count: int
    detections: list[Detection]


class ImageSize(BaseModel):
    width: int
    height: int


class PredictionMetadata(BaseModel):
    model_name: str
    image: ImageSize


class DetectionPrediction(DetectionResponse, PredictionMetadata):
    task: Literal["detect"] = "detect"


class ClassificationScore(BaseModel):
    class_id: int
    class_name: str = Field(serialization_alias="class")
    confidence: float


class ClassificationPrediction(PredictionMetadata):
    task: Literal["classify"] = "classify"
    filename: str | None
    classifications: list[ClassificationScore]


class PoseKeypoint(BaseModel):
    x: float
    y: float
    confidence: float | None


class PoseInstance(Detection):
    keypoints: list[PoseKeypoint]


class PosePrediction(PredictionMetadata):
    task: Literal["pose"] = "pose"
    filename: str | None
    count: int
    poses: list[PoseInstance]


PredictionResponse = Annotated[
    DetectionPrediction | ClassificationPrediction | PosePrediction,
    Field(discriminator="task"),
]
