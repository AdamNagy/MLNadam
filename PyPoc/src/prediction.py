from threading import Lock

import cv2
import numpy as np
from ultralytics import YOLO
from ultralytics.engine.results import Results

from .model_catalog import load_model, resolve_model
from .schemas import (
    BoundingBox,
    ClassificationPrediction,
    ClassificationScore,
    Detection,
    DetectionPrediction,
    DetectionResponse,
    ImageSize,
    PoseInstance,
    PoseKeypoint,
    PosePrediction,
    PredictionResponse,
)

_prediction_lock = Lock()


class InvalidImageError(ValueError):
    pass


class UnsupportedTaskError(ValueError):
    pass


def decode_image(contents: bytes) -> np.ndarray:
    if contents:
        try:
            image = cv2.imdecode(np.frombuffer(contents, np.uint8), cv2.IMREAD_COLOR)
        except cv2.error as exc:
            raise InvalidImageError("The uploaded file could not be decoded as an image.") from exc
        if image is not None:
            return image
    raise InvalidImageError("The uploaded file could not be decoded as an image.")


def run_inference(model: YOLO, image: np.ndarray) -> Results:
    with _prediction_lock:
        return model.predict(image, stream=False, verbose=False)[0]


def format_detections(result: Results) -> list[Detection]:
    if result.boxes is None:
        raise RuntimeError("Detection model did not return bounding boxes.")
    detections = []
    for box in result.boxes:
        x1, y1, x2, y2 = (round(coord, 2) for coord in box.xyxy[0].tolist())
        detections.append(Detection(
            class_name=result.names[int(box.cls[0])],
            confidence=round(float(box.conf[0]), 2),
            box=BoundingBox(x1=x1, y1=y1, x2=x2, y2=y2),
        ))

    return detections


def detect(model: YOLO, image: np.ndarray, filename: str | None) -> DetectionResponse:
    detections = format_detections(run_inference(model, image))
    return DetectionResponse(filename=filename, count=len(detections), detections=detections)


def classify(model: YOLO, image: np.ndarray) -> list[ClassificationScore]:
    result = run_inference(model, image)
    probs = result.probs
    if probs is None:
        raise RuntimeError("Classification model did not return class probabilities.")
    return [
        ClassificationScore(
            class_id=class_id,
            class_name=result.names[class_id],
            confidence=confidence,
        )
        for class_id, confidence in zip(probs.top5, probs.top5conf.tolist(), strict=True)
    ]


def estimate_poses(model: YOLO, image: np.ndarray) -> list[PoseInstance]:
    result = run_inference(model, image)
    keypoints = result.keypoints
    if keypoints is None:
        raise RuntimeError("Pose model did not return keypoints.")

    coordinates = keypoints.xy.tolist()
    confidence = keypoints.conf
    scores = confidence.tolist() if confidence is not None else [
        [None] * len(points) for points in coordinates
    ]
    return [
        PoseInstance(
            class_name=detection.class_name,
            confidence=detection.confidence,
            box=detection.box,
            keypoints=[
                PoseKeypoint(x=x, y=y, confidence=score)
                for (x, y), score in zip(points, point_scores, strict=True)
            ],
        )
        for detection, points, point_scores in zip(
            format_detections(result), coordinates, scores, strict=True
        )
    ]


def predict(model_name: str, contents: bytes, filename: str | None) -> PredictionResponse:
    path = resolve_model(model_name)
    model = load_model(path)
    if model.task not in {"detect", "classify", "pose"}:
        raise UnsupportedTaskError(f"Prediction for '{model.task}' models is not supported yet.")

    image = decode_image(contents)
    height, width = image.shape[:2]
    size = ImageSize(width=width, height=height)
    if model.task == "classify":
        return ClassificationPrediction(
            model_name=path.name, image=size, filename=filename, classifications=classify(model, image)
        )
    if model.task == "pose":
        poses = estimate_poses(model, image)
        return PosePrediction(
            model_name=path.name, image=size, filename=filename, count=len(poses), poses=poses
        )
    detection = detect(model, image, filename)
    return DetectionPrediction(
        model_name=path.name, image=size, filename=filename,
        count=detection.count, detections=detection.detections,
    )
