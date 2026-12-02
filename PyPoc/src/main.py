from pathlib import Path

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from .model_catalog import (
    MODELS_DIR,
    ModelNotFoundError,
    list_model_details,
    list_model_filenames,
    load_model,
)
from .model_export import export_to_onnx
from .prediction import InvalidImageError, UnsupportedTaskError, decode_image, detect, predict
from .schemas import DetectionResponse, ModelDetails, PredictionResponse
from .training_routes import router as training_router

WEB_DIR = Path(__file__).resolve().parent / "web"
app = FastAPI(title="YOLO Testing API", version="1.0")
app.mount("/static", StaticFiles(directory=WEB_DIR), name="static")
app.include_router(training_router)

default_model = load_model(MODELS_DIR / "yolo26n.pt")


@app.get("/", include_in_schema=False)
def model_tester() -> FileResponse:
    return FileResponse(WEB_DIR / "index.html")


@app.get("/models")
def get_models() -> dict[str, list[str]]:
    return {"models": list_model_filenames()}


@app.get("/models/details")
def get_model_details() -> dict[str, list[ModelDetails]]:
    return {"models": list_model_details()}


class ExportRequest(BaseModel):
    model_name: str


class ExportResponse(BaseModel):
    onnx_file: str
    reused: bool


@app.post("/export")
def export_model(request: ExportRequest) -> ExportResponse:
    try:
        path, reused = export_to_onnx(request.model_name)
    except ModelNotFoundError as exc:
        raise HTTPException(
            status_code=404, detail="Model not found. See GET /models for available models."
        ) from exc

    return ExportResponse(onnx_file=path.name, reused=reused)


@app.post("/detect")
def detect_objects(file: UploadFile = File(...)) -> DetectionResponse:
    try:
        image = decode_image(file.file.read())
    except InvalidImageError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    return detect(default_model, image, file.filename)


@app.post("/predict")
def predict_image(model_name: str = Form(...), file: UploadFile = File(...)) -> PredictionResponse:
    try:
        return predict(model_name, file.file.read(), file.filename)
    except ModelNotFoundError as exc:
        raise HTTPException(
            status_code=404, detail="Model not found. See GET /models for available models."
        ) from exc
    except InvalidImageError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except UnsupportedTaskError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc