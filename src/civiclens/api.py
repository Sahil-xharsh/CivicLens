"""FastAPI text endpoint for research-demo complaint triage."""

from __future__ import annotations

import threading
from io import BytesIO
from pathlib import Path
from typing import Annotated

from fastapi import File, FastAPI, HTTPException, UploadFile
from PIL import Image, UnidentifiedImageError
from pydantic import BaseModel, Field

from civiclens.baseline import TfidfComplaintBaseline, prediction_dict
from civiclens.captioning import BlipCaptioner
from civiclens.data import load_dataset
from civiclens.policy import ReviewPolicy, decision_dict


class ClassifyRequest(BaseModel):
    text: Annotated[str, Field(min_length=1, max_length=5000)]


class ClassifyResponse(BaseModel):
    prediction: dict
    policy: dict
    notice: str


class ImageClassifyResponse(ClassifyResponse):
    caption: str


MAX_IMAGE_BYTES = 8 * 1024 * 1024
MAX_IMAGE_PIXELS = 20_000_000
ALLOWED_IMAGE_TYPES = {"image/jpeg", "image/png", "image/webp"}


def _load_baseline(dataset_path: Path) -> TfidfComplaintBaseline:
    rows = load_dataset(dataset_path)
    train_rows = [row for row in rows if row["split"] == "train"]
    if not train_rows:
        raise RuntimeError("No training rows were found in the dataset.")
    return TfidfComplaintBaseline().fit(train_rows)


def create_app(model=None, *, dataset_path: Path | None = None) -> FastAPI:
    """Create an app; load and fit the baseline on first request by default."""
    app = FastAPI(
        title="CivicLens text triage",
        description="Research demo for complaint classification and human-review suggestions.",
        version="0.1.0",
    )
    resolved_dataset = dataset_path or Path(__file__).resolve().parents[2] / "data" / "processed" / "train_dev.csv"
    model_lock = threading.Lock()
    captioner_lock = threading.Lock()
    active_model = model
    active_captioner = None
    policy = ReviewPolicy()

    def get_model():
        nonlocal active_model
        if active_model is None:
            with model_lock:
                if active_model is None:
                    active_model = _load_baseline(resolved_dataset)
        return active_model

    def get_captioner():
        nonlocal active_captioner
        if active_captioner is None:
            with captioner_lock:
                if active_captioner is None:
                    active_captioner = BlipCaptioner()
        return active_captioner

    @app.get("/health")
    def health() -> dict:
        return {"status": "ok", "model_loaded": active_model is not None}

    @app.post("/classify", response_model=ClassifyResponse)
    def classify(request: ClassifyRequest) -> ClassifyResponse:
        text = request.text.strip()
        if not text:
            raise HTTPException(status_code=422, detail="Complaint text cannot be blank.")
        try:
            predictor = get_model()
            prediction = predictor.predict(text, emergency_threshold=0.55)
        except (OSError, ValueError, RuntimeError) as error:
            raise HTTPException(status_code=503, detail=f"Classifier is unavailable: {error}") from error
        return ClassifyResponse(
            prediction=prediction_dict(prediction),
            policy=decision_dict(policy.decide(prediction)),
            notice=(
                "Research demo only. Predictions are fallible; a suggested route is not an official "
                "assignment, and urgent or dangerous situations need direct human assessment."
            ),
        )

    @app.post("/classify-image", response_model=ImageClassifyResponse)
    def classify_image(file: Annotated[UploadFile, File(description="JPEG, PNG, or WebP image; maximum 8 MB")]) -> ImageClassifyResponse:
        if file.content_type not in ALLOWED_IMAGE_TYPES:
            raise HTTPException(status_code=415, detail="Upload a JPEG, PNG, or WebP image.")
        try:
            content = file.file.read(MAX_IMAGE_BYTES + 1)
            if len(content) > MAX_IMAGE_BYTES:
                raise HTTPException(status_code=413, detail="Image exceeds the 8 MB limit.")
            with Image.open(BytesIO(content)) as probe:
                if probe.format not in {"JPEG", "PNG", "WEBP"}:
                    raise HTTPException(status_code=415, detail="Unsupported image format.")
                if probe.width * probe.height > MAX_IMAGE_PIXELS:
                    raise HTTPException(status_code=413, detail="Image dimensions exceed the 20 megapixel limit.")
                probe.verify()
            with Image.open(BytesIO(content)) as decoded:
                image = decoded.convert("RGB")
        except HTTPException:
            raise
        except (UnidentifiedImageError, OSError, Image.DecompressionBombError) as error:
            raise HTTPException(status_code=400, detail="The uploaded file is not a valid supported image.") from error

        try:
            caption = get_captioner().caption(image)
            prediction = get_model().predict(caption, emergency_threshold=0.55)
        except (OSError, ValueError, RuntimeError) as error:
            raise HTTPException(status_code=503, detail=f"Image classifier is unavailable: {error}") from error
        finally:
            image.close()

        decision = policy.decide(prediction)
        return ImageClassifyResponse(
            caption=caption,
            prediction=prediction_dict(prediction),
            policy=decision_dict(decision),
            notice=(
                "Research demo only. Captions can miss or invent details. Review the image and caption directly; "
                "the caption is passed through the same fallible classifier and human-review policy as text."
            ),
        )

    return app


app = create_app()
