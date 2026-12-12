"""FastAPI text endpoint for research-demo complaint triage."""

from __future__ import annotations

import threading
from pathlib import Path
from typing import Annotated

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from civiclens.baseline import TfidfComplaintBaseline, prediction_dict
from civiclens.data import load_dataset
from civiclens.policy import ReviewPolicy, decision_dict


class ClassifyRequest(BaseModel):
    text: Annotated[str, Field(min_length=1, max_length=5000)]


class ClassifyResponse(BaseModel):
    prediction: dict
    policy: dict
    notice: str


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
    active_model = model
    policy = ReviewPolicy()

    def get_model():
        nonlocal active_model
        if active_model is None:
            with model_lock:
                if active_model is None:
                    active_model = _load_baseline(resolved_dataset)
        return active_model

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

    return app


app = create_app()
