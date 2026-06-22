"""FastAPI app for churn prediction."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

import pandas as pd
from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import HTMLResponse
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates
from pydantic import BaseModel, Field

from .dashboard_data import (
    load_dashboard_context,
    load_drift,
    load_fairness,
    load_feature_importance,
    load_monitoring_summary,
    load_performance,
    records_for_api,
)
from .predict import predict_scores

PROJECT_ROOT = Path(__file__).resolve().parents[1]
MODEL_PATH = Path(os.environ.get("MODEL_PATH", "models/churn_model.joblib"))
TEMPLATES_DIR = PROJECT_ROOT / "templates"
STATIC_DIR = PROJECT_ROOT / "static"

app = FastAPI(title="INSY684 Churn Prediction API", version="1.0")
app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")
templates = Jinja2Templates(directory=TEMPLATES_DIR)


class PredictionRequest(BaseModel):
    records: list[dict[str, Any]] = Field(..., description="Customer-level records to score.")


@app.get("/health")
def health() -> dict[str, Any]:
    return {"status": "ok", "model_path": str(MODEL_PATH), "model_exists": MODEL_PATH.exists()}


@app.get("/", response_class=HTMLResponse)
def dashboard(request: Request) -> HTMLResponse:
    context = load_dashboard_context()
    return templates.TemplateResponse(request=request, name="dashboard.html", context=context)


@app.get("/api/performance")
def api_performance() -> list[dict[str, Any]]:
    return records_for_api(load_performance())


@app.get("/api/feature-importance")
def api_feature_importance() -> list[dict[str, Any]]:
    return records_for_api(load_feature_importance())


@app.get("/api/fairness")
def api_fairness() -> list[dict[str, Any]]:
    return records_for_api(load_fairness())


@app.get("/api/drift")
def api_drift() -> list[dict[str, Any]]:
    return records_for_api(load_drift())


@app.get("/api/monitoring-summary")
def api_monitoring_summary() -> list[dict[str, Any]]:
    return records_for_api(load_monitoring_summary())


@app.post("/predict")
def predict(request: PredictionRequest) -> dict[str, Any]:
    if not request.records:
        raise HTTPException(status_code=400, detail="At least one record is required.")
    if not MODEL_PATH.exists():
        raise HTTPException(status_code=503, detail="Model artifact is missing. Run training first.")

    records = pd.DataFrame(request.records)
    predictions = predict_scores(records, MODEL_PATH)
    return {"predictions": predictions.to_dict(orient="records")}
