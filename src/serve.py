"""
Model Serving API — FastAPI endpoint that loads the Production model from MLflow.

Concepts demonstrated:
  - Model Serving (OpenAI-compatible style: POST /predict)
  - Health check endpoint
  - Prometheus monitoring metrics
"""
import os
import time

import mlflow.sklearn
import uvicorn
from fastapi import FastAPI, HTTPException
from fastapi.responses import PlainTextResponse, JSONResponse
from prometheus_client import Counter, Histogram, generate_latest, CONTENT_TYPE_LATEST
from pydantic import BaseModel

MLFLOW_TRACKING_URI = "http://127.0.0.1:5050"
REGISTRY_NAME = "TaxiFareModel"

app = FastAPI(title="MLOps Demo — TaxiFare Model API", version="1.0.0")

# --- Prometheus metrics ---
REQUEST_COUNT = Counter(
    "predict_requests_total", "Total prediction requests", ["status"]
)
PREDICTION_HISTOGRAM = Histogram(
    "prediction_fare_usd", "Distribution of predicted fares",
    buckets=[5, 10, 15, 20, 25, 30, 40, 50, 60, 80]
)
LATENCY_HISTOGRAM = Histogram(
    "predict_latency_seconds", "Prediction latency"
)

# --- State ---
_model = None
_model_version = "unknown"


def load_production_model():
    global _model, _model_version
    mlflow.set_tracking_uri(MLFLOW_TRACKING_URI)
    try:
        model_uri = f"models:/{REGISTRY_NAME}/Production"
        _model = mlflow.sklearn.load_model(model_uri)

        from mlflow import MlflowClient
        client = MlflowClient(tracking_uri=MLFLOW_TRACKING_URI)
        versions = client.search_model_versions(f"name='{REGISTRY_NAME}'")
        for v in versions:
            if v.current_stage == "Production":
                _model_version = v.version
                break
        print(f"Loaded {REGISTRY_NAME} v{_model_version} from Production")
    except Exception as e:
        print(f"WARNING: Could not load model from registry ({e})")
        print("         Train a model first with: make train")
        _model = None
        _model_version = "none"


@app.on_event("startup")
def startup():
    load_production_model()


class PredictRequest(BaseModel):
    distance_km: float
    hour: int
    day_of_week: int
    is_peak: int = 0
    weather_score: float = 0.3


class PredictResponse(BaseModel):
    fare: float
    model_version: str
    latency_ms: float


@app.post("/predict", response_model=PredictResponse)
def predict(req: PredictRequest):
    if _model is None:
        REQUEST_COUNT.labels(status="error").inc()
        raise HTTPException(status_code=503, detail="No model loaded. Run 'make train' first.")

    import pandas as pd
    t0 = time.perf_counter()
    df = pd.DataFrame([{
        "distance_km": req.distance_km,
        "hour": req.hour,
        "day_of_week": req.day_of_week,
        "is_peak": req.is_peak,
        "weather_score": req.weather_score,
    }])
    fare = float(_model.predict(df)[0])
    latency = (time.perf_counter() - t0) * 1000

    REQUEST_COUNT.labels(status="ok").inc()
    PREDICTION_HISTOGRAM.observe(fare)
    LATENCY_HISTOGRAM.observe(latency / 1000)

    return PredictResponse(fare=round(fare, 2), model_version=_model_version, latency_ms=round(latency, 2))


@app.get("/health")
def health():
    return JSONResponse({
        "status": "ok",
        "model": REGISTRY_NAME,
        "model_version": _model_version,
        "model_loaded": _model is not None,
    })


@app.get("/reload")
def reload_model():
    load_production_model()
    return {"status": "reloaded", "model_version": _model_version}


@app.get("/metrics", response_class=PlainTextResponse)
def metrics():
    return PlainTextResponse(generate_latest().decode(), media_type=CONTENT_TYPE_LATEST)


if __name__ == "__main__":
    uvicorn.run("src.serve:app", host="0.0.0.0", port=8001, reload=False)
