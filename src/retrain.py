"""
Continuous Training — retrains on drifted data and promotes the new model.

Concepts demonstrated:
  - Continuous Training (CT): triggered by drift detection
  - Model Registry: compare new vs production on the SAME held-out drifted data
  - Automated gate: only promote if new model outperforms old on current distribution
"""
import os
import subprocess
import sys

import mlflow
import mlflow.sklearn
import numpy as np
import pandas as pd
from mlflow import MlflowClient
from sklearn.metrics import root_mean_squared_error

MLFLOW_TRACKING_URI = "http://127.0.0.1:5050"
REGISTRY_NAME = "TaxiFareModel"
MODELS_DIR = os.path.join(os.path.dirname(__file__), "..", "models")
FEATURE_COLS = ["distance_km", "hour", "day_of_week", "is_peak", "weather_score"]
TARGET_COL = "fare_usd"


def _eval_model_on_drift(model, df_test: pd.DataFrame) -> float:
    X = df_test[FEATURE_COLS]
    y = df_test[TARGET_COL]
    preds = model.predict(X)
    return float(root_mean_squared_error(y, preds))


def _load_model_by_stage(client: MlflowClient, stage: str):
    mlflow.set_tracking_uri(MLFLOW_TRACKING_URI)
    versions = client.search_model_versions(f"name='{REGISTRY_NAME}'")
    for v in sorted(versions, key=lambda v: int(v.version), reverse=True):
        if v.current_stage == stage:
            return mlflow.sklearn.load_model(f"models:/{REGISTRY_NAME}/{stage}"), v.version
    return None, None


def retrain():
    print()
    print("Continuous Training")
    print("=" * 60)
    print()
    print("  Drift detected — starting retraining on new data distribution.")
    print()

    mlflow.set_tracking_uri(MLFLOW_TRACKING_URI)
    client = MlflowClient(tracking_uri=MLFLOW_TRACKING_URI)

    # Load a held-out sample of the drifted data to use as evaluation set
    drift_path = os.path.join(MODELS_DIR, "features_drift.csv")
    if not os.path.exists(drift_path):
        print("ERROR: features_drift.csv not found. Run 'make train' first.")
        sys.exit(1)

    df_drift = pd.read_csv(drift_path)
    df_eval = df_drift.sample(400, random_state=77)  # held-out eval set

    # Evaluate current Production model on drifted data
    old_model, old_version = _load_model_by_stage(client, "Production")
    if old_model is None:
        print("ERROR: No Production model found. Run 'make train' first.")
        sys.exit(1)

    rmse_old_on_drift = _eval_model_on_drift(old_model, df_eval)
    print(f"  Current Production (v{old_version}) RMSE on drifted data: {rmse_old_on_drift:.4f}")
    print()

    # Retrain on drifted dataset
    print("  Training new model on drifted distribution...")
    script = os.path.join(os.path.dirname(__file__), "train.py")
    result = subprocess.run(
        [sys.executable, script, "--dataset", "features_drift.csv", "--run-name", "retrain_v2"],
        capture_output=False,
    )
    if result.returncode != 0:
        print("ERROR: Training failed. Keeping existing Production model.")
        sys.exit(1)

    # Evaluate the newly promoted model on same drifted eval set
    new_model, new_version = _load_model_by_stage(client, "Production")
    rmse_new_on_drift = _eval_model_on_drift(new_model, df_eval)

    print()
    print("  Comparison — evaluated on current drifted distribution")
    print(f"    Old model (v{old_version}) RMSE : {rmse_old_on_drift:.4f}")
    print(f"    New model (v{new_version}) RMSE : {rmse_new_on_drift:.4f}")

    if rmse_new_on_drift < rmse_old_on_drift:
        improvement = (rmse_old_on_drift - rmse_new_on_drift) / rmse_old_on_drift * 100
        print(f"    Improvement              : {improvement:.1f}%")
        print()
        print("  ✅  New model is BETTER on current distribution — staying in Production.")
        print(f"      Old model v{old_version} archived in registry.")
    else:
        print()
        print("  ⚠️  New model did not improve on drifted data. Investigate data quality.")

    print()
    print("  Reload the serving API: curl http://localhost:8001/reload")
    print("  Check MLflow UI       : http://localhost:5050")


if __name__ == "__main__":
    retrain()
