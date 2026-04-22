"""
Training Pipeline — loads features, trains RandomForest, logs to MLflow.

Concepts demonstrated:
  - Reproducible training (seeded, logged)
  - MLflow experiment tracking (params, metrics, artifacts)
  - Model Registry (Staging → Production promotion)
"""
import argparse
import os
import sys

import mlflow
import mlflow.sklearn
import numpy as np
import pandas as pd
from mlflow import MlflowClient
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import root_mean_squared_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

MODELS_DIR = os.path.join(os.path.dirname(__file__), "..", "models")
MLFLOW_TRACKING_URI = "http://127.0.0.1:5050"
REGISTRY_NAME = "TaxiFareModel"

FEATURE_COLS = ["distance_km", "hour", "day_of_week", "is_peak", "weather_score"]
TARGET_COL = "fare_usd"


def build_pipeline(n_estimators: int = 100, max_depth: int = 10) -> Pipeline:
    numeric_features = ["distance_km", "hour", "day_of_week", "weather_score"]
    passthrough_features = ["is_peak"]

    preprocessor = ColumnTransformer(
        transformers=[
            ("scaler", StandardScaler(), numeric_features),
            ("pass", "passthrough", passthrough_features),
        ]
    )
    return Pipeline([
        ("preprocessor", preprocessor),
        ("model", RandomForestRegressor(
            n_estimators=n_estimators,
            max_depth=max_depth,
            random_state=42,
            n_jobs=-1,
        )),
    ])


def train(dataset: str, run_name: str) -> None:
    path = os.path.join(MODELS_DIR, dataset)
    if not os.path.exists(path):
        print(f"Dataset not found: {path}")
        print("Run 'make train' which calls feature_store.py first.")
        sys.exit(1)

    df = pd.read_csv(path)
    X = df[FEATURE_COLS]
    y = df[TARGET_COL]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    mlflow.set_tracking_uri(MLFLOW_TRACKING_URI)
    mlflow.set_experiment("taxi-fare-mlops")

    with mlflow.start_run(run_name=run_name) as run:
        params = {"n_estimators": 100, "max_depth": 10, "dataset": dataset}
        mlflow.log_params(params)

        pipe = build_pipeline()
        pipe.fit(X_train, y_train)

        y_pred = pipe.predict(X_test)
        rmse = root_mean_squared_error(y_test, y_pred)
        r2 = r2_score(y_test, y_pred)

        mlflow.log_metric("rmse", round(rmse, 4))
        mlflow.log_metric("r2", round(r2, 4))
        mlflow.log_metric("n_train", len(X_train))

        model_info = mlflow.sklearn.log_model(
            pipe,
            artifact_path="model",
            registered_model_name=REGISTRY_NAME,
        )

        print()
        print("Training Pipeline")
        print("=" * 50)
        print(f"  Run ID  : {run.info.run_id[:8]}...")
        print(f"  Dataset : {dataset}  ({len(df)} rows)")
        print(f"  RMSE    : {rmse:.4f}")
        print(f"  R²      : {r2:.4f}")
        print()

        # Promote to Production
        client = MlflowClient(tracking_uri=MLFLOW_TRACKING_URI)
        versions = client.search_model_versions(f"name='{REGISTRY_NAME}'")
        latest = sorted(versions, key=lambda v: int(v.version), reverse=True)[0]

        # Archive any existing Production version
        for v in versions:
            if v.current_stage == "Production":
                client.transition_model_version_stage(
                    name=REGISTRY_NAME,
                    version=v.version,
                    stage="Archived",
                )

        client.transition_model_version_stage(
            name=REGISTRY_NAME,
            version=latest.version,
            stage="Production",
        )
        print(f"  Model Registry: {REGISTRY_NAME} v{latest.version} → Production")
        print()
        print(f"  MLflow UI: http://localhost:5050")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", default="features_v1.csv")
    parser.add_argument("--run-name", default="train_v1")
    args = parser.parse_args()
    train(args.dataset, args.run_name)
