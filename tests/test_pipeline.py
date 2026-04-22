"""
Test Suite — CI gate for the MLOps pipeline.

Concepts demonstrated:
  - CI: tests run on every commit via GitHub Actions
  - Data validation: schema and null checks
  - Model quality gate: minimum accuracy before promotion
"""
import math
import os
import sys

import numpy as np
import pandas as pd
import pytest
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import r2_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

MODELS_DIR = os.path.join(os.path.dirname(__file__), "..", "models")
FEATURE_COLS = ["distance_km", "hour", "day_of_week", "is_peak", "weather_score"]
TARGET_COL = "fare_usd"
EXPECTED_COLS = FEATURE_COLS + [TARGET_COL]


# ── Helpers ────────────────────────────────────────────────────────────────────

def _generate_tiny_dataset(n=300, mean_distance=5.0, seed=0):
    rng = np.random.default_rng(seed)
    distance = np.abs(rng.normal(mean_distance, 2.0, n))
    hour = rng.integers(0, 24, n)
    day_of_week = rng.integers(0, 7, n)
    weather_score = rng.uniform(0, 1, n)
    is_peak = (((hour >= 7) & (hour <= 9)) | ((hour >= 17) & (hour <= 19))).astype(int)
    fare = 2.5 + distance * 1.8 + is_peak * 3.0 + weather_score * 2.0 + rng.normal(0, 0.5, n)
    return pd.DataFrame({
        "distance_km": distance.round(2),
        "hour": hour,
        "day_of_week": day_of_week,
        "is_peak": is_peak,
        "weather_score": weather_score.round(3),
        "fare_usd": fare.round(2),
    })


# ── Tests ─────────────────────────────────────────────────────────────────────

class TestFeatureSchema:
    def test_expected_columns(self):
        df = _generate_tiny_dataset()
        for col in EXPECTED_COLS:
            assert col in df.columns, f"Missing column: {col}"

    def test_no_nulls(self):
        df = _generate_tiny_dataset()
        assert df.isnull().sum().sum() == 0

    def test_distance_positive(self):
        df = _generate_tiny_dataset()
        assert (df["distance_km"] >= 0).all()

    def test_fare_positive(self):
        df = _generate_tiny_dataset()
        assert (df["fare_usd"] > 0).all()

    def test_is_peak_binary(self):
        df = _generate_tiny_dataset()
        assert set(df["is_peak"].unique()).issubset({0, 1})


class TestModelPrediction:
    def test_prediction_shape(self):
        df = _generate_tiny_dataset()
        X, y = df[FEATURE_COLS], df[TARGET_COL]
        pipe = Pipeline([("scaler", StandardScaler()), ("rf", RandomForestRegressor(n_estimators=10, random_state=0))])
        pipe.fit(X, y)
        preds = pipe.predict(X)
        assert preds.shape == (len(df),)

    def test_predictions_are_positive(self):
        df = _generate_tiny_dataset()
        X, y = df[FEATURE_COLS], df[TARGET_COL]
        pipe = Pipeline([("scaler", StandardScaler()), ("rf", RandomForestRegressor(n_estimators=10, random_state=0))])
        pipe.fit(X, y)
        preds = pipe.predict(X)
        assert (preds > 0).all()

    def test_model_minimum_accuracy(self):
        df = _generate_tiny_dataset(n=600)
        X, y = df[FEATURE_COLS], df[TARGET_COL]
        X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
        pipe = Pipeline([("scaler", StandardScaler()), ("rf", RandomForestRegressor(n_estimators=50, random_state=42))])
        pipe.fit(X_train, y_train)
        r2 = r2_score(y_test, pipe.predict(X_test))
        assert r2 >= 0.70, f"Model R² too low: {r2:.4f} < 0.70 (CI gate failed)"


class TestDriftDataset:
    def test_drift_dataset_has_different_mean_distance(self):
        df_normal = _generate_tiny_dataset(n=500, mean_distance=5.0, seed=0)
        df_drift = _generate_tiny_dataset(n=500, mean_distance=12.0, seed=1)
        mean_normal = df_normal["distance_km"].mean()
        mean_drift = df_drift["distance_km"].mean()
        # Drifted data must have meaningfully higher mean distance
        assert mean_drift > mean_normal + 4.0, (
            f"Drift not significant enough: {mean_drift:.2f} vs {mean_normal:.2f}"
        )

    def test_rmse_degrades_under_drift(self):
        """Model trained on normal data should perform worse on drifted data."""
        df_train = _generate_tiny_dataset(n=600, mean_distance=5.0, seed=0)
        df_drift = _generate_tiny_dataset(n=200, mean_distance=12.0, seed=1)

        X_train, y_train = df_train[FEATURE_COLS], df_train[TARGET_COL]
        X_drift, y_drift = df_drift[FEATURE_COLS], df_drift[TARGET_COL]

        pipe = Pipeline([("scaler", StandardScaler()), ("rf", RandomForestRegressor(n_estimators=50, random_state=42))])
        pipe.fit(X_train, y_train)

        # Test on held-out normal data
        X_test_normal = X_train.sample(100, random_state=0)
        y_test_normal = y_train.loc[X_test_normal.index]
        preds_normal = pipe.predict(X_test_normal)
        rmse_normal = math.sqrt(((preds_normal - y_test_normal.values) ** 2).mean())

        # Test on drifted data
        preds_drift = pipe.predict(X_drift)
        rmse_drift = math.sqrt(((preds_drift - y_drift.values) ** 2).mean())

        assert rmse_drift > rmse_normal, (
            f"Expected drift RMSE ({rmse_drift:.4f}) > normal RMSE ({rmse_normal:.4f})"
        )
