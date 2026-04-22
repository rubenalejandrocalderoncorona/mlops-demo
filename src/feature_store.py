"""
Feature Store — generates synthetic taxi fare datasets.

Concepts demonstrated:
  - Feature engineering (is_peak, weather_score)
  - Feature Store: reusable, versioned input data for training
  - Data Drift: features_drift.csv shifts the distance distribution
"""
import argparse
import os
import numpy as np
import pandas as pd

SEED = 42
N = 2000
MODELS_DIR = os.path.join(os.path.dirname(__file__), "..", "models")


def _make_dataset(n: int, mean_distance: float, rng: np.random.Generator) -> pd.DataFrame:
    distance = np.abs(rng.normal(mean_distance, 2.0, n))
    hour = rng.integers(0, 24, n)
    day_of_week = rng.integers(0, 7, n)
    weather_score = rng.uniform(0, 1, n)  # 0 = perfect, 1 = storm

    is_peak = ((hour >= 7) & (hour <= 9)) | ((hour >= 17) & (hour <= 19))
    is_peak = is_peak.astype(int)

    # Target: fare formula with some noise
    fare = (
        2.5
        + distance * 1.8
        + is_peak * 3.0
        + weather_score * 2.0
        + rng.normal(0, 0.8, n)
    )
    fare = np.clip(fare, 3.0, 80.0)

    return pd.DataFrame({
        "distance_km": distance.round(2),
        "hour": hour,
        "day_of_week": day_of_week,
        "is_peak": is_peak,
        "weather_score": weather_score.round(3),
        "fare_usd": fare.round(2),
    })


def generate(output_dir: str = MODELS_DIR) -> None:
    os.makedirs(output_dir, exist_ok=True)
    rng = np.random.default_rng(SEED)

    # v1: normal distribution (μ=5 km)
    df_v1 = _make_dataset(N, mean_distance=5.0, rng=rng)
    path_v1 = os.path.join(output_dir, "features_v1.csv")
    df_v1.to_csv(path_v1, index=False)

    # drift: shifted distribution (μ=12 km — data drift)
    rng2 = np.random.default_rng(SEED + 1)
    df_drift = _make_dataset(N, mean_distance=12.0, rng=rng2)
    path_drift = os.path.join(output_dir, "features_drift.csv")
    df_drift.to_csv(path_drift, index=False)

    print("Feature Store")
    print("=" * 50)
    print(f"  features_v1.csv   — {len(df_v1)} rows  μ_distance={df_v1['distance_km'].mean():.2f} km")
    print(f"  features_drift.csv — {len(df_drift)} rows  μ_distance={df_drift['distance_km'].mean():.2f} km")
    print()
    print("  Columns:", list(df_v1.columns))
    print()
    print("  ⚡ DRIFT: distance distribution shifted from ~5 km → ~12 km")
    print("     This simulates new customer behaviour post-city expansion.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-dir", default=MODELS_DIR)
    args = parser.parse_args()
    generate(args.output_dir)
