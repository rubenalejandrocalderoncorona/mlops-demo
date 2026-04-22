"""
Drift Simulation — sends batches of requests to the serving API and detects drift.

Concepts demonstrated:
  - Data Drift: input distribution shifts between batch 1 and batch 2
  - Monitoring: RMSE degrades when model sees out-of-distribution data
  - Drift detection triggers Continuous Training
"""
import json
import math
import os
import sys
import webbrowser

import httpx
import numpy as np
import pandas as pd

API_URL = "http://127.0.0.1:8001/predict"
MODELS_DIR = os.path.join(os.path.dirname(__file__), "..", "models")
REPORTS_DIR = os.path.join(os.path.dirname(__file__), "..", "reports")
SEED = 99
N_PER_BATCH = 100


def _true_fare(distance, is_peak, weather_score):
    return 2.5 + distance * 1.8 + is_peak * 3.0 + weather_score * 2.0


def _rmse(errors):
    return math.sqrt(sum(e ** 2 for e in errors) / len(errors))


def send_batch(rows, label):
    predictions, ground_truths, distances = [], [], []
    client = httpx.Client(timeout=10)
    for row in rows:
        try:
            resp = client.post(API_URL, json=row)
            resp.raise_for_status()
            pred = resp.json()["fare"]
        except Exception as e:
            print(f"  Request failed: {e}")
            continue
        true = _true_fare(row["distance_km"], row["is_peak"], row["weather_score"])
        predictions.append(pred)
        ground_truths.append(true)
        distances.append(row["distance_km"])
    client.close()

    errors = [p - t for p, t in zip(predictions, ground_truths)]
    rmse = _rmse(errors)
    print(f"  {label}: {len(predictions)} requests | RMSE = {rmse:.4f}")
    return predictions, ground_truths, distances, rmse


def generate_html_report(
    distances_before, distances_after,
    preds_before, preds_after,
    gt_before, gt_after,
    rmse_before, rmse_after,
):
    os.makedirs(REPORTS_DIR, exist_ok=True)
    path = os.path.join(REPORTS_DIR, "drift_report.html")

    # Compute error per-sample
    errors_before = [abs(p - t) for p, t in zip(preds_before, gt_before)]
    errors_after = [abs(p - t) for p, t in zip(preds_after, gt_after)]

    import plotly.graph_objects as go
    from plotly.subplots import make_subplots

    fig = make_subplots(
        rows=1, cols=2,
        subplot_titles=(
            "Input Distribution Shift (Data Drift)",
            "Prediction Error Before vs After Drift",
        ),
    )

    # Left: distance histograms
    fig.add_trace(go.Histogram(
        x=distances_before, name="Before Drift", opacity=0.75,
        marker_color="#3b82f6", nbinsx=20,
    ), row=1, col=1)
    fig.add_trace(go.Histogram(
        x=distances_after, name="After Drift", opacity=0.75,
        marker_color="#ef4444", nbinsx=20,
    ), row=1, col=1)

    # Right: error box plots
    fig.add_trace(go.Box(
        y=errors_before, name=f"Before  RMSE={rmse_before:.2f}",
        marker_color="#3b82f6",
    ), row=1, col=2)
    fig.add_trace(go.Box(
        y=errors_after, name=f"After  RMSE={rmse_after:.2f}",
        marker_color="#ef4444",
    ), row=1, col=2)

    fig.update_layout(
        title_text=(
            f"<b>MLOps Demo — Drift Report</b><br>"
            f"RMSE before drift: <b>{rmse_before:.4f}</b>  |  "
            f"RMSE after drift: <b style='color:red'>{rmse_after:.4f}</b>  |  "
            f"Degradation: <b>{((rmse_after - rmse_before) / rmse_before * 100):.1f}%</b>"
        ),
        height=500,
        barmode="overlay",
        paper_bgcolor="#f0f4ff",
        plot_bgcolor="white",
        font=dict(family="Arial", size=13),
    )
    fig.update_xaxes(title_text="Distance (km)", row=1, col=1)
    fig.update_yaxes(title_text="Count", row=1, col=1)
    fig.update_xaxes(title_text="Model", row=1, col=2)
    fig.update_yaxes(title_text="Absolute Error (USD)", row=1, col=2)

    fig.write_html(path, full_html=True, include_plotlyjs="cdn")
    return path


def simulate():
    rng = np.random.default_rng(SEED)

    # Batch 1: normal distribution (μ=5 km)
    print()
    print("Drift Simulation")
    print("=" * 60)
    print()
    print("Batch 1 — Normal distribution (μ_distance ≈ 5 km)")
    normal_rows = [
        {
            "distance_km": round(float(abs(rng.normal(5.0, 1.5))), 2),
            "hour": int(rng.integers(6, 22)),
            "day_of_week": int(rng.integers(0, 7)),
            "is_peak": int(rng.choice([0, 1], p=[0.7, 0.3])),
            "weather_score": round(float(rng.uniform(0, 0.4)), 3),
        }
        for _ in range(N_PER_BATCH)
    ]
    preds_before, gt_before, dist_before, rmse_before = send_batch(normal_rows, "BEFORE drift")

    print()
    print("  ⚠️  DRIFT INJECTED ⚠️")
    print("  Distance distribution shifted: μ=5 km → μ=12 km")
    print("  This simulates a city-expansion event (new suburban routes).")
    print()

    # Batch 2: drifted distribution (μ=12 km)
    rng2 = np.random.default_rng(SEED + 1)
    drifted_rows = [
        {
            "distance_km": round(float(abs(rng2.normal(12.0, 3.0))), 2),
            "hour": int(rng2.integers(6, 22)),
            "day_of_week": int(rng2.integers(0, 7)),
            "is_peak": int(rng2.choice([0, 1], p=[0.5, 0.5])),
            "weather_score": round(float(rng2.uniform(0.4, 1.0)), 3),
        }
        for _ in range(N_PER_BATCH)
    ]
    preds_after, gt_after, dist_after, rmse_after = send_batch(drifted_rows, "AFTER drift ")

    degradation = (rmse_after - rmse_before) / rmse_before * 100
    print()
    print(f"  RMSE before : {rmse_before:.4f}")
    print(f"  RMSE after  : {rmse_after:.4f}  (+{degradation:.1f}% degradation)")
    print()

    report_path = generate_html_report(
        dist_before, dist_after,
        preds_before, preds_after,
        gt_before, gt_after,
        rmse_before, rmse_after,
    )
    print(f"  Drift report: {report_path}")
    webbrowser.open(f"file://{os.path.abspath(report_path)}")
    print()
    print("  → Run 'make retrain' to trigger Continuous Training")


if __name__ == "__main__":
    simulate()
