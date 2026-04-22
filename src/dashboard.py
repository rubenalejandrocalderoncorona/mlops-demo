"""
MLOps Demo Dashboard — Streamlit app.

Runs the complete MLOps lifecycle interactively with a live UI:
  - Feature Store: visualise both datasets
  - Training: trigger training and see live metrics
  - Model serving: send predict requests inline
  - Drift simulation: animated before/after charts
  - Continuous Training: retrain and compare model versions
"""
import json
import math
import os
import subprocess
import sys
import time

import httpx
import mlflow
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from mlflow import MlflowClient
from plotly.subplots import make_subplots

# ── Config ────────────────────────────────────────────────────────────────────
MLFLOW_URI = "http://127.0.0.1:5050"
API_URL = "http://127.0.0.1:8001"
MODELS_DIR = os.path.join(os.path.dirname(__file__), "..", "models")
SRC_DIR = os.path.dirname(__file__)
REGISTRY_NAME = "TaxiFareModel"
SEED = 99

st.set_page_config(
    page_title="MLOps Demo",
    page_icon="🤖",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── Custom CSS ────────────────────────────────────────────────────────────────
st.markdown("""
<style>
    .main { background-color: #f0f4ff; }
    .stButton>button {
        background: linear-gradient(135deg, #3b82f6, #6366f1);
        color: white; border: none; border-radius: 10px;
        font-weight: 700; padding: 0.5rem 1.5rem;
    }
    .stButton>button:hover { opacity: 0.85; }
    .metric-card {
        background: white; border-radius: 12px; padding: 1rem;
        border: 1px solid #dbeafe; box-shadow: 0 2px 8px rgba(59,130,246,0.08);
    }
    .section-header {
        font-size: 1.4rem; font-weight: 800; color: #1e293b;
        border-left: 4px solid #3b82f6; padding-left: 0.75rem; margin-bottom: 1rem;
    }
    .concept-badge {
        display: inline-block; background: #dbeafe; color: #1d4ed8;
        border-radius: 999px; padding: 2px 10px; font-size: 0.75rem;
        font-weight: 700; margin-bottom: 0.5rem;
    }
    .drift-banner {
        background: #fef2f2; border: 2px solid #f87171; border-radius: 10px;
        padding: 0.75rem 1rem; color: #991b1b; font-weight: 700;
    }
    .success-banner {
        background: #f0fdf4; border: 2px solid #4ade80; border-radius: 10px;
        padding: 0.75rem 1rem; color: #166534; font-weight: 700;
    }
</style>
""", unsafe_allow_html=True)


# ── Helpers ───────────────────────────────────────────────────────────────────

def _run_python(script: str, *args) -> subprocess.CompletedProcess:
    cmd = [sys.executable, os.path.join(SRC_DIR, script)] + list(args)
    return subprocess.run(cmd, capture_output=True, text=True, cwd=os.path.join(SRC_DIR, ".."))


def _api_ok() -> bool:
    try:
        r = httpx.get(f"{API_URL}/health", timeout=2)
        return r.status_code == 200
    except Exception:
        return False


def _mlflow_ok() -> bool:
    try:
        r = httpx.get(f"{MLFLOW_URI}/health", timeout=2)
        return r.status_code == 200
    except Exception:
        return False


def _get_registry_versions():
    try:
        mlflow.set_tracking_uri(MLFLOW_URI)
        client = MlflowClient(tracking_uri=MLFLOW_URI)
        versions = client.search_model_versions(f"name='{REGISTRY_NAME}'")
        return sorted(versions, key=lambda v: int(v.version))
    except Exception:
        return []


def _get_run_metrics(run_id: str) -> dict:
    try:
        mlflow.set_tracking_uri(MLFLOW_URI)
        client = MlflowClient(tracking_uri=MLFLOW_URI)
        run = client.get_run(run_id)
        return run.data.metrics
    except Exception:
        return {}


def _load_features(filename: str) -> pd.DataFrame | None:
    path = os.path.join(MODELS_DIR, filename)
    if os.path.exists(path):
        return pd.read_csv(path)
    return None


def _true_fare(distance, is_peak, weather_score):
    return 2.5 + distance * 1.8 + is_peak * 3.0 + weather_score * 2.0


# ── Sidebar ───────────────────────────────────────────────────────────────────

with st.sidebar:
    st.image("https://upload.wikimedia.org/wikipedia/commons/5/59/SAP_2011_logo.svg", width=80)
    st.markdown("## MLOps Demo")
    st.markdown("*Local pipeline — taxi fare prediction*")
    st.divider()

    # Service status
    st.markdown("**Service Status**")
    mlflow_status = "🟢 Running" if _mlflow_ok() else "🔴 Stopped"
    api_status = "🟢 Running" if _api_ok() else "🔴 Stopped"
    st.markdown(f"MLflow UI: {mlflow_status}")
    st.markdown(f"Serving API: {api_status}")

    if _mlflow_ok():
        st.markdown(f"[Open MLflow UI ↗]({MLFLOW_URI})", unsafe_allow_html=False)

    st.divider()
    st.markdown("**Concept Map**")
    for concept, component in [
        ("Feature Store", "feature_store.py"),
        ("CI Gate", "tests/ + ci.yml"),
        ("Training", "train.py + MLflow"),
        ("Registry", "MLflow Registry"),
        ("Serving", "FastAPI :8001"),
        ("Monitoring", "/metrics (Prometheus)"),
        ("Drift", "simulate_drift.py"),
        ("CT", "retrain.py"),
    ]:
        st.markdown(f"<span style='font-size:0.7rem; color:#475569'><b>{concept}</b> → {component}</span>", unsafe_allow_html=True)


# ── Main layout ───────────────────────────────────────────────────────────────

st.markdown("# 🤖 MLOps Demo — Taxi Fare Pipeline")
st.markdown("*A complete MLOps lifecycle running locally: Feature Store → CI → Training → Serving → Drift → CT*")
st.divider()

tab1, tab2, tab3, tab4, tab5 = st.tabs([
    "1️⃣  Feature Store",
    "2️⃣  Train & Registry",
    "3️⃣  Model Serving",
    "4️⃣  Drift Simulation",
    "5️⃣  Continuous Training",
])

# ─────────────────────────────────────────────────────────────────────────────
# TAB 1 — Feature Store
# ─────────────────────────────────────────────────────────────────────────────
with tab1:
    st.markdown('<div class="section-header">Feature Store</div>', unsafe_allow_html=True)
    st.markdown('<span class="concept-badge">MLOps Concept: Feature Store</span>', unsafe_allow_html=True)
    st.markdown("""
    The Feature Store generates and persists two datasets:
    - **features_v1.csv** — normal distribution (μ_distance ≈ 5 km)
    - **features_drift.csv** — shifted distribution (μ_distance ≈ 12 km) *simulating Data Drift*
    """)

    if st.button("⚡ Generate Feature Store", key="gen_features"):
        with st.spinner("Generating features..."):
            result = _run_python("feature_store.py")
        if result.returncode == 0:
            st.success("Feature Store generated!")
        else:
            st.error(result.stderr)

    df_v1 = _load_features("features_v1.csv")
    df_drift = _load_features("features_drift.csv")

    if df_v1 is not None and df_drift is not None:
        col1, col2, col3, col4 = st.columns(4)
        col1.metric("V1 rows", f"{len(df_v1):,}")
        col2.metric("V1 μ distance", f"{df_v1['distance_km'].mean():.2f} km")
        col3.metric("Drift rows", f"{len(df_drift):,}")
        col4.metric("Drift μ distance", f"{df_drift['distance_km'].mean():.2f} km")

        st.divider()
        col_left, col_right = st.columns(2)

        with col_left:
            fig = go.Figure()
            fig.add_trace(go.Histogram(
                x=df_v1["distance_km"], name="V1 (normal)",
                marker_color="#3b82f6", opacity=0.75, nbinsx=30,
            ))
            fig.add_trace(go.Histogram(
                x=df_drift["distance_km"], name="Drift (shifted)",
                marker_color="#ef4444", opacity=0.75, nbinsx=30,
            ))
            fig.update_layout(
                title="Distance Distribution: Normal vs Drifted",
                barmode="overlay", height=320,
                paper_bgcolor="white", plot_bgcolor="white",
                legend=dict(orientation="h", y=-0.2),
            )
            st.plotly_chart(fig, use_container_width=True)

        with col_right:
            fig2 = go.Figure()
            fig2.add_trace(go.Histogram(
                x=df_v1["fare_usd"], name="V1 fares",
                marker_color="#3b82f6", opacity=0.75, nbinsx=30,
            ))
            fig2.add_trace(go.Histogram(
                x=df_drift["fare_usd"], name="Drift fares",
                marker_color="#ef4444", opacity=0.75, nbinsx=30,
            ))
            fig2.update_layout(
                title="Fare Distribution: Normal vs Drifted",
                barmode="overlay", height=320,
                paper_bgcolor="white", plot_bgcolor="white",
                legend=dict(orientation="h", y=-0.2),
            )
            st.plotly_chart(fig2, use_container_width=True)

        with st.expander("Preview features_v1.csv"):
            st.dataframe(df_v1.head(10), use_container_width=True)
    else:
        st.info("Click **Generate Feature Store** to create the datasets.")


# ─────────────────────────────────────────────────────────────────────────────
# TAB 2 — Training + Registry
# ─────────────────────────────────────────────────────────────────────────────
with tab2:
    st.markdown('<div class="section-header">Training Pipeline + Model Registry</div>', unsafe_allow_html=True)
    st.markdown('<span class="concept-badge">MLOps Concepts: Training Pipeline · MLflow · Model Registry</span>', unsafe_allow_html=True)

    col_train, col_info = st.columns([1, 2])
    with col_train:
        if not _mlflow_ok():
            st.warning("⚠️ MLflow is not running. Start it with `make mlflow-server` in terminal.")
        if st.button("🚀 Train Model v1", key="train_v1"):
            if not _mlflow_ok():
                st.error("Start MLflow first.")
            else:
                with st.spinner("Generating features + training..."):
                    _run_python("feature_store.py")
                    result = _run_python("train.py", "--dataset", "features_v1.csv", "--run-name", "train_v1")
                if result.returncode == 0:
                    st.success("Model trained and registered!")
                    st.rerun()
                else:
                    st.error(result.stderr[-500:])

    with col_info:
        st.markdown("""
        **What happens during training:**
        1. Load `features_v1.csv` from the Feature Store
        2. `ColumnTransformer` applies `StandardScaler` to numeric features
        3. Train `RandomForestRegressor` (100 trees, max_depth=10)
        4. Log params, RMSE, R² to MLflow
        5. Register as `TaxiFareModel` → promote to **Production**
        """)

    st.divider()
    versions = _get_registry_versions()
    if versions:
        st.markdown("**Model Registry — TaxiFareModel versions**")
        rows = []
        for v in versions:
            metrics = _get_run_metrics(v.run_id)
            rows.append({
                "Version": f"v{v.version}",
                "Stage": v.current_stage,
                "RMSE": f"{metrics.get('rmse', '—'):.4f}" if "rmse" in metrics else "—",
                "R²": f"{metrics.get('r2', '—'):.4f}" if "r2" in metrics else "—",
                "Run Name": v.run_id[:8] + "...",
            })
        st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)
    else:
        st.info("No models registered yet. Click **Train Model v1** to start.")


# ─────────────────────────────────────────────────────────────────────────────
# TAB 3 — Model Serving
# ─────────────────────────────────────────────────────────────────────────────
with tab3:
    st.markdown('<div class="section-header">Model Serving API</div>', unsafe_allow_html=True)
    st.markdown('<span class="concept-badge">MLOps Concepts: Model Serving · REST API · Prometheus Monitoring</span>', unsafe_allow_html=True)

    if not _api_ok():
        st.warning("⚠️ Serving API is not running. Start it in terminal: `make serve`")
    else:
        health = httpx.get(f"{API_URL}/health").json()
        c1, c2, c3 = st.columns(3)
        c1.metric("Status", "🟢 Online")
        c2.metric("Model", health.get("model", "—"))
        c3.metric("Version", f"v{health.get('model_version', '—')}")

    st.divider()
    st.markdown("**Try a prediction**")
    col_in, col_out = st.columns(2)
    with col_in:
        dist = st.slider("Distance (km)", 1.0, 25.0, 5.2, 0.1)
        hour = st.slider("Hour of day", 0, 23, 17)
        day = st.selectbox("Day of week", ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"])
        is_peak = st.checkbox("Peak hours (7-9am or 5-7pm)", value=True)
        weather = st.slider("Weather score (0=clear, 1=storm)", 0.0, 1.0, 0.3, 0.05)

        if st.button("🔮 Predict Fare"):
            if not _api_ok():
                st.error("Start the serving API first.")
            else:
                payload = {
                    "distance_km": dist,
                    "hour": hour,
                    "day_of_week": ["Mon","Tue","Wed","Thu","Fri","Sat","Sun"].index(day),
                    "is_peak": int(is_peak),
                    "weather_score": weather,
                }
                r = httpx.post(f"{API_URL}/predict", json=payload)
                data = r.json()
                with col_out:
                    st.markdown(f"""
                    <div class="metric-card" style="margin-top:2rem">
                        <div style="font-size:0.85rem; color:#475569; margin-bottom:0.5rem">Predicted Fare</div>
                        <div style="font-size:3rem; font-weight:900; color:#3b82f6">${data['fare']:.2f}</div>
                        <div style="font-size:0.8rem; color:#94a3b8; margin-top:0.5rem">
                            Model v{data['model_version']} · {data['latency_ms']:.1f}ms
                        </div>
                    </div>
                    """, unsafe_allow_html=True)

    if _api_ok():
        st.divider()
        with st.expander("📊 Prometheus /metrics (raw)"):
            try:
                metrics_raw = httpx.get(f"{API_URL}/metrics").text
                st.code(metrics_raw[:1000], language="text")
            except Exception as e:
                st.error(str(e))


# ─────────────────────────────────────────────────────────────────────────────
# TAB 4 — Drift Simulation
# ─────────────────────────────────────────────────────────────────────────────
with tab4:
    st.markdown('<div class="section-header">Drift Simulation</div>', unsafe_allow_html=True)
    st.markdown('<span class="concept-badge">MLOps Concepts: Data Drift · Monitoring · Drift Detection</span>', unsafe_allow_html=True)
    st.markdown("""
    Sends **100 normal requests** then **100 drifted requests** to the serving API.
    The drifted requests use the shifted distance distribution (μ=12 km instead of μ=5 km),
    causing the model's RMSE to degrade visibly.
    """)

    if not _api_ok():
        st.warning("⚠️ Start the serving API first: `make serve`")

    if st.button("⚠️ Run Drift Simulation", key="run_drift"):
        if not _api_ok():
            st.error("Start the serving API first.")
        else:
            rng1 = np.random.default_rng(SEED)
            rng2 = np.random.default_rng(SEED + 1)
            N = 100
            client = httpx.Client(timeout=10)

            progress = st.progress(0, text="Sending normal requests...")
            preds_before, gt_before, dist_before = [], [], []
            for i in range(N):
                row = {
                    "distance_km": round(float(abs(rng1.normal(5.0, 1.5))), 2),
                    "hour": int(rng1.integers(6, 22)),
                    "day_of_week": int(rng1.integers(0, 7)),
                    "is_peak": int(rng1.choice([0, 1], p=[0.7, 0.3])),
                    "weather_score": round(float(rng1.uniform(0, 0.4)), 3),
                }
                r = client.post(f"{API_URL}/predict", json=row)
                pred = r.json()["fare"]
                true = _true_fare(row["distance_km"], row["is_peak"], row["weather_score"])
                preds_before.append(pred)
                gt_before.append(true)
                dist_before.append(row["distance_km"])
                progress.progress((i + 1) / (2 * N), text=f"Normal batch: {i+1}/{N}")

            progress.progress(0.5, text="⚠️ Injecting drift...")
            time.sleep(0.5)

            preds_after, gt_after, dist_after = [], [], []
            for i in range(N):
                row = {
                    "distance_km": round(float(abs(rng2.normal(12.0, 3.0))), 2),
                    "hour": int(rng2.integers(6, 22)),
                    "day_of_week": int(rng2.integers(0, 7)),
                    "is_peak": int(rng2.choice([0, 1], p=[0.5, 0.5])),
                    "weather_score": round(float(rng2.uniform(0.4, 1.0)), 3),
                }
                r = client.post(f"{API_URL}/predict", json=row)
                pred = r.json()["fare"]
                true = _true_fare(row["distance_km"], row["is_peak"], row["weather_score"])
                preds_after.append(pred)
                gt_after.append(true)
                dist_after.append(row["distance_km"])
                progress.progress(0.5 + (i + 1) / (2 * N), text=f"Drifted batch: {i+1}/{N}")

            client.close()
            progress.progress(1.0, text="Done!")

            errors_before = [abs(p - t) for p, t in zip(preds_before, gt_before)]
            errors_after = [abs(p - t) for p, t in zip(preds_after, gt_after)]
            rmse_before = math.sqrt(sum(e**2 for e in errors_before) / len(errors_before))
            rmse_after = math.sqrt(sum(e**2 for e in errors_after) / len(errors_after))
            degradation = (rmse_after - rmse_before) / rmse_before * 100

            # Store in session state so chart persists
            st.session_state["drift_results"] = {
                "dist_before": dist_before, "dist_after": dist_after,
                "errors_before": errors_before, "errors_after": errors_after,
                "rmse_before": rmse_before, "rmse_after": rmse_after,
                "degradation": degradation,
            }

    if "drift_results" in st.session_state:
        d = st.session_state["drift_results"]
        c1, c2, c3 = st.columns(3)
        c1.metric("RMSE Before", f"{d['rmse_before']:.4f}")
        c2.metric("RMSE After", f"{d['rmse_after']:.4f}", delta=f"+{d['rmse_after']-d['rmse_before']:.4f}")
        c3.metric("Degradation", f"{d['degradation']:.1f}%")

        if d["degradation"] > 50:
            st.markdown('<div class="drift-banner">⚠️ DRIFT DETECTED — RMSE degraded significantly. Continuous Training recommended.</div>', unsafe_allow_html=True)

        fig = make_subplots(rows=1, cols=2, subplot_titles=(
            "Input Distribution Shift", "Prediction Error Distribution"
        ))
        fig.add_trace(go.Histogram(x=d["dist_before"], name="Before drift", marker_color="#3b82f6", opacity=0.7, nbinsx=20), row=1, col=1)
        fig.add_trace(go.Histogram(x=d["dist_after"], name="After drift", marker_color="#ef4444", opacity=0.7, nbinsx=20), row=1, col=1)
        fig.add_trace(go.Box(y=d["errors_before"], name=f"Before  RMSE={d['rmse_before']:.2f}", marker_color="#3b82f6"), row=1, col=2)
        fig.add_trace(go.Box(y=d["errors_after"], name=f"After  RMSE={d['rmse_after']:.2f}", marker_color="#ef4444"), row=1, col=2)
        fig.update_layout(height=420, barmode="overlay", paper_bgcolor="white", plot_bgcolor="white", legend=dict(orientation="h", y=-0.2))
        fig.update_xaxes(title_text="Distance (km)", row=1, col=1)
        fig.update_yaxes(title_text="Absolute Error (USD)", row=1, col=2)
        st.plotly_chart(fig, use_container_width=True)


# ─────────────────────────────────────────────────────────────────────────────
# TAB 5 — Continuous Training
# ─────────────────────────────────────────────────────────────────────────────
with tab5:
    st.markdown('<div class="section-header">Continuous Training (CT)</div>', unsafe_allow_html=True)
    st.markdown('<span class="concept-badge">MLOps Concepts: Continuous Training · Model Promotion · Automated Gate</span>', unsafe_allow_html=True)
    st.markdown("""
    Retrains the model on the **drifted data distribution** and evaluates both the old and
    new model on a held-out drifted test set. If the new model is better, it's promoted to Production.
    """)

    if not _mlflow_ok():
        st.warning("⚠️ MLflow is not running. Start it first.")

    if st.button("🔄 Trigger Continuous Training", key="run_ct"):
        if not _mlflow_ok():
            st.error("Start MLflow first.")
        else:
            with st.spinner("Retraining on drifted distribution..."):
                result = _run_python("retrain.py")
            if result.returncode == 0:
                st.success("Retraining complete! Reloading model in serving API...")
                try:
                    httpx.get(f"{API_URL}/reload", timeout=5)
                except Exception:
                    pass
                st.rerun()
            else:
                st.error(result.stderr[-500:])

    versions = _get_registry_versions()
    if len(versions) >= 2:
        st.divider()
        st.markdown("**Model comparison across versions**")

        rows = []
        for v in versions:
            metrics = _get_run_metrics(v.run_id)
            rows.append({
                "Version": f"v{v.version}",
                "Stage": v.current_stage,
                "Dataset": metrics.get("n_train", "—"),
                "RMSE": metrics.get("rmse", None),
                "R²": metrics.get("r2", None),
            })
        df_versions = pd.DataFrame(rows)

        fig = go.Figure()
        for _, row in df_versions.iterrows():
            if row["RMSE"] is not None:
                color = "#3b82f6" if row["Stage"] == "Production" else "#94a3b8"
                fig.add_trace(go.Bar(
                    name=f"{row['Version']} ({row['Stage']})",
                    x=[row["Version"]],
                    y=[row["RMSE"]],
                    marker_color=color,
                    text=[f"{row['RMSE']:.4f}"],
                    textposition="outside",
                ))
        fig.update_layout(
            title="RMSE by Model Version (lower is better)",
            height=320, paper_bgcolor="white", plot_bgcolor="white",
            showlegend=True,
            yaxis_title="RMSE",
        )
        st.plotly_chart(fig, use_container_width=True)

        st.dataframe(df_versions, use_container_width=True, hide_index=True)

        if _api_ok():
            st.markdown("**Current Production model in serving API:**")
            health = httpx.get(f"{API_URL}/health").json()
            st.markdown(f'<div class="success-banner">✅ Serving TaxiFareModel v{health["model_version"]}</div>', unsafe_allow_html=True)
    elif versions:
        st.info("Train at least one model and trigger CT to see the comparison.")
    else:
        st.info("No models yet. Go to **Train & Registry** tab first.")
