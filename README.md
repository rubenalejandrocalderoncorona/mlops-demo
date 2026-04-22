# MLOps Demo — Local Pipeline

A complete **MLOps lifecycle** running on your laptop. No cloud required.

Built to accompany the presentation **"MLOps: La optimización de procesos de IA"**.

---

## What this demo covers

| MLOps Concept | How it's implemented |
|---------------|----------------------|
| **Feature Store** | `src/feature_store.py` generates versioned CSV datasets |
| **CI / Testing** | `tests/` + GitHub Actions (`.github/workflows/ci.yml`) |
| **Training Pipeline** | `src/train.py` — scikit-learn RF + MLflow experiment tracking |
| **Model Registry** | MLflow Registry: Staging → Production promotion |
| **Containerisation** | `Dockerfile` + `make docker` |
| **Model Serving** | `src/serve.py` — FastAPI REST API on `:8001` |
| **Monitoring** | Prometheus `/metrics` endpoint on the serving API |
| **Data Drift** | `src/simulate_drift.py` — shifts input distribution, measures RMSE degradation |
| **Continuous Training** | `src/retrain.py` — retrains, compares, promotes new model if better |
| **Dashboard** | `src/dashboard.py` — Streamlit interactive UI on `:8501` |

---

## Architecture

```
┌─────────────────────────────────────────────────────────────┐
│                      Streamlit Dashboard :8501              │
│   Feature Store │ Train & Registry │ Serving │ Drift │ CT  │
└───────────┬──────────────┬──────────────┬────────────┬──────┘
            │              │              │            │
    feature_store.py   train.py      serve.py    retrain.py
            │              │              │            │
         models/       MLflow :5050   FastAPI      train.py
         *.csv          Registry      :8001      (drift data)
```

---

## Prerequisites

- **Python 3.11** — check: `python3.11 --version`
- **Docker** (optional, for `make docker`) — check: `docker --version`
- **Git**

> **macOS with Homebrew:** `brew install python@3.11`  
> **Linux:** `sudo apt install python3.11 python3.11-venv`

---

## Quickstart — Full pipeline in one command

```bash
git clone https://github.com/rubenalejandrocalderoncorona/mlops-demo.git
cd mlops-demo
make all
```

This runs: `setup → test → train → serve → dashboard`

Open **http://localhost:8501** in your browser.

---

## Step-by-step walkthrough

### 1. Setup

```bash
make setup
```

Creates a `.venv` with Python 3.11 and installs all dependencies.

### 2. Run the CI gate (tests)

```bash
make test
```

Runs 10 pytest tests covering data schema validation, model accuracy gate (R² ≥ 0.70), and drift dataset verification. This is what GitHub Actions runs on every push.

```
✅ 10 passed
```

### 3. Train model v1

```bash
make train
```

- Generates `models/features_v1.csv` (2000 rows, μ_distance ≈ 5 km)
- Trains `RandomForestRegressor` with preprocessing pipeline
- Logs to **MLflow** (params, RMSE, R², artifact)
- Registers as `TaxiFareModel v1 → Production`

Open the MLflow UI: **http://localhost:5050**

### 4. Start the serving API

```bash
make serve
```

Starts a **FastAPI** server on port 8001. Test it:

```bash
curl -X POST http://localhost:8001/predict \
  -H "Content-Type: application/json" \
  -d '{"distance_km": 5.2, "hour": 17, "day_of_week": 1, "is_peak": 1, "weather_score": 0.3}'
```

Response: `{"fare": 15.42, "model_version": "1", "latency_ms": 24.8}`

Other endpoints:
- `GET /health` — model version + loaded status
- `GET /metrics` — Prometheus metrics
- `GET /reload` — hot-reload model from registry

### 5. Launch the Streamlit dashboard

```bash
make dashboard
```

Opens **http://localhost:8501** — an interactive UI with five tabs:

| Tab | Content |
|-----|---------|
| 1️⃣ Feature Store | Visualise both datasets, distribution charts |
| 2️⃣ Train & Registry | Trigger training, view all model versions |
| 3️⃣ Model Serving | Live prediction form, Prometheus metrics |
| 4️⃣ Drift Simulation | Animated before/after drift charts |
| 5️⃣ Continuous Training | Retrain, compare versions, model promotion |

### 6. Simulate data drift

In the dashboard → **Tab 4**, or via CLI:

```bash
make drift
```

Sends 100 normal requests (μ_distance=5 km) then 100 drifted requests (μ_distance=12 km).

Expected output:
```
RMSE before : 0.3141
RMSE after  : 5.6902  (+1711.7% degradation)
```

The drift report HTML opens automatically.

### 7. Trigger Continuous Training

In the dashboard → **Tab 5**, or via CLI:

```bash
make retrain
```

- Retrains on `features_drift.csv`
- Evaluates **both** models on the same held-out drifted test set
- Promotes the winner to Production in MLflow Registry
- Reloads the serving API automatically

---

## Docker

After training (models/ and mlruns/ must exist):

```bash
make docker
docker run -p 8001:8001 mlops-demo:latest
```

> The container reads the model from the embedded MLflow registry.  
> The MLflow tracking server must be running at `host.docker.internal:5050`.

---

## Project structure

```
Demo/
├── Makefile                        # All targets
├── run_demo.sh                     # One-shot terminal demo
├── requirements.txt
├── Dockerfile
├── .github/
│   └── workflows/ci.yml            # GitHub Actions CI
├── src/
│   ├── feature_store.py            # Generate datasets
│   ├── train.py                    # Training + MLflow
│   ├── serve.py                    # FastAPI serving
│   ├── dashboard.py                # Streamlit UI
│   ├── simulate_drift.py           # Drift simulation
│   └── retrain.py                  # Continuous Training
└── tests/
    └── test_pipeline.py            # 10 pytest tests
```

---

## Stopping everything

```bash
make stop     # stops serving API + dashboard + MLflow
make clean    # also removes .venv, mlruns/, models/
```

---

## Ports used

| Port | Service |
|------|---------|
| 5050 | MLflow UI |
| 8001 | FastAPI Model Serving |
| 8501 | Streamlit Dashboard |

---

## Concept deep-dive

### Why Feature Store?
Instead of each training run recomputing transformations from raw data, the Feature Store pre-computes and persists features once. This guarantees **training/serving consistency** — the same features used during training are served at inference time.

### Why MLflow Registry?
The registry gives every model a version, a stage (Staging/Production/Archived) and a full audit trail. This is the **Versionado** principle of MLOps in practice.

### Why does RMSE degrade so much during drift?
The model was trained with distances centred around 5 km. When inputs suddenly come from a 12 km distribution, the model is extrapolating — RandomForest in particular cannot extrapolate beyond its training range, so predictions are capped at the training maximum.

### What triggers Continuous Training in production?
In real systems (like SAP PANDA), a monitoring job computes drift statistics (KL divergence, PSI, or simple RMSE on a labelled window) and sends a webhook when they exceed a threshold. Here, `simulate_drift.py` plays that role manually.

---

## License

MIT — use freely for educational purposes.
