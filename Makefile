PYTHON := /opt/homebrew/bin/python3.11
VENV   := .venv
PIP    := $(VENV)/bin/pip
PY     := $(VENV)/bin/python
PYTEST := $(VENV)/bin/pytest
MLFLOW_PORT := 5050
API_PORT    := 8001
DASHBOARD_PORT := 8501

.PHONY: all setup test train serve stop dashboard drift retrain docker mlflow clean help

## ── Entry point ───────────────────────────────────────────────────────────────
all: setup test train serve dashboard
	@echo ""
	@echo "Full MLOps pipeline running!"
	@echo "  Streamlit Dashboard: http://localhost:$(DASHBOARD_PORT)"
	@echo "  MLflow UI          : http://localhost:$(MLFLOW_PORT)"
	@echo "  Serving API        : http://localhost:$(API_PORT)"

## ── Setup ─────────────────────────────────────────────────────────────────────
setup:
	@echo ">>> Setting up virtual environment with Python 3.11..."
	$(PYTHON) -m venv $(VENV)
	$(PIP) install --upgrade pip -q
	$(PIP) install -r requirements.txt -q
	@echo ">>> Setup complete."

## ── CI gate ───────────────────────────────────────────────────────────────────
test:
	@echo ">>> Running test suite (CI gate)..."
	$(PYTEST) tests/ -v --tb=short
	@echo ">>> All tests passed ✅"

## ── MLflow server ─────────────────────────────────────────────────────────────
mlflow-server:
	@echo ">>> Starting MLflow server on port $(MLFLOW_PORT)..."
	@mkdir -p mlruns
	$(VENV)/bin/mlflow server \
		--host 127.0.0.1 \
		--port $(MLFLOW_PORT) \
		--backend-store-uri ./mlruns \
		--default-artifact-root ./mlruns \
		&> /tmp/mlflow_demo.log &
	@sleep 2
	@echo ">>> MLflow running at http://localhost:$(MLFLOW_PORT)"

mlflow:
	@open http://localhost:$(MLFLOW_PORT) 2>/dev/null || xdg-open http://localhost:$(MLFLOW_PORT) || echo "Open http://localhost:$(MLFLOW_PORT)"

## ── Feature store + training ──────────────────────────────────────────────────
train: mlflow-server
	@echo ">>> Generating features (Feature Store)..."
	@mkdir -p models
	$(PY) src/feature_store.py
	@echo ""
	@echo ">>> Training model v1..."
	$(PY) src/train.py --dataset features_v1.csv --run-name train_v1

## ── Serving ───────────────────────────────────────────────────────────────────
serve:
	@echo ">>> Starting model serving API on port $(API_PORT)..."
	$(VENV)/bin/uvicorn src.serve:app --host 0.0.0.0 --port $(API_PORT) &> /tmp/serve_demo.log &
	@sleep 2
	@curl -s http://localhost:$(API_PORT)/health | $(PY) -m json.tool || true
	@echo ">>> API running at http://localhost:$(API_PORT)"

stop:
	@echo ">>> Stopping services..."
	@pkill -f "uvicorn src.serve" 2>/dev/null && echo "serving API stopped" || echo "serving API not running"
	@pkill -f "streamlit run" 2>/dev/null && echo "dashboard stopped" || echo "dashboard not running"
	@pkill -f "mlflow server" 2>/dev/null && echo "mlflow stopped" || echo "mlflow not running"

## ── Streamlit dashboard ───────────────────────────────────────────────────────
dashboard:
	@echo ">>> Starting Streamlit dashboard on port $(DASHBOARD_PORT)..."
	$(VENV)/bin/streamlit run src/dashboard.py \
		--server.port $(DASHBOARD_PORT) \
		--server.headless false \
		--browser.gatherUsageStats false &
	@sleep 2
	@echo ">>> Dashboard at http://localhost:$(DASHBOARD_PORT)"

## ── Drift simulation ──────────────────────────────────────────────────────────
drift:
	@echo ">>> Simulating data drift..."
	$(PY) src/simulate_drift.py

## ── Continuous training ───────────────────────────────────────────────────────
retrain:
	@echo ">>> Triggering Continuous Training (CT)..."
	$(PY) src/retrain.py
	@echo ""
	@echo ">>> Reloading model in serving API..."
	@curl -s http://localhost:$(API_PORT)/reload | $(PY) -m json.tool || true

## ── Docker ────────────────────────────────────────────────────────────────────
docker:
	@echo ">>> Building Docker image mlops-demo:latest..."
	docker build -t mlops-demo:latest .
	@echo ">>> Image built. Run with:"
	@echo "    docker run -p 8001:8001 mlops-demo:latest"

## ── Cleanup ───────────────────────────────────────────────────────────────────
clean:
	@echo ">>> Cleaning up..."
	@pkill -f "uvicorn src.serve" 2>/dev/null; true
	@pkill -f "streamlit run" 2>/dev/null; true
	@pkill -f "mlflow server" 2>/dev/null; true
	rm -rf $(VENV) mlruns models reports __pycache__ src/__pycache__ .pytest_cache
	@echo ">>> Clean."

## ── Help ──────────────────────────────────────────────────────────────────────
help:
	@echo ""
	@echo "MLOps Demo — available targets:"
	@echo ""
	@echo "  make setup      — create venv, install dependencies"
	@echo "  make test       — run pytest CI gate"
	@echo "  make train      — generate features + train v1 model"
	@echo "  make serve      — start FastAPI model serving on :8001"
	@echo "  make dashboard  — start Streamlit dashboard on :8501"
	@echo "  make drift      — simulate data drift (CLI version)"
	@echo "  make retrain    — trigger Continuous Training (CLI version)"
	@echo "  make docker     — build Docker image"
	@echo "  make mlflow     — open MLflow UI in browser"
	@echo "  make stop       — stop all running services"
	@echo "  make clean      — remove venv + all generated files"
	@echo "  make all        — setup + test + train + serve + dashboard"
	@echo ""

## ── Entry point ───────────────────────────────────────────────────────────────
all: setup test train serve drift retrain
	@echo ""
	@echo "Full MLOps pipeline complete!"
	@echo "  MLflow UI  : http://localhost:$(MLFLOW_PORT)"
	@echo "  Serving API: http://localhost:$(API_PORT)"

## ── Setup ─────────────────────────────────────────────────────────────────────
setup:
	@echo ">>> Setting up virtual environment with Python 3.11..."
	$(PYTHON) -m venv $(VENV)
	$(PIP) install --upgrade pip -q
	$(PIP) install -r requirements.txt -q
	@echo ">>> Setup complete."

## ── CI gate ───────────────────────────────────────────────────────────────────
test:
	@echo ">>> Running test suite (CI gate)..."
	$(PYTEST) tests/ -v --tb=short
	@echo ">>> All tests passed ✅"

## ── MLflow server ─────────────────────────────────────────────────────────────
mlflow-server:
	@echo ">>> Starting MLflow server on port $(MLFLOW_PORT)..."
	@mkdir -p mlruns
	$(VENV)/bin/mlflow server \
		--host 127.0.0.1 \
		--port $(MLFLOW_PORT) \
		--backend-store-uri ./mlruns \
		--default-artifact-root ./mlruns \
		&> /tmp/mlflow_demo.log &
	@sleep 2
	@echo ">>> MLflow running at http://localhost:$(MLFLOW_PORT)"

mlflow:
	@open http://localhost:$(MLFLOW_PORT) 2>/dev/null || xdg-open http://localhost:$(MLFLOW_PORT) || echo "Open http://localhost:$(MLFLOW_PORT)"

## ── Feature store + training ──────────────────────────────────────────────────
train: mlflow-server
	@echo ">>> Generating features (Feature Store)..."
	@mkdir -p models
	$(PY) src/feature_store.py
	@echo ""
	@echo ">>> Training model v1..."
	$(PY) src/train.py --dataset features_v1.csv --run-name train_v1

## ── Serving ───────────────────────────────────────────────────────────────────
serve:
	@echo ">>> Starting model serving API on port $(API_PORT)..."
	$(VENV)/bin/uvicorn src.serve:app --host 0.0.0.0 --port $(API_PORT) &> /tmp/serve_demo.log &
	@sleep 2
	@curl -s http://localhost:$(API_PORT)/health | $(PY) -m json.tool || true
	@echo ">>> API running at http://localhost:$(API_PORT)"

stop:
	@echo ">>> Stopping serving API..."
	@pkill -f "uvicorn src.serve" 2>/dev/null && echo "stopped" || echo "not running"

## ── Drift simulation ──────────────────────────────────────────────────────────
drift:
	@echo ">>> Simulating data drift..."
	$(PY) src/simulate_drift.py

## ── Continuous training ───────────────────────────────────────────────────────
retrain:
	@echo ">>> Triggering Continuous Training (CT)..."
	$(PY) src/retrain.py
	@echo ""
	@echo ">>> Reloading model in serving API..."
	@curl -s http://localhost:$(API_PORT)/reload | $(PY) -m json.tool || true

## ── Docker ────────────────────────────────────────────────────────────────────
docker:
	@echo ">>> Building Docker image mlops-demo:latest..."
	docker build -t mlops-demo:latest .
	@echo ">>> Image built. Run with:"
	@echo "    docker run -p 8001:8001 mlops-demo:latest"

## ── Cleanup ───────────────────────────────────────────────────────────────────
clean:
	@echo ">>> Cleaning up..."
	@pkill -f "uvicorn src.serve" 2>/dev/null; true
	@pkill -f "mlflow server" 2>/dev/null; true
	rm -rf $(VENV) mlruns models reports __pycache__ src/__pycache__ .pytest_cache
	@echo ">>> Clean."

## ── Help ──────────────────────────────────────────────────────────────────────
help:
	@echo ""
	@echo "MLOps Demo — available targets:"
	@echo ""
	@echo "  make setup    — create venv, install dependencies"
	@echo "  make test     — run pytest CI gate"
	@echo "  make train    — generate features + train v1 model"
	@echo "  make serve    — start FastAPI model serving on :8001"
	@echo "  make drift    — simulate data drift, open HTML report"
	@echo "  make retrain  — trigger Continuous Training on drifted data"
	@echo "  make docker   — build Docker image"
	@echo "  make mlflow   — open MLflow UI in browser"
	@echo "  make stop     — stop serving API"
	@echo "  make clean    — remove venv + all generated files"
	@echo "  make all      — run the full pipeline end-to-end"
	@echo ""
