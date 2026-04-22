#!/usr/bin/env bash
# run_demo.sh — One-shot MLOps demo runner
# Usage: bash run_demo.sh
set -e

CYAN='\033[0;36m'
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
BOLD='\033[1m'
NC='\033[0m'

banner() { echo -e "\n${CYAN}${BOLD}═══ $1 ═══${NC}\n"; }

banner "MLOps Local Demo"
echo -e "${YELLOW}This script will walk through the full MLOps lifecycle:${NC}"
echo "  1. Feature Store (generate data)"
echo "  2. CI Gate (run tests)"
echo "  3. Training + MLflow logging"
echo "  4. Model Serving (FastAPI)"
echo "  5. Drift Simulation + HTML Report"
echo "  6. Continuous Training (retrain on new distribution)"
echo ""
read -p "Press Enter to start..."

# ── 1. Setup ──────────────────────────────────────────────────────────────────
banner "Step 1 / 6 — Environment Setup"
make setup

# ── 2. CI Tests ───────────────────────────────────────────────────────────────
banner "Step 2 / 6 — CI Gate: Running Tests"
make test
echo -e "${GREEN}✅  All tests passed — model is deployable${NC}"

# ── 3. Train ──────────────────────────────────────────────────────────────────
banner "Step 3 / 6 — Feature Store + Training Pipeline"
make train
echo ""
echo -e "${GREEN}✅  Model v1 trained and registered in MLflow${NC}"
echo -e "    Open MLflow UI: ${BOLD}http://localhost:5050${NC}"
echo ""
read -p "Press Enter to start the serving API..."

# ── 4. Serve ──────────────────────────────────────────────────────────────────
banner "Step 4 / 6 — Model Serving"
make serve
echo ""
echo -e "${GREEN}✅  API running at http://localhost:8001${NC}"
echo "    Try it:"
echo '    curl -X POST http://localhost:8001/predict \'
echo '         -H "Content-Type: application/json" \'
echo '         -d '"'"'{"distance_km": 5.2, "hour": 17, "day_of_week": 1, "is_peak": 1, "weather_score": 0.3}'"'"
echo ""
read -p "Press Enter to simulate data drift..."

# ── 5. Drift ──────────────────────────────────────────────────────────────────
banner "Step 5 / 6 — Drift Simulation + Monitoring"
make drift
echo ""
echo -e "${YELLOW}⚠️  Drift detected — RMSE degraded. A browser window opened with the report.${NC}"
echo ""
read -p "Press Enter to trigger Continuous Training..."

# ── 6. Retrain ────────────────────────────────────────────────────────────────
banner "Step 6 / 6 — Continuous Training (CT)"
make retrain

# ── Done ──────────────────────────────────────────────────────────────────────
echo ""
echo -e "${GREEN}${BOLD}═══ Demo Complete ═══${NC}"
echo ""
echo "  MLflow UI    : http://localhost:5050  (experiment runs, model registry)"
echo "  Serving API  : http://localhost:8001  (predict, health, metrics)"
echo "  Drift Report : reports/drift_report.html"
echo ""
echo "  Run 'make stop' to shut down the serving API."
echo "  Run 'make clean' to remove all generated files."
echo ""
