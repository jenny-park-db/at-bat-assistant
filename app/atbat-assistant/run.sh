#!/usr/bin/env bash
set -euo pipefail

# Local dev runner for the At-Bat Assistant API-only app.
# Mirrors the Databricks Apps entrypoint: `uvicorn main:app`.
#
# Requirements for a real run against Databricks:
#   - A configured Databricks CLI profile / OAuth (the agent uses WorkspaceClient).
#   - Agent config available as either:
#       * config/atbat_assistant.json  (produced by notebook 00_setup.ipynb), or
#       * the ATBAT_ASSISTANT_CONFIG_JSON env var.
#   - Set DISABLE_LAKEBASE=true to run without Lakebase memory while testing.

cd "$(dirname "$0")"

PYTHON_BIN=${PYTHON_BIN:-python3}
VENV_DIR=${VENV_DIR:-.venv}
PORT=${PORT:-8000}

echo "[setup] Using Python: $PYTHON_BIN"

if [[ ! -d "$VENV_DIR" ]]; then
  echo "[setup] Creating virtualenv at $VENV_DIR"
  "$PYTHON_BIN" -m venv "$VENV_DIR"
fi

# shellcheck source=/dev/null
source "$VENV_DIR/bin/activate"

echo "[setup] Upgrading pip/setuptools/wheel"
python -m pip install --upgrade pip setuptools wheel

echo "[setup] Installing requirements"
pip install -r requirements.txt

echo "[run] Starting uvicorn on 0.0.0.0:$PORT"
exec uvicorn main:app --host 0.0.0.0 --port "$PORT"
