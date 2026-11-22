#!/usr/bin/env bash
# Create / refresh the Kronos virtualenv and install pinned deps.
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"

PYTHON="${PYTHON:-python3}"
VENV="${VENV_DIR:-$ROOT/.venv}"

if [[ ! -d "$VENV" ]]; then
  echo "Creating venv at $VENV"
  "$PYTHON" -m venv "$VENV"
fi

# shellcheck disable=SC1091
source "$VENV/bin/activate"
pip install --upgrade pip wheel

if [[ -f requirements.lock ]]; then
  echo "Installing from requirements.lock"
  pip install -r requirements.lock
else
  echo "No requirements.lock — installing requirements.txt and generating lock"
  pip install -r requirements.txt
  pip install pyyaml pandas_market_calendars APScheduler scikit-learn
  pip freeze > requirements.lock
  echo "Wrote requirements.lock"
fi

# Ensure state dir exists
mkdir -p state/{cache,ic,signals/panel,archive,runs,experiments}
echo "KRONOS_STATE_DIR default: $ROOT/state"
echo "Activate with: source $VENV/bin/activate"
