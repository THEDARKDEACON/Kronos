#!/usr/bin/env bash
# Restart dashboard API + UI (kills existing processes on ports 8000/5173).
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"

echo "Stopping existing dashboard processes..."
pkill -f "scripts/run_dashboard_api.py" 2>/dev/null || true
pkill -f "dashboard-ui/node_modules/.bin/vite" 2>/dev/null || true
sleep 1

echo "Starting API (port 8000, auto-reload on)..."
DASHBOARD_API_RELOAD=1 python3 scripts/run_dashboard_api.py &
API_PID=$!
sleep 2

if curl -sf http://localhost:8000/api/v1/health >/dev/null; then
  echo "API OK: http://localhost:8000/api/v1/health"
else
  echo "API failed to start — check logs above"
  exit 1
fi

echo "Starting UI (port 5173)..."
python3 scripts/run_dashboard_ui.py &
echo ""
echo "Dashboard: http://localhost:5173"
echo "API PID: $API_PID"
echo "To refresh pipeline data quickly:"
echo "  KRONOS_MODE=dry UNIVERSE_LIMIT=10 python3 scripts/run_production.py --once"
