# Kronos Dashboard UI (React + Vite)

Figma-aligned frontend for the Kronos Quant Dashboard. Talks to `dashboard_api` over REST.

## Prerequisites

- Node.js 18+
- Dashboard API running on port 8000

## Quick start

```bash
# Terminal 1 — API backend
cd /path/to/Kronos
python3 scripts/run_dashboard_api.py

# Terminal 2 — populate cache (optional)
KRONOS_MODE=dry UNIVERSE_LIMIT=10 python3 scripts/run_production.py --once

# Terminal 3 — frontend
cd dashboard-ui
npm install
npm run dev
```

Open [http://localhost:5173](http://localhost:5173). Vite proxies `/api` → `http://localhost:8000`.

## Build for production

```bash
npm run build
npm run preview
```

Serve `dist/` behind nginx or Vercel. Set `VITE_API_PROXY` or configure reverse proxy to the FastAPI service.

## Screens

| Mode | API endpoint |
|------|----------------|
| Live Pipeline | `GET /api/v1/live` (polls every 30s) |
| Backtest Results | `GET /api/v1/backtest` |
| Research Analysis | `GET /api/v1/research/ic` |

## Controls

**Halt Trading** / **Resume** in the sidebar call `POST /api/v1/controls/halt` and require `DASHBOARD_API_KEY` in `.env` and the prompt.

## Environment

| Variable | Default |
|----------|---------|
| `VITE_API_PROXY` | `http://localhost:8000` (vite dev proxy target) |
