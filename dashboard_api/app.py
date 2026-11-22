"""FastAPI backend for the Kronos Figma dashboard."""

from __future__ import annotations

import hmac
import json
import os
from pathlib import Path
from typing import Any, Dict, List, Optional

import pandas as pd
from fastapi import Depends, FastAPI, Header, HTTPException, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

from dashboard_api.live_payload import build_live_payload, sanitize

ROOT = Path(__file__).resolve().parent.parent

app = FastAPI(
    title="Kronos Dashboard API",
    version="1.0.0",
    description="REST API powering the Kronos Quant Dashboard (Live / Backtest / Research)",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=os.getenv(
        "DASHBOARD_CORS_ORIGINS", "http://localhost:5173,http://127.0.0.1:5173"
    ).split(","),
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)


def _require_control_key(x_dashboard_key: Optional[str] = Header(None)) -> None:
    expected = os.getenv("DASHBOARD_API_KEY")
    if not expected:
        # Fail closed: halt/resume must never be open to anyone who can reach the port.
        raise HTTPException(
            status_code=503, detail="Controls disabled: set DASHBOARD_API_KEY to enable"
        )
    if not x_dashboard_key or not hmac.compare_digest(x_dashboard_key, expected):
        raise HTTPException(status_code=401, detail="Invalid dashboard API key")


class HaltRequest(BaseModel):
    reason: str = "Manual halt via dashboard API"


def _df_to_records(df: Optional[pd.DataFrame]) -> List[Dict]:
    if df is None or df.empty:
        return []
    out = df.reset_index()
    if "index" in out.columns and "Ticker" not in out.columns:
        out = out.rename(columns={"index": "Ticker"})
    return json.loads(out.to_json(orient="records"))


def _read_json(path: Path) -> Optional[Dict]:
    if not path.exists():
        return None
    with open(path) as f:
        return json.load(f)


def _sanitize(obj: Any) -> Any:
    return sanitize(obj)


@app.get("/api/v1/health")
def health():
    return {"status": "ok", "service": "kronos-dashboard-api"}


@app.get("/api/v1/provenance")
def get_provenance():
    from dashboard.state import load_provenance_bar

    return load_provenance_bar()


@app.get("/api/v1/pipeline/status")
def get_pipeline_status():
    from dashboard.pipeline_tracker import load_pipeline_status

    data = load_pipeline_status()
    if not data:
        return {"overall_status": "idle", "steps": [], "message": "No pipeline run recorded"}
    return data


@app.get("/api/v1/manifest/latest")
def get_latest_manifest():
    from dashboard.state import MANIFEST_PATH

    data = _read_json(MANIFEST_PATH)
    if not data:
        raise HTTPException(status_code=404, detail="No run manifest — run the pipeline first")
    return data


@app.get("/api/v1/live")
def get_live_dashboard():
    """Aggregated payload for the Live Pipeline Figma screen."""
    return build_live_payload()


@app.websocket("/api/v1/ws/live")
async def ws_live_dashboard(websocket: WebSocket):
    """Push live dashboard updates (default every 5s)."""
    import asyncio

    await websocket.accept()
    interval = float(os.getenv("DASHBOARD_WS_INTERVAL_SEC", "5"))
    loop = asyncio.get_running_loop()
    try:
        while True:
            payload = await loop.run_in_executor(None, build_live_payload)
            await websocket.send_json(payload)
            await asyncio.sleep(interval)
    except WebSocketDisconnect:
        pass


@app.get("/api/v1/portfolio/target")
def get_target_portfolio():
    from dashboard.live_data import load_target_portfolio

    return {"positions": _df_to_records(load_target_portfolio())}


@app.get("/api/v1/portfolio/actual")
def get_actual_portfolio():
    from dashboard.live_data import load_broker_state

    broker = load_broker_state()
    if broker is None:
        return {"connected": False, "positions": []}
    return {"connected": True, "account": broker.account, "positions": _df_to_records(broker.positions)}


@app.get("/api/v1/portfolio/drift")
def get_portfolio_drift():
    from dashboard.live_data import compute_drift, load_broker_state, load_target_portfolio

    drift = compute_drift(load_target_portfolio(), load_broker_state())
    return {"drift": drift.to_dict(orient="records") if drift is not None else []}


@app.get("/api/v1/execution/fills")
def get_fills(limit: int = 50):
    from dashboard.live_data import load_trade_history

    trades = load_trade_history()
    if trades is None or trades.empty:
        return {"fills": []}
    return {"fills": json.loads(trades.tail(limit).to_json(orient="records"))}


@app.get("/api/v1/research/ic")
def get_ic_research():
    from dashboard.live_data import load_signal_ic_history
    from dashboard.state import ENSEMBLE_WEIGHTS_PATH

    ic = load_signal_ic_history()
    ensemble = _read_json(ENSEMBLE_WEIGHTS_PATH) or {}

    payload: Dict[str, Any] = {
        "ensemble_weights": ensemble.get("weights"),
        "models": {
            "kronos": {"available": False, "series": []},
            "sentiment": {"available": False, "series": []},
            "macro": {"available": False, "series": []},
        },
        "pending_settlement": None,
    }

    if ic is not None and not ic.empty:
        if "kronos" in ic.columns:
            payload["models"]["kronos"] = {
                "available": True,
                "series": ic["kronos"].dropna().tail(60).tolist(),
                "latest": float(ic["kronos"].dropna().iloc[-1]) if ic["kronos"].notna().any() else None,
            }
        if "sentiment" in ic.columns and ic["sentiment"].notna().any():
            payload["models"]["sentiment"] = {
                "available": True,
                "series": ic["sentiment"].dropna().tail(60).tolist(),
            }
        if "macro" in ic.columns and ic["macro"].notna().any():
            payload["models"]["macro"] = {
                "available": True,
                "series": ic["macro"].dropna().tail(60).tolist(),
            }

    pending_path = ROOT / "research/pending_predictions.parquet"
    if pending_path.exists():
        pending = pd.read_parquet(pending_path)
        unsettled = pending[pending["settled"] == False] if "settled" in pending.columns else pending
        payload["pending_settlement"] = len(unsettled)

    return payload


@app.get("/api/v1/backtest")
def get_backtest_results():
    from dashboard.live_data import load_backtest_results

    data = load_backtest_results()
    if not data:
        raise HTTPException(
            status_code=404,
            detail="No backtest results — run: python3 simulator/backtest.py",
        )
    return data


@app.get("/api/v1/audit")
def get_audit_log(limit: int = 100):
    path = ROOT / "data/audit/audit.jsonl"
    if not path.exists():
        return {"entries": []}
    lines = path.read_text().strip().splitlines()
    entries = [json.loads(line) for line in lines[-limit:]]
    return {"entries": entries}


@app.post("/api/v1/controls/halt", dependencies=[Depends(_require_control_key)])
def halt_trading(body: HaltRequest):
    from dashboard.state import set_manual_halt

    return {"ok": True, "halt_state": set_manual_halt(body.reason)}


@app.post("/api/v1/controls/resume", dependencies=[Depends(_require_control_key)])
def resume_trading():
    from dashboard.state import clear_manual_halt

    return {"ok": True, "halt_state": clear_manual_halt()}


@app.get("/api/v1/research/evaluation")
def get_evaluation_report(signal: str = "candidate"):
    """Latest research evaluation report from state/experiments or experiments/."""
    try:
        from config.paths import EXPERIMENTS_DIR
        candidates = [
            EXPERIMENTS_DIR / f"eval_{signal}.json",
            ROOT / "experiments" / f"eval_{signal}.json",
            ROOT / "state" / "experiments" / f"eval_{signal}.json",
        ]
    except Exception:
        candidates = [ROOT / "experiments" / f"eval_{signal}.json"]
    for path in candidates:
        if path.exists():
            return _read_json(path)
    raise HTTPException(status_code=404, detail=f"No evaluation report for signal={signal}")


@app.get("/api/v1/risk/pretrade")
def get_pretrade_status():
    """Kill switch + last pre-trade gate summary (if any)."""
    from risk.pre_trade import kill_switch_active, KILL_SWITCH_FILE

    summary_path = ROOT / "state" / "runs" / "last_pretrade.json"
    summary = _read_json(summary_path) if summary_path.exists() else None
    return {
        "kill_switch": kill_switch_active(),
        "kill_switch_path": str(KILL_SWITCH_FILE),
        "last_gate": summary,
    }


@app.get("/api/v1/config/go-live")
def get_go_live_gates():
    path = ROOT / "config" / "go_live.yaml"
    if not path.exists():
        raise HTTPException(status_code=404, detail="go_live.yaml missing")
    try:
        import yaml
        return yaml.safe_load(path.read_text())
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc))
