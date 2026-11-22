"""Build aggregated live dashboard payload (REST + WebSocket)."""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

import pandas as pd

from config.paths import CACHE_DIR

ROOT = Path(__file__).resolve().parent.parent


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


def _file_age_iso(path: Path) -> Optional[str]:
    if not path.exists():
        return None
    return datetime.fromtimestamp(path.stat().st_mtime, tz=timezone.utc).isoformat().replace(
        "+00:00", "Z"
    )


def sanitize(obj: Any) -> Any:
    """Make payloads JSON-safe (NaN/inf, enums, dataclasses, timestamps)."""
    import math
    from dataclasses import asdict, is_dataclass
    from datetime import date, datetime
    from enum import Enum

    if obj is None:
        return None
    if isinstance(obj, (str, bool)):
        return obj
    if isinstance(obj, int):
        return obj
    if isinstance(obj, float):
        if math.isnan(obj) or math.isinf(obj):
            return None
        return obj
    if isinstance(obj, Enum):
        return obj.value
    if isinstance(obj, (datetime, date)):
        return obj.isoformat()
    if is_dataclass(obj) and not isinstance(obj, type):
        return sanitize(asdict(obj))
    if isinstance(obj, dict):
        return {str(k): sanitize(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [sanitize(v) for v in obj]
    if hasattr(obj, "item") and callable(obj.item):
        try:
            return sanitize(obj.item())
        except (TypeError, ValueError):
            pass
    if hasattr(obj, "isoformat") and callable(obj.isoformat):
        try:
            return obj.isoformat()
        except (TypeError, ValueError):
            pass
    return obj


def build_live_payload() -> Dict[str, Any]:
    from dashboard.live_data import (
        _equity_delta_pct,
        compute_drift,
        load_backtest_results,
        load_broker_state,
        load_equity_history,
        load_latest_signals,
        load_live_news,
        load_risk_metrics,
        load_signal_ic_history,
        load_target_portfolio,
        load_trade_history,
    )
    from dashboard.pipeline_tracker import load_pipeline_status
    from dashboard.state import (
        ENSEMBLE_WEIGHTS_PATH,
        MANIFEST_PATH,
        SNAPSHOT_PATH,
        load_halt_state,
        load_provenance_bar,
    )

    snapshot = _read_json(SNAPSHOT_PATH) or {}
    manifest = _read_json(MANIFEST_PATH) or {}
    halt = load_halt_state()
    ensemble = _read_json(ENSEMBLE_WEIGHTS_PATH) or {}

    portfolio = load_target_portfolio()
    signals = load_latest_signals()
    broker = load_broker_state()
    drift = compute_drift(portfolio, broker)
    trades = load_trade_history()
    risk = load_risk_metrics()
    ic_history = load_signal_ic_history()
    news = load_live_news()
    equity_history = load_equity_history(days=30)

    alerts = []
    if halt.get("halted"):
        alerts.append({
            "level": "CRITICAL",
            "message": f"Manual trading halt: {halt.get('reason', '')}",
        })
    if snapshot.get("should_halt"):
        alerts.append({
            "level": "WARNING",
            "message": snapshot.get("halt_reason") or "Regime halt recommended",
        })
    regime = snapshot.get("regime") or {}
    if not regime and risk:
        adjustments = risk.get("adjustments") or {}
        metrics = risk.get("metrics") or {}
        regime = {
            "vix": adjustments.get("vix") or metrics.get("vix_level"),
            "current": snapshot.get("macro_regime"),
        }
    if regime.get("alert") and not snapshot.get("should_halt"):
        alerts.append({
            "level": "WARNING",
            "message": regime.get("alert_reason") or "Regime transition watch",
        })

    kpis = {
        "portfolio_value": None,
        "portfolio_value_delta": _equity_delta_pct(equity_history),
        "gross_exposure": snapshot.get("gross_exposure"),
        "gross_exposure_target": 1.0,
        "net_exposure": snapshot.get("net_exposure"),
        "net_exposure_label": "Long bias" if (snapshot.get("net_exposure") or 0) > 0 else "Short bias",
        "num_positions": snapshot.get("num_positions", 0),
        "macro_regime": snapshot.get("macro_regime"),
        "vix": regime.get("vix"),
        "trading_status": (
            snapshot.get("trading_status")
            or ("halted" if halt.get("halted") else "active")
        ),
    }
    if broker and broker.account:
        equity = broker.account.get("equity") or broker.account.get("portfolio_value")
        kpis["portfolio_value"] = float(equity) if equity else None
    elif equity_history:
        kpis["portfolio_value"] = equity_history[-1]["value"]

    fills = []
    if trades is not None and not trades.empty:
        for _, row in trades.tail(20).iterrows():
            fills.append(sanitize(row.to_dict()))

    sector_weights: Dict[str, float] = {}
    if portfolio is not None and not portfolio.empty and "Sector" in portfolio.columns:
        sector_weights = (
            portfolio.groupby("Sector")["Weight"].apply(lambda s: float(s.abs().sum())).to_dict()
        )

    return sanitize({
        "provenance": load_provenance_bar(),
        "alerts": alerts,
        "kpis": kpis,
        "pipeline_status": load_pipeline_status(),
        "snapshot": snapshot,
        "manifest": manifest,
        "halt_state": halt,
        "ensemble_weights": ensemble.get("weights", snapshot.get("ensemble_weights")),
        "equity_history": equity_history,
        "holdings": {
            "target": _df_to_records(portfolio),
            "actual": _df_to_records(broker.positions if broker else None),
            "drift": drift.to_dict(orient="records") if drift is not None else [],
        },
        "signals": _df_to_records(signals),
        "execution": {
            "fills": fills,
            "broker_connected": broker is not None,
            "broker_updated_at": broker.timestamp.isoformat() if broker else None,
        },
        "risk": risk,
        "sector_allocation": sector_weights,
        "news": news,
        "ic_history_available": ic_history is not None and len(ic_history) > 0,
        "backtest_available": load_backtest_results() is not None,
        "data_freshness": {
            "snapshot": _file_age_iso(SNAPSHOT_PATH),
            "positions": _file_age_iso(CACHE_DIR / "latest_positions.parquet"),
            "signals": _file_age_iso(CACHE_DIR / "latest_signals.parquet"),
            "equity": _file_age_iso(CACHE_DIR / "equity_history.json"),
        },
        "stream_ts": datetime.now(timezone.utc).isoformat().replace("+00:00", "Z"),
    })
