"""Live data loaders for the Streamlit dashboard."""

from __future__ import annotations

import json
import os
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional

import pandas as pd

from config.paths import CACHE_DIR
EQUITY_HISTORY_PATH = CACHE_DIR / "equity_history.json"


@dataclass
class BrokerState:
    account: Dict
    positions: pd.DataFrame
    timestamp: datetime
    connected: bool = True


@dataclass
class LiveDashboardState:
    target_portfolio: Optional[pd.DataFrame] = None
    signals: Optional[pd.DataFrame] = None
    snapshot: Optional[Dict] = None
    broker: Optional[BrokerState] = None
    drift: Optional[pd.DataFrame] = None
    trades: Optional[pd.DataFrame] = None
    risk: Optional[Dict] = None
    messages: List[str] = field(default_factory=list)


def get_data_freshness_indicator(timestamp: Optional[datetime]) -> str:
    if timestamp is None:
        return "No data"
    age_minutes = (datetime.now() - timestamp).total_seconds() / 60
    if age_minutes < 1:
        return "Live (<1 min ago)"
    if age_minutes < 5:
        return f"{int(age_minutes)} min ago"
    if age_minutes < 30:
        return f"{int(age_minutes)} min ago"
    return f"{int(age_minutes)} min ago - Stale"


def _read_parquet_with_ts(path: Path) -> Optional[pd.DataFrame]:
    if not path.exists():
        return None
    df = pd.read_parquet(path)
    df.attrs["timestamp"] = datetime.fromtimestamp(path.stat().st_mtime)
    return df


def load_target_portfolio() -> Optional[pd.DataFrame]:
    df = _read_parquet_with_ts(CACHE_DIR / "latest_positions.parquet")
    if df is not None:
        return df
    if not CACHE_DIR.exists():
        return None
    files = list(CACHE_DIR.glob("positions_*.parquet"))
    if not files:
        return None
    latest = max(files, key=lambda p: p.stat().st_mtime)
    return _read_parquet_with_ts(latest)


def load_latest_signals() -> Optional[pd.DataFrame]:
    df = _read_parquet_with_ts(CACHE_DIR / "latest_signals.parquet")
    if df is not None:
        return df
    if not CACHE_DIR.exists():
        return None
    files = list(CACHE_DIR.glob("signals_*.parquet"))
    if not files:
        return None
    latest = max(files, key=lambda p: p.stat().st_mtime)
    return _read_parquet_with_ts(latest)


def load_pipeline_snapshot() -> Optional[Dict]:
    path = CACHE_DIR / "latest_snapshot.json"
    if not path.exists() and CACHE_DIR.exists():
        files = list(CACHE_DIR.glob("snapshot_*.json"))
        if files:
            path = max(files, key=lambda p: p.stat().st_mtime)
    if not path.exists():
        return None
    with open(path) as f:
        data = json.load(f)
    data["file_timestamp"] = datetime.fromtimestamp(path.stat().st_mtime)
    return data


def load_trade_history() -> Optional[pd.DataFrame]:
    path = CACHE_DIR / "trades.parquet"
    if not path.exists():
        return None
    df = pd.read_parquet(path)
    df.attrs["timestamp"] = datetime.fromtimestamp(path.stat().st_mtime)
    return df


def load_signal_ic_history() -> Optional[pd.DataFrame]:
    path = Path("./research/ic_history.parquet")
    if path.exists():
        return pd.read_parquet(path)
    return None


def load_backtest_results() -> Optional[Dict]:
    path = Path("./experiments/backtest_results.json")
    if path.exists():
        with open(path) as f:
            return json.load(f)
    return None


def load_risk_metrics() -> Optional[Dict]:
    try:
        from risk.regime_detector import UnifiedRegimeDetector

        detector = UnifiedRegimeDetector()
        metrics = detector.analyze_current_regime()
        adjustments = detector.get_risk_adjustment_factors(metrics)
        return {
            "metrics": {
                "vol_regime": metrics.vol_regime.value,
                "corr_regime": metrics.corr_regime.value,
                "vix_level": float(metrics.vix_level),
                "vix_percentile": float(metrics.vix_percentile),
                "avg_correlation": float(metrics.avg_correlation),
                "correlation_percentile": float(metrics.correlation_percentile),
                "realized_vol_20d": float(metrics.realized_vol_20d),
                "realized_vol_60d": float(metrics.realized_vol_60d),
                "timestamp": metrics.timestamp.isoformat(),
            },
            "adjustments": adjustments,
        }
    except Exception:
        return None


def load_equity_history(days: int = 30) -> List[Dict]:
    """
    Live account equity curve — Alpaca portfolio history with cache fallback.

    Returns list of {date, value, drawdown?, source}.
    """
    period_map = {30: "1M", 90: "3M", 365: "1A"}
    period = "1M"
    for threshold, p in sorted(period_map.items()):
        if days <= threshold:
            period = p
            break
    else:
        period = "1A"

    rows: List[Dict] = []
    if os.getenv("ALPACA_API_KEY") and os.getenv("ALPACA_SECRET_KEY"):
        try:
            from execution.broker_connector import create_broker

            mode = os.getenv("KRONOS_MODE", "dry").lower()
            broker = create_broker("alpaca", paper=(mode != "live"))
            if broker.connect() and hasattr(broker, "get_equity_history"):
                rows = broker.get_equity_history(period=period, timeframe="1D")
                broker.disconnect()
                if rows:
                    CACHE_DIR.mkdir(parents=True, exist_ok=True)
                    with open(EQUITY_HISTORY_PATH, "w") as f:
                        json.dump(
                            {"updated_at": datetime.now().isoformat(), "series": rows},
                            f,
                            indent=2,
                        )
        except Exception:
            pass

    if not rows and EQUITY_HISTORY_PATH.exists():
        try:
            with open(EQUITY_HISTORY_PATH) as f:
                cached = json.load(f)
            rows = cached.get("series", [])
        except Exception:
            rows = []

    if not rows:
        return []

    values = [r["value"] for r in rows if r.get("value")]
    peak = values[0] if values else 0.0
    out = []
    for r in rows:
        v = float(r.get("value", 0))
        if v > peak:
            peak = v
        dd = (peak - v) / peak if peak > 0 else 0.0
        out.append({
            "date": r.get("date", ""),
            "value": v,
            "drawdown": dd,
            "source": r.get("source", "cache"),
        })
    return out[-days:] if days else out


def _equity_delta_pct(series: List[Dict]) -> Optional[float]:
    if len(series) < 2:
        return None
    prev, last = series[-2]["value"], series[-1]["value"]
    if prev <= 0:
        return None
    return (last - prev) / prev


def load_broker_state(paper: Optional[bool] = None) -> Optional[BrokerState]:
    if not os.getenv("ALPACA_API_KEY") or not os.getenv("ALPACA_SECRET_KEY"):
        return None

    if paper is None:
        mode = os.getenv("KRONOS_MODE", "dry").lower()
        paper = mode != "live"

    try:
        from execution.broker_connector import create_broker

        broker = create_broker("alpaca", paper=paper)
        if not broker.connect():
            return None

        account = broker.get_account_info()
        positions_raw = broker.get_positions()
        broker.disconnect()

        rows = []
        equity = float(account.get("equity") or account.get("portfolio_value") or 0)
        for symbol, pos in positions_raw.items():
            mv = pos.quantity * pos.current_price
            weight = mv / equity if equity > 0 else 0.0
            rows.append({
                "Ticker": symbol,
                "Qty": pos.quantity,
                "Avg_Entry": pos.avg_entry_price,
                "Current": pos.current_price,
                "Market_Value": mv,
                "Weight": weight,
                "Unrealized_PnL": pos.unrealized_pnl,
                "Unrealized_PnL_Pct": (
                    (pos.current_price - pos.avg_entry_price) / pos.avg_entry_price * 100
                    if pos.avg_entry_price else 0.0
                ),
            })

        positions_df = pd.DataFrame(rows)
        if not positions_df.empty:
            positions_df = positions_df.set_index("Ticker")

        return BrokerState(
            account=account,
            positions=positions_df,
            timestamp=datetime.now(),
        )
    except Exception:
        return None


def _weight_series(portfolio: pd.DataFrame) -> pd.Series:
    if portfolio is None or portfolio.empty:
        return pd.Series(dtype=float)
    df = portfolio
    if "Weight" in df.columns:
        w = df["Weight"]
    elif "weight" in df.columns:
        w = df["weight"]
    else:
        return pd.Series(dtype=float)
    if w.index.name != "Ticker" and "Ticker" in df.columns:
        return df.set_index("Ticker")[w.name]
    return w


def compute_drift(
    target: Optional[pd.DataFrame],
    broker: Optional[BrokerState],
) -> Optional[pd.DataFrame]:
    if target is None or broker is None or broker.positions.empty:
        return None

    target_w = _weight_series(target)
    if target_w.index.name != "Ticker" and "Ticker" in target.columns:
        target_w = target.set_index("Ticker")["Weight"]

    actual_w = broker.positions["Weight"]
    tickers = sorted(set(target_w.index) | set(actual_w.index))
    rows = []
    for ticker in tickers:
        tw = float(target_w.get(ticker, 0.0))
        aw = float(actual_w.get(ticker, 0.0))
        rows.append({
            "Ticker": ticker,
            "Target_Weight": tw,
            "Actual_Weight": aw,
            "Drift": aw - tw,
            "Abs_Drift": abs(aw - tw),
        })

    return pd.DataFrame(rows).sort_values("Abs_Drift", ascending=False)


def load_live_news(tickers=None, max_articles=10) -> List[Dict]:
    """
    C-6 Fix: Passive reading from cache.
    The dashboard must never run ML inference on the UI thread.
    The background pipeline should write `latest_news.json` to the cache.
    """
    try:
        path = CACHE_DIR / "latest_news.json"
        if not path.exists():
            return []
            
        with open(path, "r") as f:
            cached = json.load(f)

        if isinstance(cached, dict):
            all_news = cached.get("articles", [])
        elif isinstance(cached, list):
            all_news = cached
        else:
            all_news = []
            
        if tickers:
            all_news = [n for n in all_news if n.get("ticker") in tickers]
            
        return all_news[:max_articles]
    except Exception:
        return []


def load_live_dashboard_state() -> LiveDashboardState:
    state = LiveDashboardState()
    state.target_portfolio = load_target_portfolio()
    state.signals = load_latest_signals()
    state.snapshot = load_pipeline_snapshot()
    state.broker = load_broker_state()
    state.trades = load_trade_history()
    state.risk = load_risk_metrics()
    state.drift = compute_drift(state.target_portfolio, state.broker)

    if state.target_portfolio is None:
        state.messages.append("No pipeline targets — run `python3 scripts/run_production.py --once`")
    if state.broker is None:
        state.messages.append("Broker not connected — set ALPACA_API_KEY / ALPACA_SECRET_KEY for live holdings")
    else:
        state.messages.append("Broker connected")

    return state
