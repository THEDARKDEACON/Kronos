"""
Panel-driven walk-forward — reads state/signals/panel instead of re-running models.

Use --live-parity on simulator/backtest.py for full pipeline spot checks.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
import pandas as pd

from config.paths import EXPERIMENTS_DIR, SIGNALS_PANEL_DIR, ensure_state_dirs
from kronos_logging import get_logger
from portfolio.constraints import PortfolioConstraints
from portfolio.optimizer import construct_portfolio
from simulator.backtest import _realised_return, _monthly_dates
from simulator.costs import estimate_rebalance_cost_bps

logger = get_logger("panel_backtest")


def load_kronos_panel_date(date: str) -> Optional[pd.DataFrame]:
    path = SIGNALS_PANEL_DIR / "kronos" / f"{date}.parquet"
    if not path.exists():
        return None
    df = pd.read_parquet(path)
    if "Ticker" in df.columns:
        df = df.set_index("Ticker")
    return df


def run_panel_backtest(
    start: str,
    end: str,
    ohlcv_dict: Dict[str, pd.DataFrame],
    fundamentals_df: pd.DataFrame,
    horizon: int = 5,
) -> dict:
    ensure_state_dirs()
    dates = _monthly_dates(start, end)
    equity = 1.0
    peak = 1.0
    prev = None
    curve = []
    for d in dates:
        signals = load_kronos_panel_date(d)
        if signals is None or signals.empty:
            logger.info("No panel for %s — skip", d)
            continue
        if "Predicted_Return" not in signals.columns and "Score" in signals.columns:
            signals = signals.copy()
            signals["Predicted_Return"] = signals["Score"] * 0.01
        cons = PortfolioConstraints.from_config({"mode": "long_only"})
        port = construct_portfolio(signals, fundamentals_df, ohlcv_dict, prev_weights=prev, constraints=cons)
        if port.empty:
            continue
        weights = port["Weight"]
        cost = estimate_rebalance_cost_bps(
            prev, weights.to_dict(), ohlcv_dict=ohlcv_dict, floor_bps=5.0
        )
        gross, _ = _realised_return(ohlcv_dict, weights, d, horizon_trading_days=horizon)
        net = gross - cost
        equity *= 1 + net
        peak = max(peak, equity)
        dd = (peak - equity) / peak
        curve.append({"date": d, "value": equity, "net_ret": net, "drawdown": dd})
        prev = weights.to_dict()
        logger.info("%s net=%.2f%% equity=%.4f", d, net * 100, equity)

    out = {"equity_curve": curve, "final_value": equity, "mode": "panel"}
    EXPERIMENTS_DIR.mkdir(parents=True, exist_ok=True)
    path = EXPERIMENTS_DIR / "panel_backtest_results.json"
    path.write_text(json.dumps(out, indent=2))
    logger.info("Wrote %s", path)
    return out


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--start", required=True)
    parser.add_argument("--end", default=None)
    parser.add_argument("--horizon", type=int, default=5)
    args = parser.parse_args()
    end = args.end or pd.Timestamp.now().strftime("%Y-%m-%d")
    print("Panel backtest requires pre-loaded ohlcv/fundamentals — use as library or extend CLI.")
    print(f"Would run {args.start} → {end}, horizon={args.horizon}")


if __name__ == "__main__":
    main()
