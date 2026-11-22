"""Transaction cost helpers for backtests — floor + optional market impact."""

from __future__ import annotations

from typing import Dict, Optional

import numpy as np
import pandas as pd


def estimate_rebalance_cost_bps(
    prev_weights: Optional[Dict[str, float]],
    new_weights: Dict[str, float],
    ohlcv_dict: Optional[Dict[str, pd.DataFrame]] = None,
    floor_bps: float = 5.0,
    portfolio_aum: float = 1_000_000.0,
    use_impact: bool = True,
) -> float:
    """
    Return total one-way cost in fractional units (not bps) for the rebalance.

    Floor is ``floor_bps`` per unit turnover; market impact adds above the floor
    when ADV is available.
    """
    prev = prev_weights or {}
    symbols = set(prev) | set(new_weights)
    turnover = sum(abs(new_weights.get(s, 0.0) - prev.get(s, 0.0)) for s in symbols)
    base = turnover * (floor_bps / 10_000.0)

    if not use_impact or not ohlcv_dict or turnover < 1e-8:
        return base

    impact_extra = 0.0
    try:
        from execution.market_impact import MarketImpactCalculator
        calc = MarketImpactCalculator()
        for s in symbols:
            delta = abs(new_weights.get(s, 0.0) - prev.get(s, 0.0))
            if delta < 1e-4 or s not in ohlcv_dict:
                continue
            df = ohlcv_dict[s]
            if "volume" not in df.columns or "close" not in df.columns or len(df) < 20:
                continue
            adv = float(df["volume"].tail(20).mean())
            px = float(df["close"].iloc[-1])
            if adv <= 0 or px <= 0:
                continue
            shares = delta * portfolio_aum / px
            participation = shares / adv
            # Simple square-root impact in bps
            impact_bps = 10.0 * np.sqrt(max(participation, 0.0))
            impact_extra += (impact_bps / 10_000.0) * delta
    except Exception:
        return base

    return max(base, base + impact_extra)
