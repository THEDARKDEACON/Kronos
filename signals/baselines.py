"""Baseline cross-sectional signals for research evaluation."""

from __future__ import annotations

from typing import Dict, Optional

import numpy as np
import pandas as pd


def _close_series(ohlcv: Dict[str, pd.DataFrame], as_of: Optional[str] = None) -> pd.DataFrame:
    cutoff = pd.Timestamp(as_of) if as_of else None
    cols = {}
    for t, df in ohlcv.items():
        if "timestamps" not in df.columns or "close" not in df.columns:
            continue
        s = df.sort_values("timestamps").set_index("timestamps")["close"].astype(float)
        if cutoff is not None:
            s = s[s.index <= cutoff]
        cols[t] = s
    return pd.DataFrame(cols)


def momentum_12_1(ohlcv: Dict[str, pd.DataFrame], as_of: Optional[str] = None) -> pd.Series:
    """12-1 month momentum: return from t-252 to t-21."""
    px = _close_series(ohlcv, as_of)
    if px.empty or len(px) < 252:
        return pd.Series(dtype=float)
    # Use last available row as t
    end = px.iloc[-1]
    lag21 = px.iloc[-22] if len(px) >= 22 else px.iloc[0]
    lag252 = px.iloc[-253] if len(px) >= 253 else px.iloc[0]
    return (lag21 / lag252 - 1.0).replace([np.inf, -np.inf], np.nan).dropna()


def reversal_5d(ohlcv: Dict[str, pd.DataFrame], as_of: Optional[str] = None) -> pd.Series:
    """5-day reversal: negative short-term return."""
    px = _close_series(ohlcv, as_of)
    if px.empty or len(px) < 6:
        return pd.Series(dtype=float)
    ret = px.iloc[-1] / px.iloc[-6] - 1.0
    return (-ret).replace([np.inf, -np.inf], np.nan).dropna()


def low_vol_60d(ohlcv: Dict[str, pd.DataFrame], as_of: Optional[str] = None) -> pd.Series:
    """Low volatility: negative of 60d realized vol (higher score = lower vol)."""
    px = _close_series(ohlcv, as_of)
    if px.empty or len(px) < 60:
        return pd.Series(dtype=float)
    rets = px.pct_change().tail(60)
    vol = rets.std()
    return (-vol).replace([np.inf, -np.inf], np.nan).dropna()


def equal_weight_scores(tickers) -> pd.Series:
    return pd.Series(1.0, index=list(tickers))


def compute_all_baselines(
    ohlcv: Dict[str, pd.DataFrame],
    as_of: Optional[str] = None,
) -> pd.DataFrame:
    frames = {
        "momentum_12_1": momentum_12_1(ohlcv, as_of),
        "reversal_5d": reversal_5d(ohlcv, as_of),
        "low_vol_60d": low_vol_60d(ohlcv, as_of),
    }
    return pd.DataFrame(frames)
