"""
Frozen Kronos + 12-1 momentum rank blend.

Spec frozen 2026-11-22 from the out-of-sample evaluation in
state/experiments/kronos_oos_eval.md (PIT S&P 500, weekly, 5-day horizon,
2024-06-03..2026-11-09): 50/50 blend of the cross-sectional percentile ranks of
Kronos ``Score`` and ``momentum_12_1``. IC +0.029, t +2.27 gross, but chosen
after seeing results, so it is on probation until the paper gate in
config/go_live.yaml passes. Do not tune these knobs during paper trading.

Output columns match what portfolio.optimizer expects:
  Score            blended rank (candidate selection, higher is better)
  Predicted_Return horizon expected return, Grinold alpha = IC * vol_h * z
"""

from __future__ import annotations

from typing import Dict, Optional

import numpy as np
import pandas as pd

from signals.baselines import _close_series, momentum_12_1

FROZEN_SPEC = {
    # Signal inputs, exactly as evaluated. In blend mode these override
    # config/strategy.yaml and env vars (MODEL_SIZE, KRONOS_SAMPLE_COUNT, ...).
    "model_size": "small",
    "sample_count": 10,
    "temperature": 1.0,
    "top_p": 0.9,
    "horizon_days": 5,
    "lookback_days": 400,
    "rebalance_frequency": "daily",    # pipeline runs: signals, live IC, risk checks (not trades)
    # Stage 5 decision (research/PREREGISTRATION.md): the blend's IC holds to 21
    # days and a 4-week hold is at least as good net of costs, so the target
    # portfolio refreshes every 4th week; weeks in between only finish moving
    # toward it or de-risk.
    "target_refresh_weeks": 4,
    "refresh_anchor": "2026-11-30",     # a Monday; refresh weeks are anchor + 4k weeks
    # Blend
    "kronos_column": "Score",
    "kronos_weight": 0.5,
    "momentum_weight": 0.5,
    "assumed_ic": 0.02,  # below the measured 0.029 on purpose
    # Construction (stage 12, user decision 2026-12-03): the tested research book —
    # equal-weight top fifth by blend score, fully invested. The CVXPY optimizer and
    # the macro overlay's gross cuts are NOT used for the frozen blend (as configured
    # the optimizer held ~15% gross; the overlay cost ~7% p.a. in the replay).
    "construction": "ew_top_quintile",
    "top_fraction": 0.20,
    "gross": 1.0,
    "vol_window": 60,
}


def frozen_overrides(cfg: Dict, requested_model_size: Optional[str] = None) -> Dict[str, tuple]:
    """Return {setting: (configured, frozen)} for settings that differ from the spec."""
    configured = {
        "model_size": requested_model_size or cfg.get("model_size"),
        "sample_count": cfg.get("sample_count"),
        "temperature": cfg.get("temperature"),
        "top_p": cfg.get("top_p"),
        "horizon_days": cfg.get("signal_horizon_days"),
        "lookback_days": cfg.get("lookback_days"),
        "rebalance_frequency": (cfg.get("rebalance") or {}).get("frequency"),
    }
    out = {}
    for key, value in configured.items():
        if value is None:
            continue
        frozen = FROZEN_SPEC[key]
        same = str(value).lower() == str(frozen).lower()
        if isinstance(frozen, (int, float)) and not isinstance(frozen, bool):
            try:
                same = float(value) == float(frozen)
            except (TypeError, ValueError):
                same = False
        if not same:
            out[key] = (value, frozen)
    return out


def _realized_vol_annual(
    ohlcv: Dict[str, pd.DataFrame], as_of: Optional[str], window: int
) -> pd.Series:
    px = _close_series(ohlcv, as_of)
    if px.empty:
        return pd.Series(dtype=float)
    rets = px.pct_change().tail(window)
    return rets.std() * np.sqrt(252)


def kronos_momentum_blend(
    kronos_signals: pd.DataFrame,
    ohlcv: Dict[str, pd.DataFrame],
    as_of_date: Optional[str] = None,
    horizon_days: int = 5,
    spec: Optional[Dict] = None,
) -> pd.DataFrame:
    """Blend Kronos with 12-1 momentum. Names missing either input are dropped."""
    spec = {**FROZEN_SPEC, **(spec or {})}
    kcol = spec["kronos_column"]
    if kronos_signals.empty or kcol not in kronos_signals.columns:
        return pd.DataFrame()

    mom = momentum_12_1(ohlcv, as_of_date).rename("Momentum_12_1")
    df = pd.concat([kronos_signals[kcol].rename("Kronos_Score"), mom], axis=1).dropna()
    if len(df) < 10:
        return pd.DataFrame()

    blend = (
        spec["kronos_weight"] * df["Kronos_Score"].rank(pct=True)
        + spec["momentum_weight"] * df["Momentum_12_1"].rank(pct=True)
    )
    z = (blend - blend.mean()) / (blend.std(ddof=0) or 1.0)

    vol = _realized_vol_annual(ohlcv, as_of_date, spec["vol_window"]).reindex(df.index)
    vol = vol.fillna(vol.median() if vol.notna().any() else 0.3).clip(lower=0.05)
    vol_h = vol * np.sqrt(horizon_days / 252.0)

    out = pd.DataFrame(
        {
            "Score": blend,
            "Blend_Z": z,
            "Predicted_Return": spec["assumed_ic"] * vol_h * z,
            "Pred_Vol": vol_h,
            "Kronos_Score": df["Kronos_Score"],
            "Kronos_Predicted_Return": kronos_signals["Predicted_Return"].reindex(df.index),
            "Momentum_12_1": df["Momentum_12_1"],
        }
    )
    out.index.name = "Ticker"
    return out.sort_values("Score", ascending=False)


def frozen_book(signals: pd.DataFrame, fundamentals_df: Optional[pd.DataFrame] = None,
                spec: Optional[Dict] = None) -> pd.DataFrame:
    """Equal-weight top fraction of names by blend Score, summing to the frozen gross."""
    spec = {**FROZEN_SPEC, **(spec or {})}
    sc = signals["Score"].dropna().sort_values(ascending=False)
    k = max(1, int(len(sc) * spec["top_fraction"]))
    top = sc.index[:k]
    sector = (fundamentals_df["Sector"].reindex(top).fillna("Unknown")
              if fundamentals_df is not None and "Sector" in fundamentals_df else pd.Series("Unknown", index=top))
    out = pd.DataFrame({
        "Sector": sector.values,
        "Weight": spec["gross"] / k,
        "Position": "LONG",
        "Predicted_Return": signals["Predicted_Return"].reindex(top).values,
    }, index=pd.Index(top, name="Ticker"))
    return out
