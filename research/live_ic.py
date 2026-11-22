"""
Live IC judgement for the frozen blend (config/go_live.yaml ``live_ic``).

Pure functions over the production ic_history so the same rules drive the gate
checker, the per-run alpha monitor and tests.
"""

from __future__ import annotations

from typing import Dict, Optional

import numpy as np
import pandas as pd

COLLECTING = "collecting"
CONTINUE = "continue"
STOP = "stop"
CONFIRMED = "confirmed"


def _nyse_sessions(dates: pd.DatetimeIndex) -> pd.DatetimeIndex:
    """Keep dates that were NYSE sessions; fall back to weekdays without the calendar."""
    if dates.empty:
        return dates
    try:
        import pandas_market_calendars as mcal
        sched = mcal.get_calendar("NYSE").schedule(start_date=dates.min(), end_date=dates.max())
        sessions = pd.DatetimeIndex(sched.index).normalize()
        return dates[dates.isin(sessions)]
    except Exception:
        return dates[dates.weekday < 5]


def weekly_ic_series(
    ic_history: Optional[pd.DataFrame],
    column: str,
    start_date: Optional[str] = None,
) -> pd.Series:
    """
    One settled IC per week: the first NYSE session's observation in each
    ISO week, on or after start_date. Manual or weekend runs do not count, and
    weeks never overlap the 5-day horizon.
    """
    if ic_history is None or ic_history.empty or column not in ic_history.columns:
        return pd.Series(dtype=float)
    df = ic_history[["timestamp", column]].dropna()
    if df.empty:
        return pd.Series(dtype=float)
    s = pd.Series(df[column].astype(float).values, index=pd.to_datetime(df["timestamp"]).dt.normalize())
    s = s[~s.index.duplicated(keep="last")].sort_index()
    if start_date:
        s = s[s.index >= pd.Timestamp(start_date)]
    s = s[s.index.isin(_nyse_sessions(s.index))]
    if s.empty:
        return s
    iso = s.index.isocalendar()
    week_key = iso["year"].astype(str) + "-" + iso["week"].astype(str)
    return s.groupby(week_key.values).head(1)


def evaluate_live_ic(
    ic_history: Optional[pd.DataFrame],
    cfg: Dict,
) -> Dict:
    """Apply the pre-registered sequential rules. Returns status, stats and reasons."""
    column = cfg.get("column", "ensemble")
    ics = weekly_ic_series(ic_history, column, cfg.get("paper_start_date"))
    n = int(len(ics))
    bt_mean = float(cfg.get("backtest_mean_ic", 0.029))
    bt_std = float(cfg.get("backtest_ic_std", 0.145))
    min_weeks = int(cfg.get("min_weeks", 13))

    out: Dict = {
        "column": column,
        "n_weeks": n,
        "mean_ic": float(ics.mean()) if n else None,
        "std_ic": float(ics.std(ddof=1)) if n > 1 else None,
        "t_stat": None,
        "first_week": str(ics.index.min().date()) if n else None,
        "last_week": str(ics.index.max().date()) if n else None,
        "reasons": [],
    }
    if n > 1 and out["std_ic"]:
        out["t_stat"] = float(out["mean_ic"] / (out["std_ic"] / np.sqrt(n)))

    kronos = weekly_ic_series(ic_history, "kronos", cfg.get("paper_start_date"))
    out["kronos_alone_mean_ic"] = float(kronos.mean()) if len(kronos) else None

    if n < min_weeks:
        out["status"] = COLLECTING
        out["reasons"].append(f"{n}/{min_weeks} weeks settled")
        return out

    mean = out["mean_ic"]
    se_bt = bt_std / np.sqrt(n)
    floor = bt_mean - float(cfg.get("stop_shortfall_se", 2.0)) * se_bt
    out["stop_floor"] = float(floor)
    status = CONTINUE
    if mean < floor:
        status = STOP
        out["reasons"].append(
            f"mean IC {mean:+.4f} < {floor:+.4f} (backtest {bt_mean:+.3f} - "
            f"{cfg.get('stop_shortfall_se', 2.0)} SE): inconsistent with the backtest"
        )
    if n >= int(cfg.get("stop_nonpositive_after_weeks", 26)) and mean <= 0:
        status = STOP
        out["reasons"].append(f"mean IC {mean:+.4f} <= 0 after {n} weeks")
    if (
        status != STOP
        and n >= int(cfg.get("confirm_after_weeks", 52))
        and out["t_stat"] is not None
        and out["t_stat"] >= float(cfg.get("confirm_t_stat", 2.0))
    ):
        status = CONFIRMED
        out["reasons"].append(f"live t-stat {out['t_stat']:.2f} >= {cfg.get('confirm_t_stat', 2.0)}")
    if status == CONTINUE:
        out["reasons"].append("consistent with backtest so far; keep collecting")
    out["status"] = status
    return out
