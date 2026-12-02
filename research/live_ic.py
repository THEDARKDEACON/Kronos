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

    # Judge only at check weeks (every `check_every_weeks` from min_weeks; 1 = weekly).
    # A stop or confirmation at an earlier check stays in force (sequential test).
    every = max(1, int(cfg.get("check_every_weeks", 1)))
    checks = list(range(min_weeks, n + 1, every))
    status, reasons, judged_at = CONTINUE, [], checks[-1]
    for k in checks:
        status, reasons, floor = _judge(ics.iloc[:k], cfg)
        judged_at = k
        if status in (STOP, CONFIRMED):
            break
    out["status"] = status
    out["judged_at_week"] = judged_at
    out["stop_floor"] = floor
    out["next_check_week"] = None if status in (STOP, CONFIRMED) else judged_at + every
    out["reasons"] = [f"judged at week {judged_at}: {r}" for r in reasons]
    return out


def _judge(ics: pd.Series, cfg: Dict):
    """Stage-10 rules on the first k weekly ICs. Returns (status, reasons, stop_floor)."""
    k = len(ics)
    mean = float(ics.mean())
    sd = float(ics.std(ddof=1)) if k > 1 else 0.0
    t = mean / (sd / np.sqrt(k)) if sd > 0 else None
    bt_mean = float(cfg.get("backtest_mean_ic", 0.029))
    bt_std = float(cfg.get("backtest_ic_std", 0.145))
    shortfall = float(cfg.get("stop_shortfall_se", 2.0))
    floor = bt_mean - shortfall * bt_std / np.sqrt(k)
    status, reasons = CONTINUE, []
    if mean < floor:
        status = STOP
        reasons.append(f"mean IC {mean:+.4f} < {floor:+.4f} (backtest {bt_mean:+.3f} - {shortfall} SE): "
                       "inconsistent with the backtest")
    if k >= int(cfg.get("stop_nonpositive_after_weeks", 26)) and mean <= 0:
        status = STOP
        reasons.append(f"mean IC {mean:+.4f} <= 0 after {k} weeks")
    if (status != STOP and k >= int(cfg.get("confirm_after_weeks", 52)) and t is not None
            and t >= float(cfg.get("confirm_t_stat", 2.0))):
        status = CONFIRMED
        reasons.append(f"live t-stat {t:.2f} >= {cfg.get('confirm_t_stat', 2.0)}")
    if status == CONTINUE:
        reasons.append("consistent with backtest so far; keep collecting")
    return status, reasons, float(floor)
