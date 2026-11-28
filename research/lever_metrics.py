"""
Shared metrics for Stage 9 performance levers.

Reuses WML/vol helpers from research.mom_vol_scale and SPY loading from
research.spy_cap_eval. Does not mutate FROZEN_SPEC.
"""

from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

from config.paths import EXPERIMENTS_DIR
from research.macro_control import _momentum, _p, mondays, universe
from research.mom_vol_scale import (  # noqa: F401 — re-export
    VOL_WINDOW,
    daily_wml_returns,
    realized_vol,
    scale_barroso,
    scale_moreira,
)
from research.stages_4_6 import nw_mean
from research.spy_cap_eval import _spy as load_spy

OOS_DIR = EXPERIMENTS_DIR / "kronos_oos" / "kronos_eval"
MC = EXPERIMENTS_DIR / "macro_control"
OOS_START, OOS_END = "2024-06-03", "2026-11-09"
HORIZON = 5
COST_5 = 0.0005
COST_10 = 0.0010


def combined_close() -> pd.DataFrame:
    long = pd.read_parquet(MC / "closes_long.parquet")
    p = pd.read_parquet(OOS_DIR / "prices.parquet")
    p["timestamps"] = pd.to_datetime(p["timestamps"]).dt.tz_localize(None)
    oos = p.pivot_table(index="timestamps", columns="ticker", values="close")
    return oos.combine_first(long).sort_index()


def oos_close() -> pd.DataFrame:
    p = pd.read_parquet(OOS_DIR / "prices.parquet")
    p["timestamps"] = pd.to_datetime(p["timestamps"]).dt.tz_localize(None)
    return p.pivot_table(index="timestamps", columns="ticker", values="close").sort_index()


def load_signal(d: pd.Timestamp, signals_dir: Optional[Path] = None) -> pd.DataFrame:
    root = signals_dir or (OOS_DIR / "signals")
    f = root / f"{d.date()}.parquet"
    return pd.read_parquet(f) if f.exists() else pd.DataFrame()


def frozen_blend(kronos_score: pd.Series, mom: pd.Series) -> pd.Series:
    df = pd.concat([kronos_score.rename("k"), mom.rename("m")], axis=1).dropna()
    if len(df) < 50:
        return pd.Series(dtype=float)
    return 0.5 * df["k"].rank(pct=True) + 0.5 * df["m"].rank(pct=True)


def select_top(score: pd.Series, mode: str = "quintile") -> List[str]:
    sc = score.dropna()
    if len(sc) < 50:
        return []
    if mode == "quintile":
        n = max(len(sc) // 5, 1)
    elif mode == "decile":
        n = max(len(sc) // 10, 1)
    elif mode == "top40":
        n = min(40, len(sc))
    else:
        raise ValueError(mode)
    return list(sc.nlargest(n).index)


def ic_spearman(score: pd.Series, fwd: pd.Series) -> float:
    x = pd.concat([score.rename("s"), fwd.rename("r")], axis=1).dropna()
    if len(x) < 50:
        return float("nan")
    return float(x["s"].corr(x["r"], method="spearman"))


def build_weekly_books(
    px: pd.DataFrame,
    signals_dir: Optional[Path] = None,
    select_mode: str = "quintile",
    start: str = OOS_START,
    end: str = OOS_END,
) -> Tuple[List[Dict], pd.Series]:
    """
    Each book: date, top, fwd (5-session stock returns), score, pred_std_med, spy_fwd.
    """
    spy = load_spy()
    books: List[Dict] = []
    for d in mondays(start, end):
        if d not in px.index:
            continue
        i = int(px.index.get_loc(d))
        if i < 252 or i + HORIZON >= len(px.index):
            continue
        sig = load_signal(d, signals_dir)
        if sig.empty or "Score" not in sig.columns:
            continue
        members = [t for t in universe(d) if t in px.columns]
        mom = _momentum(px, members, i)
        score = frozen_blend(sig["Score"], mom)
        if score.empty:
            continue
        fwd = (px.iloc[i + HORIZON][score.index] / px.iloc[i][score.index] - 1).dropna()
        score = score.reindex(fwd.index).dropna()
        fwd = fwd.reindex(score.index)
        top = select_top(score, select_mode)
        if len(top) < 5:
            continue
        spy_i = spy.index.searchsorted(px.index[i], side="right") - 1
        spy_j = spy.index.searchsorted(px.index[i + HORIZON], side="right") - 1
        if spy_i < 0 or spy_j <= spy_i or spy_j >= len(spy):
            continue
        spy_ret = float(spy.iloc[spy_j] / spy.iloc[spy_i] - 1)
        pred_med = float(sig["Pred_Std"].reindex(score.index).median()) if "Pred_Std" in sig.columns else float("nan")
        books.append(
            {
                "date": d,
                "top": top,
                "fwd": fwd,
                "score": score,
                "pred_std_med": pred_med,
                "spy_fwd": spy_ret,
            }
        )
    spy_fwd = pd.Series({b["date"]: b["spy_fwd"] for b in books})
    return books, spy_fwd


def scheme_ew_universe(ports: List[Dict], hold: int, cost: float) -> pd.Series:
    series = []
    for start in range(hold):
        held, prev_w, out = None, {}, []
        for w, p in enumerate(ports):
            c = 0.0
            if held is None or (w - start) % hold == 0:
                held = p["top"]
                new_w = {t: 1 / len(held) for t in held}
                c = cost * sum(abs(new_w.get(t, 0) - prev_w.get(t, 0)) for t in set(new_w) | set(prev_w))
                prev_w = new_w
            r = p["fwd"]
            alive = [t for t in held if t in r.index]
            out.append((r.reindex(alive).mean() - r.mean()) - c if alive else np.nan)
        series.append(pd.Series(out, index=[p["date"] for p in ports]))
    return pd.concat(series, axis=1).mean(axis=1)


def scheme_vs_spy(
    ports: List[Dict],
    spy_fwd: pd.Series,
    hold: int,
    cost: float,
    gross_by_date: Optional[Dict[pd.Timestamp, float]] = None,
) -> pd.Series:
    """Weekly strategy excess vs SPY (same forward window), optional per-date gross scale."""
    series = []
    for start in range(hold):
        held, prev_w, out = None, {}, []
        for w, p in enumerate(ports):
            c = 0.0
            if held is None or (w - start) % hold == 0:
                held = p["top"]
                new_w = {t: 1 / len(held) for t in held}
                c = cost * sum(abs(new_w.get(t, 0) - prev_w.get(t, 0)) for t in set(new_w) | set(prev_w))
                prev_w = new_w
            r = p["fwd"]
            alive = [t for t in held if t in r.index]
            if not alive:
                out.append(np.nan)
                continue
            sr = float(r.reindex(alive).mean()) - c
            g = 1.0
            if gross_by_date is not None:
                g = float(gross_by_date.get(p["date"], 1.0))
            # Scale active return vs cash: g * sr approximates delevering toward 0
            sr = g * sr
            sp = float(spy_fwd.get(p["date"], np.nan))
            out.append(sr - sp if np.isfinite(sp) else np.nan)
        series.append(pd.Series(out, index=[p["date"] for p in ports]))
    return pd.concat(series, axis=1).mean(axis=1)


def scheme_strat_return(
    ports: List[Dict],
    hold: int,
    cost: float,
    gross_by_date: Optional[Dict[pd.Timestamp, float]] = None,
) -> pd.Series:
    series = []
    for start in range(hold):
        held, prev_w, out = None, {}, []
        for w, p in enumerate(ports):
            c = 0.0
            if held is None or (w - start) % hold == 0:
                held = p["top"]
                new_w = {t: 1 / len(held) for t in held}
                c = cost * sum(abs(new_w.get(t, 0) - prev_w.get(t, 0)) for t in set(new_w) | set(prev_w))
                prev_w = new_w
            r = p["fwd"]
            alive = [t for t in held if t in r.index]
            if not alive:
                out.append(np.nan)
                continue
            sr = float(r.reindex(alive).mean()) - c
            g = float(gross_by_date.get(p["date"], 1.0)) if gross_by_date else 1.0
            out.append(g * sr)
        series.append(pd.Series(out, index=[p["date"] for p in ports]))
    return pd.concat(series, axis=1).mean(axis=1)


def ann_from_weekly(x: pd.Series) -> float:
    x = x.dropna()
    return float(x.mean() * 52) if len(x) else float("nan")


def sharpe_weekly(x: pd.Series) -> float:
    x = x.dropna()
    if len(x) < 20 or x.std() == 0:
        return float("nan")
    return float(x.mean() / x.std() * np.sqrt(52))


def summarize_book(
    ports: List[Dict],
    spy_fwd: pd.Series,
    hold: int = 4,
    cost: float = COST_5,
    gross_by_date: Optional[Dict[pd.Timestamp, float]] = None,
) -> Dict:
    xs = scheme_vs_spy(ports, spy_fwd, hold, cost, gross_by_date)
    ew = scheme_ew_universe(ports, hold, cost)
    # EW universe excess is not gross-scaled the same way; if gross set, scale active EW excess
    if gross_by_date is not None:
        scaled = []
        for d, v in ew.items():
            g = float(gross_by_date.get(d, 1.0))
            scaled.append(g * v if np.isfinite(v) else np.nan)
        ew = pd.Series(scaled, index=ew.index)
    nw = nw_mean(xs.dropna(), lags=4)
    return {
        "n": int(xs.notna().sum()),
        "spy_excess_ann": ann_from_weekly(xs),
        "spy_excess_sharpe": sharpe_weekly(xs),
        "ew_universe_excess_ann": ann_from_weekly(ew),
        "nw_mean": nw.get("mean"),
        "nw_se": nw.get("se"),
        "nw_t": nw.get("t"),
    }


def paired_sharpe_test(diff: pd.Series) -> Dict:
    """One-sided test that mean weekly excess-diff > 0 (proxy for Sharpe lift via return lift)."""
    r = nw_mean(diff.dropna(), lags=4)
    r["p"] = _p(r["t"], "greater") if r.get("t") is not None else 1.0
    r["holds"] = r.get("mean") is not None and r["mean"] > 0 and r["p"] < 0.05
    return r


def pre_oos_median_wml_vol(wml: pd.Series) -> float:
    """σ* from pre-OOS WML daily returns (through 2024-05-27)."""
    end = pd.Timestamp("2024-05-27")
    hist = wml.loc[:end].dropna()
    if len(hist) < VOL_WINDOW:
        return 0.142
    # rolling 126d vol series, take median of available estimates
    vols = []
    vals = hist.values
    for i in range(VOL_WINDOW, len(vals) + 1):
        window = vals[i - VOL_WINDOW : i]
        vols.append(float(np.sqrt(252.0 * np.mean(np.square(window)))))
    return float(np.median(vols)) if vols else 0.142
