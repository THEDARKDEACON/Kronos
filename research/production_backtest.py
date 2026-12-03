"""
Stage 12 (descriptive): expectation backtest of the PRODUCTION construction.

Replays pipeline.core.run_pipeline (frozen blend, CVXPY optimizer with caps, vol
target and beta band, macro overlay, regime halt) on the saved weekly Kronos
signals, plus run_production's execution rules (4-week target refresh, drawdown
ladder, turnover limiter, off-cycle trade rules), weekly. Macro and VIX data come
from the cached history so every date sees only what was known then.

  python -m research.production_backtest      # -> $KRONOS_STATE_DIR/experiments/production_backtest/
"""

from __future__ import annotations

import json
import math
import os
import sys
from pathlib import Path
from typing import Dict, List

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))

from config.paths import EXPERIMENTS_DIR  # noqa: E402

OUT = EXPERIMENTS_DIR / "production_backtest"
OOS_DIR = EXPERIMENTS_DIR / "kronos_oos" / "kronos_eval"
START, END = "2024-06-03", "2026-11-09"
COST = 0.0005
REFRESH_WEEKS = 4


class _CachedYF:
    """Serves yf.download(ticker, start, end) from the cached macro closes (end exclusive)."""

    def __init__(self, closes: pd.DataFrame):
        self.closes = closes

    def download(self, ticker, start=None, end=None, **_):
        if ticker not in self.closes.columns:
            return pd.DataFrame()
        s = self.closes[ticker].dropna()
        s = s[(s.index >= pd.Timestamp(start)) & (s.index < pd.Timestamp(end))]
        return pd.DataFrame({"Close": s})


class _SavedSignals:
    """Stands in for the Kronos generator: returns the saved signal file for the as-of date."""

    def __init__(self):
        self.temperature = self.top_p = None

    def generate_signals(self, ohlcv, lookback=None, as_of_date=None, pred_len=None, sample_count=None):
        sig = pd.read_parquet(OOS_DIR / "signals" / f"{pd.Timestamp(as_of_date).date()}.parquet")
        return sig[sig.index.isin(ohlcv.keys())]


def _patch_environment():
    import pipeline.core as pc
    import risk.regime_detector as rd
    import signals.macro_regime as mr
    closes = pd.read_parquet(EXPERIMENTS_DIR / "macro_control" / "macro_closes.parquet")
    closes.index = pd.to_datetime(closes.index).tz_localize(None)
    cached = _CachedYF(closes)
    mr.yf = cached
    rd.yf = cached
    pc.get_kronos_generator = lambda **_: _SavedSignals()
    pc.IC_TRACKER_AVAILABLE = False
    os.environ["SIGNAL_MODE"] = "kronos_momentum_blend"
    os.environ["KRONOS_UNIVERSE"] = "sp500"
    return pc


def weekly_pipeline(dates: List[pd.Timestamp]) -> Dict[pd.Timestamp, dict]:
    """One production pipeline run per Monday (prev_weights=None; turnover is handled by the limiter)."""
    pc = _patch_environment()
    p = pd.read_parquet(OOS_DIR / "prices.parquet")
    p["timestamps"] = pd.to_datetime(p["timestamps"]).dt.tz_localize(None)
    data = {t: g.drop(columns="ticker").sort_values("timestamps").reset_index(drop=True) for t, g in p.groupby("ticker")}
    out = {}
    for k, d in enumerate(dates):
        cut = {t: df[df["timestamps"] <= d].tail(380).reset_index(drop=True) for t, df in data.items()}
        cut = {t: df for t, df in cut.items() if len(df) >= 360}
        try:
            r = pc.run_pipeline(as_of_date=d.strftime("%Y-%m-%d"), ohlcv_override=cut, prev_weights=None,
                                long_only=True, use_ensemble=False, use_kelly=True, verbose=False, track_steps=False)
            out[d] = {"weights": pc.portfolio_to_weights(r.portfolio), "halt": bool(r.should_halt),
                      "gross_target": float(r.gross_target), "regime": r.macro_regime,
                      "scores": r.signals["Score"].dropna().to_dict()}
        except Exception as exc:  # recorded, the book simply keeps its holdings that week
            out[d] = {"weights": None, "halt": True, "gross_target": None, "regime": None, "error": str(exc)[:200]}
        print(f"  {d.date()} {len(out[d]['weights'] or {})} names halt={out[d]['halt']} "
              f"gross_target={out[d]['gross_target']}", flush=True)
    return out


CONSTRUCTIONS = ("production", "ew_quintile_overlay", "ew_quintile_full")


def target_weights(run: dict, construction: str) -> Dict[str, float]:
    """production = what the pipeline returns as configured; ew_* = the tested research book."""
    if construction == "production":
        return dict(run["weights"])
    sc = pd.Series(run["scores"]).sort_values(ascending=False)
    top = sc.index[: max(1, len(sc) // 5)]
    gross = run["gross_target"] if construction == "ew_quintile_overlay" else 1.0
    return {t: gross / len(top) for t in top}


def simulate(runs: Dict[pd.Timestamp, dict], px: pd.DataFrame, spy: pd.Series, offset: int,
             construction: str = "production") -> pd.DataFrame:
    """Weekly book with run_production's execution rules, refreshing every 4th week from `offset`."""
    from risk.pre_trade import PreTradeLimits, drawdown_gross_multiplier, limit_turnover
    from scripts.run_production import _should_trade
    limit = PreTradeLimits().max_daily_turnover
    dates = sorted(runs)
    hold: Dict[str, float] = {}
    standing, complete = None, False
    equity, peak = 1.0, 1.0
    rows = []
    for k, (a, b) in enumerate(zip(dates[:-1], dates[1:])):
        run = runs[a]
        adopted = False
        if (k - offset) % REFRESH_WEEKS == 0 and run["weights"] is not None:
            standing, complete, adopted = target_weights(run, construction), False, True
        traded = 0.0
        if standing is not None and not run["halt"]:
            mult, _ = drawdown_gross_multiplier(equity, peak)
            target = {} if mult <= 0 else {t: w * mult for t, w in standing.items()}
            go, why = _should_trade(adopted, complete, mult, hold, target)
            if go:
                new, frac = limit_turnover(target, hold, limit)
                traded = sum(abs(new.get(t, 0) - hold.get(t, 0)) for t in set(new) | set(hold))
                hold = new
                complete = frac >= 1.0
        ia, ib = px.index.get_indexer([a, b])
        names = [t for t in hold if t in px.columns]
        r = (px.iloc[ib][names] / px.iloc[ia][names] - 1).fillna(0.0)
        gross = sum(hold.values())
        book = float(sum(hold[t] * r[t] for t in names)) - COST * traded
        spy_r = float(spy.iloc[ib] / spy.iloc[ia] - 1)
        equity *= 1 + book
        peak = max(peak, equity)
        hold = {t: hold[t] * (1 + r.get(t, 0.0)) / (1 + book + COST * traded) for t in names}
        rows.append({"start": a, "offset": offset, "construction": construction, "book": book, "spy": spy_r, "gross": gross,
                     "traded": traded, "halt": run["halt"], "n": len(names), "equity": equity})
    return pd.DataFrame(rows)


def summarize(weekly: pd.DataFrame) -> dict:
    """4-week periods per offset (refresh cycle), averaged over offsets."""
    stats = []
    for off, g in weekly.groupby("offset"):
        g = g.reset_index(drop=True)
        cyc = (np.arange(len(g)) - off) // REFRESH_WEEKS
        per = g.groupby(cyc).apply(lambda x: pd.Series({
            "book": np.prod(1 + x["book"]) - 1, "spy": np.prod(1 + x["spy"]) - 1, "weeks": len(x)}))
        per = per[per["weeks"] == REFRESH_WEEKS]
        ex = per["book"] - per["spy"]
        eq = g["equity"]
        stats.append({
            "win_vs_spy": float((ex > 0).mean()), "ann_excess": float(ex.mean() * 13),
            "ir": float(ex.mean() / ex.std() * math.sqrt(13)) if ex.std() > 0 else 0.0,
            "ann_return": float(eq.iloc[-1] ** (52 / len(g)) - 1),
            "spy_ann_return": float(np.prod(1 + g["spy"]) ** (52 / len(g)) - 1),
            "max_drawdown": float((eq / eq.cummax() - 1).min()),
            "avg_gross": float(g["gross"].mean()), "weeks_halted": int(g["halt"].sum()),
            "turnover_per_year": float(g["traded"].sum() * 52 / len(g)), "avg_names": float(g["n"].mean()),
            "periods": int(len(per)),
        })
    return pd.DataFrame(stats).mean().to_dict()


def main():
    dates = list(pd.date_range(START, END, freq="W-MON"))
    runs = weekly_pipeline(dates)
    p = pd.read_parquet(OOS_DIR / "prices.parquet")
    p["timestamps"] = pd.to_datetime(p["timestamps"]).dt.tz_localize(None)
    px = p.pivot_table(index="timestamps", columns="ticker", values="close").sort_index()
    spy = pd.read_parquet(EXPERIMENTS_DIR / "spy_cap_eval" / "spy_close.parquet").squeeze()
    spy.index = pd.to_datetime(spy.index).tz_localize(None)
    spy = spy.reindex(px.index).ffill()
    # Mondays that were holidays map to the next session's close
    sess = {d: px.index[px.index.searchsorted(d)] for d in dates}
    runs = {sess[d]: v for d, v in runs.items()}
    weekly = pd.concat([simulate(runs, px, spy, off, c) for c in CONSTRUCTIONS for off in range(REFRESH_WEEKS)],
                       ignore_index=True)
    OUT.mkdir(parents=True, exist_ok=True)
    weekly.to_parquet(OUT / "weekly.parquet")
    stats = {c: summarize(weekly[weekly["construction"] == c]) for c in CONSTRUCTIONS}
    errors = {str(d.date()): v["error"] for d, v in runs.items() if "error" in v}
    regimes = pd.Series([v["regime"] for v in runs.values()]).value_counts().to_dict()
    halts = int(sum(v["halt"] for v in runs.values()))
    res = {"stats": stats, "errors": errors, "regimes": regimes, "weeks_halted": halts}
    (OUT / "report.json").write_text(json.dumps(res, indent=2, default=str))
    md = ["# Stage 12 — production construction backtest (descriptive)", "",
          f"{START}..{END}, S&P 500, saved weekly Kronos signals; production pipeline (frozen blend, macro overlay, "
          "regime halt) and execution rules (4-week refresh, drawdown ladder, turnover limiter); 5 bps per side; "
          "averaged over 4 refresh offsets.", "",
          "| Metric | " + " | ".join(CONSTRUCTIONS) + " |", "|---|" + "---|" * len(CONSTRUCTIONS)]
    rows = [("4-week win rate vs SPY", "win_vs_spy", "{:.1%}"), ("Net excess vs SPY p.a.", "ann_excess", "{:+.2%}"),
            ("IR vs SPY", "ir", "{:+.2f}"), ("Book return p.a.", "ann_return", "{:+.2%}"),
            ("SPY return p.a.", "spy_ann_return", "{:+.2%}"), ("Max drawdown", "max_drawdown", "{:.1%}"),
            ("Average gross exposure", "avg_gross", "{:.0%}"), ("Turnover p.a.", "turnover_per_year", "{:.2f}"),
            ("Average names held", "avg_names", "{:.0f}")]
    for label, key, fmt in rows:
        md.append(f"| {label} | " + " | ".join(fmt.format(stats[c][key]) for c in CONSTRUCTIONS) + " |")
    md += ["", f"Weeks with a regime halt: {halts} of {len(runs)}. Pipeline errors: {len(errors)}. Regimes: {regimes}.",
           "production = the pipeline's book as configured; ew_quintile_overlay = tested research book scaled by the overlay's "
           "gross target; ew_quintile_full = tested research book fully invested."]
    (OUT / "report.md").write_text("\n".join(md) + "\n")
    print("\n".join(md))


if __name__ == "__main__":
    main()
