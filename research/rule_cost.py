"""
Exploratory (not pre-registered): where the frozen book loses edge between the
research backtest (+3.68% p.a. vs SPY) and the production rules (+1.31%, stage 12).

Replays the stage-12 weekly pipeline once (saved Kronos signals, cached macro data),
then simulates the tested EW top-quintile book with each execution rule on or off:
regime halts, drawdown ladder, turnover limiter (weekly, as stage 12 modelled it, and
with the limiter's carry-over finished one session later, as the daily production
timer does). Descriptive only: nothing here changes FROZEN_SPEC or the paper run.

  python -m research.rule_cost          # -> $KRONOS_STATE_DIR/experiments/rule_cost/
"""

from __future__ import annotations

import json
import pickle
import sys
from pathlib import Path
from typing import Dict

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))

from config.paths import EXPERIMENTS_DIR  # noqa: E402
from research import production_backtest as pb  # noqa: E402

OUT = EXPERIMENTS_DIR / "rule_cost"
COST = pb.COST
REFRESH = pb.REFRESH_WEEKS


def load_runs():
    cache = OUT / "runs.pkl"
    if cache.exists():
        return pickle.loads(cache.read_bytes())
    dates = list(pd.date_range(pb.START, pb.END, freq="W-MON"))
    runs = pb.weekly_pipeline(dates)
    OUT.mkdir(parents=True, exist_ok=True)
    cache.write_bytes(pickle.dumps(runs))
    return runs


def market():
    p = pd.read_parquet(pb.OOS_DIR / "prices.parquet")
    p["timestamps"] = pd.to_datetime(p["timestamps"]).dt.tz_localize(None)
    px = p.pivot_table(index="timestamps", columns="ticker", values="close").sort_index()
    spy = pd.read_parquet(EXPERIMENTS_DIR / "spy_cap_eval" / "spy_close.parquet").squeeze()
    spy.index = pd.to_datetime(spy.index).tz_localize(None)
    return px, spy.reindex(px.index).ffill()


def ew_target(run: dict) -> Dict[str, float]:
    sc = pd.Series(run["scores"]).sort_values(ascending=False)
    top = sc.index[: max(1, len(sc) // 5)]
    return {t: 1.0 / len(top) for t in top}


def simulate(runs, px, spy, offset, halts=True, ladder=True, limiter="weekly"):
    """
    limiter: "off" | "weekly" (stage 12: unfinished adds wait a week) |
             "daily" (production: the rest of the move is traded the next session).
    """
    from risk.pre_trade import PreTradeLimits, drawdown_gross_multiplier, limit_turnover
    limit = PreTradeLimits().max_daily_turnover
    idx = px.index
    dates = sorted(runs)
    hold: Dict[str, float] = {}
    standing = None
    equity = peak = 1.0
    spy_lvl = 1.0
    rel_peak = 1.0
    rows = []

    def step(hold, d0, d1):
        names = [t for t in hold if t in px.columns]
        i0, i1 = idx.get_indexer([d0, d1])
        r = (px.iloc[i1][names] / px.iloc[i0][names] - 1).fillna(0.0)
        ret = float(sum(hold[t] * r[t] for t in names))
        new = {t: hold[t] * (1 + r[t]) / (1 + ret) for t in names}
        return ret, new

    for k, (a, b) in enumerate(zip(dates[:-1], dates[1:])):
        run = runs[a]
        adopted = (k - offset) % REFRESH == 0 and run["weights"] is not None
        if adopted:
            standing = ew_target(run)
        traded, book = 0.0, 0.0
        halted = halts and run["halt"]
        target = None
        if standing is not None and not halted:
            if ladder == "relative":
                mult = drawdown_gross_multiplier(equity / spy_lvl, rel_peak)[0]
            else:
                mult = drawdown_gross_multiplier(equity, peak)[0] if ladder else 1.0
            target = {} if mult <= 0 else {t: w * mult for t, w in standing.items()}
            off_target = sum(abs(target.get(t, 0) - hold.get(t, 0)) for t in set(target) | set(hold)) > 1e-9
            if adopted or (mult < 1.0 and off_target) or (not adopted and getattr(simulate, "_pending", False)):
                if limiter == "off":
                    new, frac = target, 1.0
                else:
                    new, frac = limit_turnover(target, hold, limit)
                traded += sum(abs(new.get(t, 0) - hold.get(t, 0)) for t in set(new) | set(hold))
                hold = new
                simulate._pending = frac < 1.0
        if limiter == "daily" and getattr(simulate, "_pending", False) and target is not None:
            # Day 1 at the weekly-run close, the rest at the next session's close.
            i = idx.get_loc(a)
            d1 = idx[min(i + 1, idx.get_loc(b))]
            r1, hold = step(hold, a, d1)
            new, frac = limit_turnover(target, hold, limit)
            t2 = sum(abs(new.get(t, 0) - hold.get(t, 0)) for t in set(new) | set(hold))
            traded += t2
            hold = new
            simulate._pending = frac < 1.0
            r2, hold = step(hold, d1, b)
            book = (1 + r1) * (1 + r2) - 1 - COST * traded
        else:
            r, hold = step(hold, a, b)
            book = r - COST * traded
        spy_r = float(spy.loc[b] / spy.loc[a] - 1)
        equity *= 1 + book
        peak = max(peak, equity)
        spy_lvl *= 1 + spy_r
        rel_peak = max(rel_peak, equity / spy_lvl)
        rows.append({"start": a, "offset": offset, "book": book, "spy": spy_r,
                     "gross": sum(hold.values()), "traded": traded})
    simulate._pending = False
    return pd.DataFrame(rows)


VARIANTS = {
    "research (no rules)": dict(halts=False, ladder=False, limiter="off"),
    "+ regime halts only": dict(halts=True, ladder=False, limiter="off"),
    "+ drawdown ladder only": dict(halts=False, ladder=True, limiter="off"),
    "+ weekly turnover limiter only": dict(halts=False, ladder=False, limiter="weekly"),
    "+ daily turnover limiter only": dict(halts=False, ladder=False, limiter="daily"),
    "all rules, weekly limiter (stage 12)": dict(halts=True, ladder=True, limiter="weekly"),
    "all rules, daily limiter (production)": dict(halts=True, ladder=True, limiter="daily"),
    "+ relative ladder only": dict(halts=False, ladder="relative", limiter="off"),
    "all rules, relative ladder, daily limiter": dict(halts=True, ladder="relative", limiter="daily"),
}


def summarize(w: pd.DataFrame) -> dict:
    out = []
    for off, g in w.groupby("offset"):
        g = g.reset_index(drop=True)
        cyc = (np.arange(len(g)) - off) // REFRESH
        per = g.groupby(cyc).agg(book=("book", lambda x: np.prod(1 + x) - 1),
                                 spy=("spy", lambda x: np.prod(1 + x) - 1), n=("book", "size"))
        per = per[per["n"] == REFRESH]
        ex = per["book"] - per["spy"]
        eq = np.cumprod(1 + g["book"])
        out.append({"win": (ex > 0).mean(), "excess_pa": ex.mean() * 13,
                    "ir": ex.mean() / ex.std() * np.sqrt(13), "max_dd": (eq / eq.cummax() - 1).min(),
                    "gross": g["gross"].mean(), "turnover_pa": g["traded"].sum() * 52 / len(g)})
    return pd.DataFrame(out).mean().to_dict()


def main():
    runs = load_runs()
    px, spy = market()
    sess = {d: px.index[px.index.searchsorted(d)] for d in runs}
    runs = {sess[d]: v for d, v in runs.items()}
    stats = {}
    for name, kw in VARIANTS.items():
        simulate._pending = False
        w = pd.concat([simulate(runs, px, spy, off, **kw) for off in range(REFRESH)], ignore_index=True)
        stats[name] = summarize(w)
    df = pd.DataFrame(stats).T
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "report.json").write_text(json.dumps(stats, indent=2))
    fmt = df.copy()
    for c in ("win", "excess_pa", "max_dd", "gross"):
        fmt[c] = df[c].map("{:+.2%}".format if c == "excess_pa" else "{:.1%}".format)
    fmt["ir"] = df["ir"].map("{:+.2f}".format)
    fmt["turnover_pa"] = df["turnover_pa"].map("{:.1f}".format)
    md = ["# Rule cost decomposition (exploratory)", "",
          f"{pb.START}..{pb.END}, EW top quintile, 4-week refresh, {COST*1e4:.0f} bps/side, 4 offsets.", "",
          fmt.to_string()]
    (OUT / "report.md").write_text("\n".join(md) + "\n")
    print("\n".join(md))


if __name__ == "__main__":
    main()
