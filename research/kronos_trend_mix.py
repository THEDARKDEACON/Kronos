"""
Exploratory (not pre-registered; follows the stage-16 rejection): the stage-16 comparison on the
window where Kronos is out of sample, with the real Kronos + momentum book in place of SPY.

The book is the frozen EW top quintile (4-week refresh, 5 bps per side), built daily for each of the
4 staggered starts, with and without the live safety rules (regime halts, daily drawdown ladder on
equity / SPY, daily turnover limiter). Halts are known weekly only, so a halt lasts until the next
weekly run. The ETF rule, costs and monthly rebalance are stage 16's.

  python -m research.kronos_trend_mix     # -> $KRONOS_STATE_DIR/experiments/stage16/kronos_window.json
"""

from __future__ import annotations

import json

import numpy as np
import pandas as pd

from research import rule_cost as rc
from research import stage16 as s


def book_nav(runs: dict, px: pd.DataFrame, offset: int) -> pd.Series:
    """Daily NAV of the frozen book, trading at the signal session's close as the research backtest does."""
    ret = px.pct_change(fill_method=None).fillna(0.0)
    dates = sorted(runs)
    trades = {d: pd.Series(rc.ew_target(runs[d])) for d in dates[offset::rc.REFRESH] if runs[d]["weights"] is not None}
    hold, cash, nav = pd.Series(0.0, index=px.columns), 1.0, {}
    first = min(trades)
    for d in px.index[(px.index >= first) & (px.index <= dates[-1])]:
        if d > first:
            hold = hold * (1 + ret.loc[d])
        if d in trades:
            total = hold.sum() + cash
            want = trades[d].reindex(px.columns).fillna(0.0) * total
            fee = rc.COST * (want - hold).abs().sum()
            hold, cash = want, total - want.sum() - fee
        nav[d] = hold.sum() + cash
    return pd.Series(nav)


def book_nav_live(runs: dict, px: pd.DataFrame, spy: pd.Series, offset: int) -> tuple[pd.Series, dict]:
    """Daily NAV under scripts/run_production.py's rules, using production's own decision functions."""
    from risk.pre_trade import PreTradeLimits, drawdown_gross_multiplier, limit_turnover
    from scripts.run_production import _should_trade
    limit, ret = PreTradeLimits().max_daily_turnover, px.pct_change(fill_method=None).fillna(0.0)
    dates = sorted(runs)
    refresh = set(dates[offset::rc.REFRESH])
    hold, equity, standing, complete, halted, rel_peak, nav = {}, 1.0, {}, True, False, 0.0, {}
    log = {"ladder_days": [], "halted_days": 0, "min_gross": 1.0, "worst_rel_dd": 0.0}
    for d in px.index[(px.index >= dates[offset]) & (px.index <= dates[-1])]:
        if nav:
            r = ret.loc[d]
            growth = sum(w * r[t] for t, w in hold.items())
            hold = {t: w * (1 + r[t]) / (1 + growth) for t, w in hold.items()}
            equity *= 1 + growth
        adopted = False
        if d in runs:
            halted = runs[d]["halt"]
            if d in refresh and runs[d]["weights"] is not None:
                standing, adopted, complete = rc.ew_target(runs[d]), True, False
        if halted:
            log["halted_days"] += 1
        else:
            rel = equity / spy.loc[d]
            rel_peak = max(rel_peak, rel)
            log["worst_rel_dd"] = min(log["worst_rel_dd"], rel / rel_peak - 1)
            mult = drawdown_gross_multiplier(rel, rel_peak)[0]
            if mult < 1:
                log["ladder_days"].append(str(d.date()))
            target = {t: w * mult for t, w in standing.items()} if mult > 0 else {}
            if _should_trade(adopted, complete, mult, hold, target)[0]:
                new, frac = limit_turnover(target, hold, limit)
                fee = rc.COST * sum(abs(new.get(t, 0) - hold.get(t, 0)) for t in set(new) | set(hold))
                equity, hold, complete = equity * (1 - fee), new, frac >= 1.0
        if len(nav) > 5:
            log["min_gross"] = min(log["min_gross"], sum(hold.values()))
        nav[d] = equity
    return pd.Series(nav), log


def mixes(core: pd.Series, etf: pd.DataFrame, bills: pd.Series) -> dict:
    """Core alone and 80/20 mixes, all starting on the same session."""
    start, end = core.index[0], core.index[-1]
    px = etf.loc[:end].copy()
    sig = pd.DatetimeIndex([d for d in s.month_ends(px) if start <= d < end])
    on = s.trend_on(px).loc[sig].astype(float) * s.SLEEVE / len(s.ETFS)
    px["CORE"] = core.reindex(px.index).ffill()
    out = {}
    for name, w in (("100% core", on * 0.0), ("80% core + 20% trend", on), ("80% core + 20% T-bills", on * 0.0)):
        w = w.assign(CORE=1.0 if name.startswith("100") else s.CORE)
        out[name] = s.simulate(px, bills.reindex(px.index), w)
    return out


def main():
    runs = rc.load_runs()
    px, spy = rc.market()
    runs = {px.index[px.index.searchsorted(d)]: v for d, v in runs.items()}
    etf, bills = s.load()
    begin = sorted(runs)[rc.REFRESH - 1]
    books = [book_nav(runs, px, o).loc[begin:] for o in range(rc.REFRESH)]
    live = [book_nav_live(runs, px, spy, o) for o in range(rc.REFRESH)]
    cores = {"Kronos book": books, "Kronos book, live rules": [n.loc[begin:] for n, _ in live], "SPY": [etf["SPY"].loc[begin:books[0].index[-1]]]}
    res = {f"live rules, start {o}": log | {"ladder_days": len(log["ladder_days"]), "ladder_first_last": log["ladder_days"][:1] + log["ladder_days"][-1:]}
           for o, (_, log) in enumerate(live)}
    for cname, navs in cores.items():
        runs_ = [mixes(n, etf, bills) for n in navs]
        for mix in runs_[0]:
            st = pd.DataFrame([s.stats(r[mix], bills) | {
                "apr2025": float(r[mix].loc["2025-02-19":"2025-04-08"].iloc[-1] / r[mix].loc[:"2025-02-19"].iloc[-1] - 1)}
                for r in runs_])
            res[f"{cname}: {mix}"] = st.mean().to_dict() | {"max_dd_range": [st["max_dd"].min(), st["max_dd"].max()]}
        for mix in runs_[0]:    # would a ladder on the whole account (equity / SPY) have fired?
            rel = [r[mix] / spy.reindex(r[mix].index) for r in runs_]
            res[f"{cname}: {mix}"]["worst_vs_spy_dd"] = [float((x / x.cummax() - 1).min()) for x in rel]
        a, b = "80% core + 20% trend", "80% core + 20% T-bills"
        ex = [(s.monthly_excess(r[a], bills), s.monthly_excess(r[b], bills)) for r in runs_]
        s.BLOCK = 3   # 29 months are too few for 12-month blocks
        boots = [s.bootstrap_p(x, y) for x, y in ex]
        res[f"{cname}: trend − T-bills"] = {
            "sharpe_diff": float(np.mean([s.sharpe(x) - s.sharpe(y) for x, y in ex])),
            "smaller_dd_starts": int(sum(s.max_drawdown(r[a]) > s.max_drawdown(r[b]) for r in runs_)),
            "starts": len(runs_), "p_range": [min(x["p"] for x in boots), max(x["p"] for x in boots)]}
    nav = runs_[0]["100% core"]
    res["window"] = {"start": str(nav.index[0].date()), "end": str(nav.index[-1].date())}
    (s.OUT / "kronos_window.json").write_text(json.dumps(res, indent=2))
    for k, v in res.items():
        print(k, {x: (round(y, 4) if isinstance(y, float) else y) for x, y in v.items()})


if __name__ == "__main__":
    main()
