"""
Stage 16 of research/PREREGISTRATION.md: 80% SPY + 20% ETF trend sleeve vs 80% SPY + 20% T-bills.

Usage (outputs under $KRONOS_STATE_DIR/experiments/stage16/):
  python -m research.stage16 data   # adjusted closes and ^IRX from yfinance (prints coverage only)
  python -m research.stage16 test   # H26 and the secondary family -> report.md
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Dict, Optional

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))

from config.paths import EXPERIMENTS_DIR  # noqa: E402

OUT = EXPERIMENTS_DIR / "stage16"
ETFS = ["SPY", "EFA", "EEM", "VNQ", "IEF", "TLT", "GLD", "DBC"]
CORE, SLEEVE = 0.80, 0.20
LOOKBACK = 10
COST = 0.0005
FIRST_SIGNAL, END = "2006-12-29", "2026-11-30"
BOOT, BLOCK, SEED = 10_000, 12, 16
FALLS = {"2008 (2007-10-09..2009-03-09)": ("2007-10-09", "2009-03-09"),
         "2020 (2020-02-19..2020-03-23)": ("2020-02-19", "2020-03-23"),
         "2022 (2022-01-03..2022-10-12)": ("2022-01-03", "2022-10-12")}


def stage_data():
    import yfinance as yf
    OUT.mkdir(parents=True, exist_ok=True)
    raw = yf.download(ETFS + ["^IRX"], start="2005-12-01", end="2026-12-01", auto_adjust=True, progress=False)["Close"]
    raw.index = pd.to_datetime(raw.index).tz_localize(None)
    raw = raw[raw["SPY"].notna()]
    raw.to_parquet(OUT / "closes.parquet")
    for c in raw:
        s = raw[c].dropna()
        inner = raw[c].loc[s.index[0]:s.index[-1]] if len(s) else s
        print(f"{c}: {len(s)} rows, {s.index[0].date() if len(s) else None}..{s.index[-1].date() if len(s) else None}, "
              f"{int(inner.isna().sum())} gaps")


def load() -> tuple[pd.DataFrame, pd.Series]:
    raw = pd.read_parquet(OUT / "closes.parquet").loc[:END]
    px = raw[ETFS].ffill()
    cash = (raw["^IRX"].ffill().shift(1) / 100 / 252).fillna(0.0)
    return px, cash


def month_ends(px: pd.DataFrame) -> pd.DatetimeIndex:
    """Last session of each calendar month."""
    return pd.DatetimeIndex(px.index.to_series().groupby(px.index.to_period("M")).max())


def trend_on(px: pd.DataFrame, lookback: int = LOOKBACK) -> pd.DataFrame:
    """Month-end flags: close above the mean of the last `lookback` month-end closes (False if history is short)."""
    m = px.loc[month_ends(px)]
    return m > m.rolling(lookback, min_periods=lookback).mean()


def sleeve_weights(px: pd.DataFrame, kind: str, core: float, sleeve: float, lookback: int = LOOKBACK) -> pd.DataFrame:
    """Target ETF weights at each month-end signal date; the rest is T-bills."""
    on = trend_on(px, lookback)
    if kind == "trend":
        w = on.astype(float) * sleeve / len(ETFS)
    elif kind == "static":
        w = pd.DataFrame(sleeve / len(ETFS), index=on.index, columns=on.columns)
    else:
        w = pd.DataFrame(0.0, index=on.index, columns=on.columns)
    w["SPY"] += core
    return w.loc[FIRST_SIGNAL:]


def simulate(px: pd.DataFrame, cash: pd.Series, target: pd.DataFrame, cost: float = COST) -> pd.Series:
    """Daily NAV. Targets trade at the close of the session after their signal date; weights drift in between."""
    r = px.pct_change(fill_method=None).fillna(0.0).to_numpy()
    c = cash.to_numpy()
    idx = px.index
    trades = {idx.get_loc(d) + 1: target.loc[d].to_numpy() for d in target.index if idx.get_loc(d) + 1 < len(idx)}
    first = min(trades)
    hold, bills, nav = np.zeros(px.shape[1]), 1.0, []
    for i in range(first, len(idx)):
        if i > first:
            hold, bills = hold * (1 + r[i]), bills * (1 + c[i])
        if i in trades:
            total = hold.sum() + bills
            want = trades[i] * total
            fee = cost * np.abs(want - hold).sum()
            hold, bills = want, total - want.sum() - fee
        nav.append(hold.sum() + bills)
    return pd.Series(nav, index=idx[first:])


def max_drawdown(nav: pd.Series) -> float:
    return float((nav / nav.cummax() - 1).min())


def monthly_excess(nav: pd.Series, cash: pd.Series) -> pd.Series:
    def monthly(s):
        e = s.groupby(s.index.to_period("M")).last()
        return e / e.shift(1).fillna(s.iloc[0]) - 1
    c = cash.reindex(nav.index).copy()
    c.iloc[0] = 0.0
    return monthly(nav) - monthly((1 + c).cumprod())


def sharpe(x) -> float:
    x = np.asarray(x)
    return float(x.mean() / x.std(ddof=1) * np.sqrt(12))


def stats(nav: pd.Series, cash: pd.Series) -> Dict:
    x = monthly_excess(nav, cash)
    d = nav.pct_change().dropna()
    return {"cagr": float((nav.iloc[-1] / nav.iloc[0]) ** (252 / len(d)) - 1), "vol": float(d.std() * np.sqrt(252)),
            "sharpe": sharpe(x), "max_dd": max_drawdown(nav)}


def bootstrap_p(a: pd.Series, b: pd.Series) -> Dict:
    """Paired stationary bootstrap of the monthly Sharpe difference a − b."""
    x = np.column_stack([a.to_numpy(), b.reindex(a.index).to_numpy()])
    n, rng = len(x), np.random.default_rng(SEED)
    i = np.empty((BOOT, n), dtype=int)
    i[:, 0] = rng.integers(n, size=BOOT)
    new, jump = rng.random((BOOT, n)) < 1 / BLOCK, rng.integers(n, size=(BOOT, n))
    for t in range(1, n):
        i[:, t] = np.where(new[:, t], jump[:, t], (i[:, t - 1] + 1) % n)
    s = x[i]
    sr = s.mean(axis=1) / s.std(axis=1, ddof=1) * np.sqrt(12)
    d = sr[:, 0] - sr[:, 1]
    return {"p": float((d <= 0).mean()), "ci90": [float(v) for v in np.quantile(d, [0.05, 0.95])]}


def stage_test():
    px, cash = load()

    def run(kind: str, core: float = CORE, sleeve: float = SLEEVE, lookback: int = LOOKBACK,
            cost: float = COST) -> pd.Series:
        return simulate(px, cash, sleeve_weights(px, kind, core, sleeve, lookback), cost)

    navs = {"TREND": run("trend"), "BILLS": run("bills"), "STATIC": run("static"),
            "SPY alone": run("bills", 1.0, 0.0), "Sleeve alone": run("trend", 0.0, 1.0)}
    full = {k: stats(v, cash) for k, v in navs.items()}
    ex = {k: monthly_excess(v, cash) for k, v in navs.items()}
    t, b = full["TREND"], full["BILLS"]
    boot = bootstrap_p(ex["TREND"], ex["BILLS"])
    a_ok, b_ok = t["max_dd"] > b["max_dd"], t["sharpe"] > b["sharpe"]
    verdict = ("rejected" if not (a_ok and b_ok) else
               "pass, statistically supported" if boot["p"] < 0.05 else "pass, not statistically significant")
    res = {"months": len(ex["TREND"]), "start": str(navs["TREND"].index[0].date()), "end": str(navs["TREND"].index[-1].date()),
           "full": full, "H26": {"smaller_drawdown": bool(a_ok), "higher_sharpe": bool(b_ok),
                                 "sharpe_diff": t["sharpe"] - b["sharpe"], **boot, "verdict": verdict},
           "trend_vs_static": {"sharpe_diff": t["sharpe"] - full["STATIC"]["sharpe"],
                               **bootstrap_p(ex["TREND"], ex["STATIC"])},
           "sleeve_corr_spy": float(ex["Sleeve alone"].corr(ex["SPY alone"]))}
    res["halves"] = {h: {k: stats(v.loc[s:e], cash) for k, v in navs.items()}
                     for h, (s, e) in {"2007–2016": ("2007", "2016"), "2017–2026": ("2017", "2026")}.items()}
    res["falls"] = {f: {k: float(v.loc[:e].iloc[-1] / v.loc[:s].iloc[-1] - 1) for k, v in navs.items()}
                    for f, (s, e) in FALLS.items()}
    res["years"] = {str(y): {k: float(v[v.index.year == y].iloc[-1] / (v[v.index.year < y].iloc[-1] if (v.index.year < y).any()
                                      else v.iloc[0]) - 1) for k, v in navs.items()}
                    for y in sorted(set(navs["TREND"].index.year))}
    res["robust"] = {f"{n}-month lookback": {"TREND": stats(run("trend", lookback=n), cash), "BILLS": b} for n in (6, 8, 12)}
    res["robust"]["10 bps per side"] = {"TREND": stats(run("trend", cost=0.0010), cash),
                                        "BILLS": stats(run("bills", cost=0.0010), cash)}
    (OUT / "report.json").write_text(json.dumps(res, indent=2))
    write_report(res)


def _row(name: str, s: Dict, extra: Optional[str] = None) -> str:
    return (f"| {name} | " + (f"{extra} | " if extra else "") +
            f"{s['cagr']:+.2%} | {s['vol']:.1%} | {s['sharpe']:.3f} | {s['max_dd']:.1%} |")


def write_report(res: Dict):
    h, names = res["H26"], list(res["full"])
    md = ["# Stage 16: ETF trend sleeve vs T-bills", "",
          f"{res['start']}..{res['end']}, {res['months']} months, net of 5 bps per side.", "",
          f"**H26: {h['verdict']}.** Smaller max drawdown: {h['smaller_drawdown']}; higher Sharpe: {h['higher_sharpe']} "
          f"(difference {h['sharpe_diff']:+.3f}, 90% CI {h['ci90'][0]:+.3f}..{h['ci90'][1]:+.3f}, p {h['p']:.3f}).", "",
          "| Portfolio | CAGR | Vol | Sharpe | Max drawdown |", "|---|---|---|---|---|"]
    md += [_row(k, s) for k, s in res["full"].items()]
    v = res["trend_vs_static"]
    md += ["", f"TREND − STATIC Sharpe {v['sharpe_diff']:+.3f} (p {v['p']:.3f}). Sleeve correlation with SPY "
           f"{res['sleeve_corr_spy']:.2f}.", "", "## Halves", "",
           "| Portfolio | Period | CAGR | Vol | Sharpe | Max drawdown |", "|---|---|---|---|---|---|"]
    md += [_row(k, s, p) for p, d in res["halves"].items() for k, s in d.items()]
    md += ["", "## Robustness", "", "| Portfolio | Setting | CAGR | Vol | Sharpe | Max drawdown |", "|---|---|---|---|---|---|"]
    md += [_row(k, s, p) for p, d in res["robust"].items() for k, s in d.items()]
    for title, key in (("Market falls", "falls"), ("Calendar years", "years")):
        md += ["", f"## {title}", "", "| Period | " + " | ".join(names) + " |", "|---" * (len(names) + 1) + "|"]
        md += [f"| {p} | " + " | ".join(f"{d[k]:+.1%}" for k in names) + " |" for p, d in res[key].items()]
    (OUT / "report.md").write_text("\n".join(md) + "\n")
    print("\n".join(md))


if __name__ == "__main__":
    {"data": stage_data, "test": stage_test}[sys.argv[1]]()
