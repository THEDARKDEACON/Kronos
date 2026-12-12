"""
Stage 17 of research/PREREGISTRATION.md: weekly exit to T-bills and buy-back on the S&P 500's 200-day average.

Usage (outputs under $KRONOS_STATE_DIR/experiments/stage17/):
  python -m research.stage17 data   # Ken French daily market and T-bill returns, ^GSPC closes (prints coverage only)
  python -m research.stage17 test   # H27 and the secondary family -> report.md
"""

from __future__ import annotations

import io
import json
import sys
import urllib.request
import zipfile
from typing import Dict

import numpy as np
import pandas as pd

from config.paths import EXPERIMENTS_DIR
from research import stage16 as s16

OUT = EXPERIMENTS_DIR / "stage17"
FRENCH = "https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/ftp/F-F_Research_Data_Factors_daily_CSV.zip"
PRIMARY = ("1960-01-01", "2006-12-31")
OTHER = {"1929–1959": ("1929-01-01", "1959-12-31"), "2007–2026": ("2007-01-01", "2026-12-31")}
RULE = dict(check="W", window=200, sell=0.02, buy=0.02)
VARIANTS = {"buy back at the average": RULE | {"buy": 0.0}, "no buffer": RULE | {"sell": 0.0, "buy": 0.0},
            "1% buffer": RULE | {"sell": 0.01, "buy": 0.01}, "3% buffer": RULE | {"sell": 0.03, "buy": 0.03},
            "150-day average": RULE | {"window": 150}, "250-day average": RULE | {"window": 250},
            "daily check": RULE | {"check": "D"}, "monthly, 10-month average": dict(check="M", window=10, sell=0.0, buy=0.0)}
FALLS = {"1929–32": ("1929-09-16", "1932-06-01"), "1937–38": ("1937-03-10", "1938-03-31"),
         "1962": ("1961-12-12", "1962-06-26"), "1968–70": ("1968-11-29", "1970-05-26"),
         "1973–74": ("1973-01-11", "1974-10-03"), "1980–82": ("1980-11-28", "1982-08-12"),
         "1987": ("1987-08-25", "1987-12-04"), "1998": ("1998-07-17", "1998-08-31"),
         "2000–02": ("2000-03-24", "2002-10-09"), "2007–09": ("2007-10-09", "2009-03-09"),
         "2020": ("2020-02-19", "2020-03-23"), "2022": ("2022-01-03", "2022-10-12"),
         "2025": ("2025-02-19", "2025-04-08")}


def stage_data():
    import yfinance as yf
    OUT.mkdir(parents=True, exist_ok=True)
    blob = urllib.request.urlopen(FRENCH, timeout=60).read()
    z = zipfile.ZipFile(io.BytesIO(blob))
    rows = [ln.split(",") for ln in z.read(z.namelist()[0]).decode("latin-1").splitlines()]
    rows = [r for r in rows if len(r) == 5 and r[0].strip().isdigit() and len(r[0].strip()) == 8]
    f = pd.DataFrame({"mkt": [(float(r[1]) + float(r[4])) / 100 for r in rows], "rf": [float(r[4]) / 100 for r in rows]},
                     index=pd.to_datetime([r[0].strip() for r in rows]))
    g = yf.download("^GSPC", start="1927-01-01", end="2026-12-12", auto_adjust=False, progress=False)["Close"].squeeze()
    g.index = pd.to_datetime(g.index).tz_localize(None)
    f = f.loc[g.index[0]:g.index[-1]]
    print(f"French {f.index[0].date()}..{f.index[-1].date()}, {len(f)} rows, missing codes {int((f <= -0.99).any(axis=1).sum())}; "
          f"^GSPC {g.index[0].date()}..{g.index[-1].date()}, {len(g)} rows; French sessions without ^GSPC {int((~f.index.isin(g.index)).sum())}, "
          f"^GSPC sessions without French {int((~g.loc[:f.index[-1]].index.isin(f.index)).sum())}")
    f["spx"] = g.reindex(f.index).ffill()
    f.to_parquet(OUT / "data.parquet")


def period_ends(idx: pd.DatetimeIndex, check: str) -> pd.DatetimeIndex:
    return idx if check == "D" else pd.DatetimeIndex(idx.to_series().groupby(idx.to_period(check)).max())


def signal(spx: pd.Series, check: str, window: int, sell: float, buy: float) -> pd.Series:
    """True = invested, decided at each check's close. Monthly checks average month-end closes, others daily closes."""
    ends = period_ends(spx.index, check)
    at = spx.loc[ends]
    avg = at.rolling(window).mean() if check == "M" else spx.rolling(window).mean().loc[ends]
    on, out = True, []
    for p, a in zip(at.to_numpy(), avg.to_numpy()):
        if not np.isnan(a):
            if on and p < a * (1 - sell):
                on = False
            elif not on and p > a * (1 + buy):
                on = True
        out.append(on)
    return pd.Series(out, index=ends)


def rule_targets(sig: pd.Series, idx: pd.DatetimeIndex, start: pd.Timestamp) -> pd.DataFrame:
    """Stock share to trade to on the session after each date: sales at once, purchases in two halves."""
    out = {start: float(sig.loc[:start].iloc[-1]) if len(sig.loc[:start]) else 1.0}
    prev = out[start] > 0
    for d, on in sig.loc[sig.index > start].items():
        if on == prev:
            continue
        i = idx.get_loc(d)
        nxt = idx[i + 1] if i + 1 < len(idx) else None
        out[d] = 0.5 if on else 0.0
        if nxt is not None:
            if on:
                out[nxt] = 1.0
        prev = on
    # A sale signalled the day after a purchase signal replaces its second half (daily checks only)
    return pd.DataFrame({"STOCK": out}).sort_index()


def run(level: pd.DataFrame, cash: pd.Series, spx: pd.Series, period: tuple, rule: Dict, cost: float = s16.COST) -> Dict:
    """RULE, its FIXED mix and fully invested stocks over one period. `level` is a one-column total-return index."""
    px = level.loc[:period[1]]
    c = cash.reindex(px.index)
    start = px.index[px.index < period[0]][-1] if (px.index < period[0]).any() else px.index[0]
    sig = signal(spx.loc[:px.index[-1]], **rule)
    tgt = rule_targets(sig, px.index, start)
    nav = s16.simulate(px, c, tgt, cost)
    share = tgt["STOCK"].reindex(px.index).ffill().shift(1).reindex(nav.index)    # share held after each close
    avg = float(share.iloc[:-1].mean())
    ends = s16.month_ends(px)
    ends = pd.DatetimeIndex([start]).append(ends[(ends > start) & (ends < px.index[-1])])
    fixed = s16.simulate(px, c, pd.DataFrame({"STOCK": avg}, index=ends), cost)
    full = s16.simulate(px, c, pd.DataFrame({"STOCK": [1.0]}, index=[start]), cost)
    exits, entries = trips(tgt, px)
    return {"navs": {"RULE": nav, "FIXED": fixed, "Stocks": full}, "avg_share": avg, "exits": len(exits),
            "exits_per_year": len(exits) / (len(nav) / 252), "round_trips": len(entries),
            "bought_back_higher": float(np.mean([b > a for a, b in zip(exits, entries)])) if entries else None}


def trips(tgt: pd.DataFrame, px: pd.DataFrame) -> tuple:
    """Sale and (average) buy-back levels of each round trip."""
    t, lv, idx = tgt["STOCK"], px["STOCK"], px.index
    sold, back, out = [], [], False
    for d, w in t.items():
        i = idx.get_loc(d) + 1
        if i >= len(idx) or d == t.index[0]:
            continue
        if w == 0 and not out:
            sold.append(lv.iloc[i])
            out = True
        elif w > 0 and out:
            back.append(lv.iloc[i:i + 2].mean())
            out = False
    return sold, back


def compare(r: Dict, cash: pd.Series) -> Dict:
    st = {k: s16.stats(v, cash) for k, v in r["navs"].items()}
    a, b = st["RULE"], st["FIXED"]
    boot = s16.bootstrap_p(s16.monthly_excess(r["navs"]["RULE"], cash), s16.monthly_excess(r["navs"]["FIXED"], cash))
    ok_dd, ok_sr = a["max_dd"] > b["max_dd"], a["sharpe"] > b["sharpe"]
    return {"stats": st, "smaller_drawdown": bool(ok_dd), "higher_sharpe": bool(ok_sr), "passes": bool(ok_dd and ok_sr),
            "sharpe_diff": a["sharpe"] - b["sharpe"], **boot, **{k: v for k, v in r.items() if k != "navs"}}


def kronos_window(d: pd.DataFrame) -> Dict:
    from research import kronos_trend_mix as ktm, rule_cost as rc
    runs, (px, _) = rc.load_runs(), rc.market()
    runs = {px.index[px.index.searchsorted(x)]: v for x, v in runs.items()}
    begin = sorted(runs)[rc.REFRESH - 1]
    out = []
    for o in range(rc.REFRESH):
        nav = ktm.book_nav(runs, px, o).loc[begin:]
        nav = nav[nav.index <= d.index[-1]]
        r = run(nav.to_frame("STOCK"), d["rf"], d["spx"], (str(nav.index[1].date()), str(nav.index[-1].date())), RULE)
        out.append({k: s16.stats(v, d["rf"]) for k, v in r["navs"].items()} | {"avg_share": r["avg_share"], "exits": r["exits"]})
    return {"starts": len(out), "avg_share": out[0]["avg_share"], "exits": out[0]["exits"], "end": str(nav.index[-1].date()),
            "smaller_dd_starts": sum(x["RULE"]["max_dd"] > x["FIXED"]["max_dd"] for x in out),
            "stats": {k: pd.DataFrame([x[k] for x in out]).mean().to_dict() for k in ("RULE", "FIXED", "Stocks")}}


def stage_test():
    d = pd.read_parquet(OUT / "data.parquet")
    level = (1 + d["mkt"]).cumprod().to_frame("STOCK")
    cash, spx = d["rf"], d["spx"]
    periods = {"1960–2006 (primary)": PRIMARY, **OTHER}
    raw = {p: run(level, cash, spx, w, RULE) for p, w in periods.items()}
    res = {"data_end": str(d.index[-1].date()), "periods": {p: compare(r, cash) for p, r in raw.items()}}
    h = res["periods"]["1960–2006 (primary)"]
    recent = res["periods"]["2007–2026"]
    res["H27"] = ("rejected" if not h["passes"] else
                  "pass, statistically supported" if h["p"] < 0.05 else "pass, not statistically significant")
    res["decision"] = ("no market exit rule" if not h["passes"] else
                       "candidate to build and run dry" if recent["passes"] else "not confirmed on recent data: no build")
    res["variants"] = {p: {v: compare(run(level, cash, spx, periods[p], kw), cash) for v, kw in VARIANTS.items()}
                       | {"20 bps per side": compare(run(level, cash, spx, periods[p], RULE, 0.0020), cash)}
                       for p in ("1960–2006 (primary)", "2007–2026")}
    res["falls"] = {}
    for f, (a, b) in FALLS.items():
        for r in raw.values():
            n = r["navs"]
            if n["RULE"].index[0] <= pd.Timestamp(a) <= n["RULE"].index[-1]:
                res["falls"][f] = {k: float(v.loc[:b].iloc[-1] / v.loc[:a].iloc[-1] - 1) for k, v in n.items()}
    res["kronos"] = kronos_window(d)
    (OUT / "report.json").write_text(json.dumps(res, indent=2))
    write_report(res)


def write_report(res: Dict):
    def line(name, c, k):
        s = c["stats"][k]
        return f"| {name} | {k} | {s['cagr']:+.2%} | {s['vol']:.1%} | {s['sharpe']:.3f} | {s['max_dd']:.1%} |"
    md = ["# Stage 17: weekly market exit and buy-back rule", "", f"**H27: {res['H27']}.** Decision: {res['decision']}. "
          f"Data to {res['data_end']}.", "", "| Period | Portfolio | CAGR | Vol | Sharpe | Max drawdown |", "|---|---|---|---|---|---|"]
    for p, c in res["periods"].items():
        md += [line(p, c, k) for k in ("RULE", "FIXED", "Stocks")]
    md.append("")
    for p, c in res["periods"].items():
        bb = "—" if c["bought_back_higher"] is None else f"{c['bought_back_higher']:.0%}"
        md.append(f"- {p}: Sharpe difference {c['sharpe_diff']:+.3f} (90% CI {c['ci90'][0]:+.3f}..{c['ci90'][1]:+.3f}, p {c['p']:.3f}); "
                  f"average stock share {c['avg_share']:.0%}; {c['exits']} exits ({c['exits_per_year']:.1f} a year); "
                  f"{bb} of {c['round_trips']} round trips bought back higher")
    md += ["", "## Major falls", "", "| Fall | RULE | FIXED | Stocks |", "|---|---|---|---|"]
    md += [f"| {f} | {x['RULE']:+.1%} | {x['FIXED']:+.1%} | {x['Stocks']:+.1%} |" for f, x in res["falls"].items()]
    md += ["", "## Variants (each vs its own FIXED mix)", "",
           "| Period | Variant | CAGR | Sharpe | Max drawdown | FIXED Sharpe | FIXED max drawdown | Exits | Both better |", "|---|---|---|---|---|---|---|---|---|"]
    for p, vs in res["variants"].items():
        for v, c in vs.items():
            a, b = c["stats"]["RULE"], c["stats"]["FIXED"]
            md.append(f"| {p} | {v} | {a['cagr']:+.2%} | {a['sharpe']:.3f} | {a['max_dd']:.1%} | {b['sharpe']:.3f} | "
                      f"{b['max_dd']:.1%} | {c['exits']} | {'yes' if c['passes'] else 'no'} |")
    k = res["kronos"]
    md += ["", f"## Kronos book, 2024-07..{k['end']} (mean of {k['starts']} starts)", "",
           "| Period | Portfolio | CAGR | Vol | Sharpe | Max drawdown |", "|---|---|---|---|---|---|"]
    md += [line("2024–2026", k, x) for x in ("RULE", "FIXED", "Stocks")]
    md += ["", f"Average stock share {k['avg_share']:.0%}, {k['exits']} exits; smaller drawdown than FIXED in "
           f"{k['smaller_dd_starts']} of {k['starts']} starts."]
    (OUT / "report.md").write_text("\n".join(md) + "\n")
    print("\n".join(md))


if __name__ == "__main__":
    {"data": stage_data, "test": stage_test}[sys.argv[1]]()
