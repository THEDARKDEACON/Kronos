"""
Macro as controller of Kronos vs momentum — tests pre-registered in
research/PREREGISTRATION.md (H1, H2, secondary family).

Usage (stages are resumable; outputs in $KRONOS_STATE_DIR/experiments/macro_control/):
  python -m research.macro_control prices   # long-history closes for momentum (2008..2024)
  python -m research.macro_control macro    # VIX, SPY, FRED term/credit, detector regime
  python -m research.macro_control ics      # weekly ICs: Kronos (2024+), momentum (2010+)
  python -m research.macro_control test     # H1, H2, secondary family -> report.md
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))

from config.paths import EXPERIMENTS_DIR  # noqa: E402

OUT = EXPERIMENTS_DIR / "macro_control"
OOS_DIR = EXPERIMENTS_DIR / "kronos_oos" / "kronos_eval"
HORIZON = 5

OOS_START, OOS_END = "2024-06-03", "2026-11-09"
LONG_START, LONG_END = "2010-01-04", "2024-05-27"
MACRO_TICKERS = ["^VIX", "SPY", "^TNX", "^IRX", "DX-Y.NYB", "CL=F", "GC=F"]
FRED_SERIES = {"term": "T10Y2Y", "credit": "BAA10Y"}
STATE_VARS = ["drawdown", "mkt_1m", "term", "credit"]


def mondays(start: str, end: str) -> List[pd.Timestamp]:
    return list(pd.date_range(start, end, freq="W-MON"))


def universe(d: pd.Timestamp) -> List[str]:
    from data.ingestion import get_universe
    u = get_universe(as_of_date=d.strftime("%Y-%m-%d"))
    return sorted({t.replace(".", "-") for t in u["Ticker"]})


def _download_closes(tickers: List[str], start: str, end: Optional[str] = None, chunk: int = 100) -> pd.DataFrame:
    import yfinance as yf
    frames = []
    for i in range(0, len(tickers), chunk):
        part = tickers[i:i + chunk]
        raw = yf.download(part, start=start, end=end, auto_adjust=True, progress=False,
                          group_by="ticker", threads=True)
        for t in part:
            try:
                s = raw[t]["Close"] if len(part) > 1 else raw["Close"]
                s = s.squeeze().dropna()
                if not s.empty:
                    frames.append(s.rename(t))
            except Exception:
                continue
        print(f"  downloaded {min(i + chunk, len(tickers))}/{len(tickers)}", flush=True)
    px = pd.concat(frames, axis=1).sort_index()
    px.index = pd.to_datetime(px.index).tz_localize(None)
    return px


# --- stages ------------------------------------------------------------------

def stage_prices():
    OUT.mkdir(parents=True, exist_ok=True)
    dates = mondays(LONG_START, LONG_END)
    snaps = sorted({tuple(universe(d)) for d in dates[::26]} | {tuple(universe(dates[-1]))})
    tickers = sorted(set().union(*map(set, snaps)))
    print(f"{len(tickers)} tickers across PIT snapshots {LONG_START}..{LONG_END}")
    px = _download_closes(tickers, start="2008-11-01", end="2024-06-15")
    px.to_parquet(OUT / "closes_long.parquet")
    print(f"saved {px.shape[1]} tickers x {px.shape[0]} days")


def _fred(series_id: str, key: str) -> pd.Series:
    import requests
    r = requests.get(
        "https://api.stlouisfed.org/fred/series/observations",
        params={"series_id": series_id, "api_key": key, "file_type": "json",
                "observation_start": "2008-01-01"},
        timeout=60,
    )
    r.raise_for_status()
    obs = r.json()["observations"]
    s = pd.Series({pd.Timestamp(o["date"]): (float(o["value"]) if o["value"] != "." else np.nan) for o in obs})
    return s.dropna().sort_index()


def _regimes(dates: List[pd.Timestamp], macro_px: pd.DataFrame) -> Dict[pd.Timestamp, str]:
    """Run the repo's MacroRegimeDetector PIT, serving its yfinance calls from macro_px."""
    import signals.macro_regime as mr

    class _CachedYF:
        @staticmethod
        def download(ticker, start=None, end=None, **_):
            if ticker not in macro_px.columns:
                return pd.DataFrame()
            s = macro_px[ticker].dropna()
            s = s[(s.index >= pd.Timestamp(start)) & (s.index < pd.Timestamp(end))]
            return pd.DataFrame({"Close": s})

    real = mr.yf
    mr.yf = _CachedYF
    try:
        det = mr.MacroRegimeDetector()
        return {d: det.get_current_regime(as_of_date=d.strftime("%Y-%m-%d")).primary_regime.value for d in dates}
    finally:
        mr.yf = real


def stage_macro():
    from dotenv import dotenv_values
    OUT.mkdir(parents=True, exist_ok=True)
    key = (os.getenv("FRED_API_KEY") or dotenv_values(REPO / ".env").get("FRED_API_KEY") or "").strip()
    if not key:
        raise SystemExit("FRED_API_KEY not set")
    mpx = _download_closes(MACRO_TICKERS, start="2008-11-01", chunk=len(MACRO_TICKERS))
    mpx.to_parquet(OUT / "macro_closes.parquet")
    fred = {name: _fred(sid, key) for name, sid in FRED_SERIES.items()}

    spy = mpx["SPY"].dropna()
    vix = mpx["^VIX"].dropna()
    rows = []
    for d in mondays(LONG_START, OOS_END):
        sp = spy[spy.index <= d]
        vx = vix[vix.index <= d]
        if len(sp) < 253 or vx.empty:
            continue
        prev_bday = d - pd.offsets.BDay(1)
        row = {
            "date": d,
            "vix": float(np.log(vx.iloc[-1])),
            "drawdown": float(sp.iloc[-1] / sp.iloc[-252:].max() - 1),
            "mkt_1m": float(sp.iloc[-1] / sp.iloc[-22] - 1),
        }
        for name, s in fred.items():
            s = s[s.index <= prev_bday]
            row[name] = float(s.iloc[-1]) if len(s) else np.nan
        rows.append(row)
    macro = pd.DataFrame(rows).set_index("date")
    oos_dates = [d for d in macro.index if d >= pd.Timestamp(OOS_START)]
    regimes = _regimes(oos_dates, mpx)
    macro["regime"] = pd.Series(regimes)
    macro.to_parquet(OUT / "macro.parquet")
    print(f"saved macro state for {len(macro)} weeks; regimes: {macro['regime'].value_counts().to_dict()}")


def _weekly_ics(px: pd.DataFrame, dates, signal_fn) -> pd.DataFrame:
    """signal_fn(d, members, i) -> {name: Series}. IC = Spearman vs 5-day forward return."""
    idx = px.index
    rows = []
    for d in dates:
        i = idx.searchsorted(d, side="right") - 1
        if i < 252 or i + HORIZON >= len(idx):
            continue
        members = [t for t in universe(d) if t in px.columns]
        p0, p5 = px.iloc[i][members], px.iloc[i + HORIZON][members]
        fwd = (p5 / p0 - 1).dropna()
        row = {"date": d, "n": int(len(fwd))}
        for name, sig in signal_fn(d, members, i).items():
            x = pd.concat([sig.rename("s"), fwd.rename("r")], axis=1).dropna()
            row[name] = x["s"].corr(x["r"], method="spearman") if len(x) >= 50 else np.nan
        rows.append(row)
    return pd.DataFrame(rows).set_index("date")


def _momentum(px: pd.DataFrame, members: List[str], i: int) -> pd.Series:
    # Same definition as signals.baselines.momentum_12_1 on a common calendar
    return (px.iloc[i - 21][members] / px.iloc[i - 252][members] - 1).replace([np.inf, -np.inf], np.nan)


def stage_ics():
    # OOS window: Kronos signals saved by research.oos_eval, prices from the same run
    p = pd.read_parquet(OOS_DIR / "prices.parquet")
    p["timestamps"] = pd.to_datetime(p["timestamps"]).dt.tz_localize(None)
    px_oos = p.pivot_table(index="timestamps", columns="ticker", values="close").sort_index()

    def oos_signals(d, members, i):
        f = OOS_DIR / "signals" / f"{d.date()}.parquet"
        sig = pd.read_parquet(f) if f.exists() else pd.DataFrame(columns=["Score"])
        return {"kronos": sig["Score"], "momentum": _momentum(px_oos, members, i)}

    oos = _weekly_ics(px_oos, mondays(OOS_START, OOS_END), oos_signals)
    oos["spread"] = oos["kronos"] - oos["momentum"]

    px_long = pd.read_parquet(OUT / "closes_long.parquet")
    long = _weekly_ics(px_long, mondays(LONG_START, LONG_END),
                       lambda d, m, i: {"momentum": _momentum(px_long, m, i)})
    oos.to_parquet(OUT / "ic_oos.parquet")
    long.to_parquet(OUT / "ic_long.parquet")
    print(f"OOS weeks {len(oos)}: mean IC kronos {oos['kronos'].mean():+.4f} momentum {oos['momentum'].mean():+.4f}")
    print(f"long weeks {len(long)}: mean IC momentum {long['momentum'].mean():+.4f}")


# --- statistics ----------------------------------------------------------------

def ols_nw(y: pd.Series, x: pd.Series, lags: int = 4) -> Dict:
    """OLS of y on [1, x] with Newey-West (Bartlett) standard errors."""
    df = pd.concat([y.rename("y"), x.rename("x")], axis=1).dropna()
    n = len(df)
    X = np.column_stack([np.ones(n), df["x"].values])
    Y = df["y"].values
    XtX_inv = np.linalg.inv(X.T @ X)
    beta = XtX_inv @ X.T @ Y
    e = Y - X @ beta
    Xe = X * e[:, None]
    S = Xe.T @ Xe
    for lag in range(1, lags + 1):
        w = 1 - lag / (lags + 1)
        G = Xe[lag:].T @ Xe[:-lag]
        S += w * (G + G.T)
    cov = XtX_inv @ S @ XtX_inv
    se = float(np.sqrt(cov[1, 1]))
    return {"n": n, "slope": float(beta[1]), "se": se, "t": float(beta[1] / se) if se > 0 else 0.0}


def _p(t: float, side: str) -> float:
    from scipy.stats import norm
    if side == "greater":
        return float(1 - norm.cdf(t))
    if side == "less":
        return float(norm.cdf(t))
    return float(2 * (1 - norm.cdf(abs(t))))


def _z(s: pd.Series) -> pd.Series:
    return (s - s.mean()) / s.std()


def holm(pvals: List[float]) -> List[float]:
    m = len(pvals)
    order = np.argsort(pvals)
    adj = np.empty(m)
    running = 0.0
    for rank, idx in enumerate(order):
        running = max(running, (m - rank) * pvals[idx])
        adj[idx] = min(1.0, running)
    return adj.tolist()


def stage_test():
    from scipy.stats import kruskal
    macro = pd.read_parquet(OUT / "macro.parquet")
    oos = pd.read_parquet(OUT / "ic_oos.parquet").join(macro, how="inner")
    long = pd.read_parquet(OUT / "ic_long.parquet").join(macro, how="inner")

    res: Dict = {"windows": {
        "oos": [str(oos.index.min().date()), str(oos.index.max().date()), len(oos)],
        "long": [str(long.index.min().date()), str(long.index.max().date()), len(long)],
    }}

    h1 = ols_nw(oos["spread"], _z(oos["vix"]))
    h1["p_one_sided"] = _p(h1["t"], "greater")
    h2 = ols_nw(long["momentum"], _z(long["vix"]))
    h2["p_one_sided"] = _p(h2["t"], "less")
    res["H1"] = {**h1, "hypothesis": "spread (Kronos - momentum IC) rises with VIX", "holds": h1["slope"] > 0 and h1["p_one_sided"] < 0.05}
    res["H2"] = {**h2, "hypothesis": "momentum IC falls with VIX (2010-2024)", "holds": h2["slope"] < 0 and h2["p_one_sided"] < 0.05}

    fam = []
    for var in STATE_VARS:
        for outcome in ["kronos", "momentum", "spread"]:
            r = ols_nw(oos[outcome], _z(oos[var]))
            fam.append({"window": "oos", "state": var, "outcome": outcome, **r, "p": _p(r["t"], "two")})
        r = ols_nw(long["momentum"], _z(long[var]))
        fam.append({"window": "long", "state": var, "outcome": "momentum", **r, "p": _p(r["t"], "two")})
    for outcome in ["kronos", "momentum", "spread"]:
        groups = [g[outcome].dropna().values for _, g in oos.groupby("regime") if g[outcome].notna().sum() >= 5]
        if len(groups) >= 2:
            stat, p = kruskal(*groups)
            fam.append({"window": "oos", "state": "regime", "outcome": outcome, "n": int(sum(map(len, groups))),
                        "slope": None, "se": None, "t": float(stat), "p": float(p)})
    for row, adj in zip(fam, holm([f["p"] for f in fam])):
        row["p_holm"] = adj
    res["secondary"] = fam
    rm = oos.groupby("regime")[["kronos", "momentum", "spread"]].agg(["mean", "count"]).round(4)
    rm.columns = [f"{a}_{b}" for a, b in rm.columns]
    res["regime_means"] = rm.to_dict(orient="index")
    res["descriptive_vix"] = {
        "oos_kronos": ols_nw(oos["kronos"], _z(oos["vix"])),
        "oos_momentum": ols_nw(oos["momentum"], _z(oos["vix"])),
    }
    res["decision"] = (
        "proceed to stage 2 (macro-conditional controller)" if res["H1"]["holds"] or res["H2"]["holds"]
        else "stop: macro does not predict factor efficacy here; keep static blend; move to FinBERT"
    )

    (OUT / "report.json").write_text(json.dumps(res, indent=2, default=str))
    _write_md(res, oos, long)
    print((OUT / "report.md").read_text())


def _write_md(res: Dict, oos: pd.DataFrame, long: pd.DataFrame):
    def line(name, r, side):
        return (f"| {name} | {r['n']} | {r['slope']:+.4f} | {r['se']:.4f} | {r['t']:+.2f} | "
                f"{r['p_one_sided']:.3f} ({side}) | {'**yes**' if r['holds'] else 'no'} |")
    md = [
        "# Macro as controller — pre-registered tests",
        "",
        f"OOS window {res['windows']['oos'][0]}..{res['windows']['oos'][1]} ({res['windows']['oos'][2]} weeks); "
        f"long window {res['windows']['long'][0]}..{res['windows']['long'][1]} ({res['windows']['long'][2]} weeks). "
        "Slopes are per 1 SD of the state variable; Newey-West SE (4 lags).",
        "",
        "## Primary",
        "",
        "| Hypothesis | n | Slope | SE | t | p | Holds |",
        "|---|---|---|---|---|---|---|",
        line("H1: Kronos−momentum IC spread rises with VIX (OOS)", res["H1"], "one-sided >"),
        line("H2: momentum IC falls with VIX (2010–2024)", res["H2"], "one-sided <"),
        "",
        f"**Decision:** {res['decision']}",
        "",
        "## Secondary (exploratory, Holm-adjusted across the family)",
        "",
        "| Window | State | Outcome | n | Slope / stat | t | p | p (Holm) |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for f in res["secondary"]:
        slope = f"{f['slope']:+.4f}" if f["slope"] is not None else f"KW {f['t']:.2f}"
        t = f"{f['t']:+.2f}" if f["slope"] is not None else ""
        md.append(f"| {f['window']} | {f['state']} | {f['outcome']} | {f['n']} | {slope} | {t} | {f['p']:.3f} | {f['p_holm']:.3f} |")
    md += ["", "## Context", "",
           f"- Mean weekly IC, OOS: Kronos {oos['kronos'].mean():+.4f}, momentum {oos['momentum'].mean():+.4f}; "
           f"long window momentum {long['momentum'].mean():+.4f}.",
           f"- Descriptive (not tested), OOS slope on VIX: Kronos {res['descriptive_vix']['oos_kronos']['slope']:+.4f} "
           f"(t {res['descriptive_vix']['oos_kronos']['t']:+.2f}), momentum {res['descriptive_vix']['oos_momentum']['slope']:+.4f} "
           f"(t {res['descriptive_vix']['oos_momentum']['t']:+.2f})."]
    (OUT / "report.md").write_text("\n".join(md) + "\n")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=["prices", "macro", "ics", "test"])
    a = ap.parse_args()
    {"prices": stage_prices, "macro": stage_macro, "ics": stage_ics, "test": stage_test}[a.stage]()


if __name__ == "__main__":
    main()
