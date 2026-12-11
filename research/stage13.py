"""
Stage 13 (pre-registered in research/PREREGISTRATION.md, commits 277058d + 0f1c8a9):
new edge candidates against the frozen baseline.

  V1 resmom  Kronos + residual momentum (scaled market-model alpha, amendment 1)
  V2 ear     Kronos + 12-1 momentum + earnings-announcement return, equal weights
  V3 buffer  baseline ranking; holdings kept while in the top 30%

  python -m research.stage13 filings   # EDGAR Item 2.02 index for the S&P 400/600 holdouts
  python -m research.stage13 test      # H22a-c (primary), H20/H21 and the rest (secondary)
"""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path
from typing import Callable, Dict, List, Optional

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))

from config.paths import EXPERIMENTS_DIR  # noqa: E402
from research import winrate as wr  # noqa: E402

OUT = EXPERIMENTS_DIR / "stage13"
SP500_FILINGS = EXPERIMENTS_DIR / "finbert" / "filings.parquet"
HOLD_FILINGS = OUT / "holdout_filings.parquet"
LONG_START, LONG_END = "2010-01-04", "2024-05-13"
FWD = 20
EAR_MAX_AGE = 63
BUFFER_KEEP = 0.70


# --------------------------------------------------------------------------- data

def stage_filings():
    """Item 2.02 8-K index for the holdout tickers (dates and items only)."""
    from research.sec_filings import Edgar, START, END
    OUT.mkdir(parents=True, exist_ok=True)
    ed = Edgar()
    ct = ed.get("https://www.sec.gov/files/company_tickers.json").json()
    cik_of = {v["ticker"].upper().replace(".", "-"): int(v["cik_str"]) for v in ct.values()}
    tickers = sorted(set(pd.read_parquet(wr.HOLD / "universe.parquet")["Ticker"]))
    mapped = {t: cik_of[t] for t in tickers if t in cik_of}
    print(f"{len(mapped)}/{len(tickers)} holdout tickers have a current SEC CIK", flush=True)
    rows = []
    for k, (ticker, cik) in enumerate(sorted(mapped.items())):
        j = ed.get(f"https://data.sec.gov/submissions/CIK{cik:010d}.json").json()
        blocks = [j["filings"]["recent"]]
        for extra in j["filings"].get("files", []):
            if extra.get("filingTo", "9999") >= "2023-01-01":
                r = ed.get(f"https://data.sec.gov/submissions/{extra['name']}")
                if r is not None:
                    blocks.append(r.json())
        for b in blocks:
            for i, form in enumerate(b["form"]):
                items = b.get("items", [""] * len(b["form"]))[i] or ""
                fdate = b["filingDate"][i]
                if form == "8-K" and "2.02" in items and "2023-01-01" <= fdate <= END:
                    rows.append({"ticker": ticker, "cik": cik, "filing_date": fdate,
                                 "accepted": b["acceptanceDateTime"][i], "items": items})
        if (k + 1) % 100 == 0:
            print(f"  {k + 1}/{len(mapped)} companies ({ed.n} requests)", flush=True)
    f = pd.DataFrame(rows).drop_duplicates()
    f.to_parquet(HOLD_FILINGS)
    print(f"{len(f)} Item 2.02 filings for {f['ticker'].nunique()} holdout tickers")


def reaction_sessions(filings: pd.DataFrame, sessions: pd.DatetimeIndex) -> pd.DataFrame:
    """Row of the reaction session s per filing (registered rule: < 16:00 NY on a session day → same day)."""
    f = filings.copy()
    acc = pd.to_datetime(f["accepted"], utc=True).dt.tz_convert("America/New_York")
    day = acc.dt.tz_localize(None).dt.normalize()
    after_close = acc.dt.hour >= 16
    pos = sessions.searchsorted(day.values, side="left")  # first session on/after the day
    on_session = (pos < len(sessions)) & (sessions[np.minimum(pos, len(sessions) - 1)] == day.values)
    pos = np.where(on_session & after_close.values, pos + 1, pos)
    f["s"] = pos
    return f[(f["s"] >= 1) & (f["s"] < len(sessions) - 1)][["ticker", "s"]]


class EarTable:
    """Latest usable EAR per ticker at a row i."""

    def __init__(self, px: pd.DataFrame, bench: pd.Series, filings: pd.DataFrame):
        ev = reaction_sessions(filings, px.index)
        ev = ev[ev["ticker"].isin(px.columns)].drop_duplicates().sort_values(["ticker", "s"])
        b = bench.reindex(px.index).values
        self.by_ticker: Dict[str, tuple] = {}
        for t, g in ev.groupby("ticker"):
            s = g["s"].values
            p = px[t].values
            ear = (p[s + 1] / p[s - 1] - 1) - (b[s + 1] / b[s - 1] - 1)
            ok = np.isfinite(ear)
            self.by_ticker[t] = (s[ok], ear[ok])

    def at(self, i: int, names) -> pd.Series:
        out = {}
        for t in names:
            if t not in self.by_ticker:
                continue
            s, ear = self.by_ticker[t]
            k = np.searchsorted(s, i - 1, side="right") - 1  # latest event with s + 1 <= i
            if k >= 0 and i - s[k] <= EAR_MAX_AGE:
                out[t] = ear[k]
        return pd.Series(out, dtype=float)


def residual_momentum(px: pd.DataFrame, bench: pd.Series, i: int, names) -> pd.Series:
    """Amendment 1: n·alpha / sigma_e of the market model over rows (i-252, i-21]."""
    win = px[list(names)].iloc[i - 252:i - 20]
    r = win.pct_change().iloc[1:].values                     # returns on rows i-251..i-21
    m = bench.reindex(win.index).pct_change().iloc[1:].values[:, None]
    w = np.isfinite(r) & np.isfinite(m)
    n = w.sum(0)
    R, M = np.where(w, r, 0.0), np.where(w, m, 0.0)
    with np.errstate(invalid="ignore", divide="ignore"):
        mx, my = M.sum(0) / n, R.sum(0) / n
        dm, dr = np.where(w, M - mx, 0.0), np.where(w, R - my, 0.0)
        beta = (dm * dr).sum(0) / (dm * dm).sum(0)
        alpha = my - beta * mx
        e = np.where(w, R - alpha - beta * M, 0.0)
        sd = np.sqrt((e * e).sum(0) / (n - 2))
        rm = n * alpha / sd
    rm[n < 200] = np.nan
    return pd.Series(rm, index=list(names)).replace([np.inf, -np.inf], np.nan)


# --------------------------------------------------------------------------- books

def pct(s: pd.Series) -> pd.Series:
    return s.rank(pct=True)


def w_baseline(df, prev):
    return wr.w_baseline(df)


def w_resmom(df, prev):
    d = df.dropna(subset=["rm"])
    score = pct(d["kronos"]) + pct(d["rm"])
    top = score.nlargest(len(d) // 5).index
    return pd.Series(1.0 / len(top), index=top)


def w_ear(df, prev):
    e = pct(df["ear"]).fillna(0.5)
    score = df["k_pct"] + df["m_pct"] + e
    top = score.nlargest(len(df) // 5).index
    return pd.Series(1.0 / len(top), index=top)


def w_buffer(df, prev):
    k = len(df) // 5
    rank = df["blend"].rank(pct=True)
    held = [t for t in (prev if prev is not None else []) if t in rank.index and rank[t] >= BUFFER_KEEP]
    keep = list(df.loc[held, "blend"].nlargest(k).index)
    fill = [t for t in df["blend"].sort_values(ascending=False).index if t not in set(keep)]
    pick = keep + fill[: k - len(keep)]
    return pd.Series(1.0 / len(pick), index=pick)


BOOKS: Dict[str, Callable] = {"baseline": w_baseline, "V1 resmom": w_resmom, "V2 ear": w_ear, "V3 buffer": w_buffer}


def evaluate(u, snap: Callable, weights_fn: Callable, cost: float = wr.COST) -> Dict:
    """research.winrate.evaluate with the previous book's names passed to the weights (for V3)."""
    dates = wr.mondays()
    snaps: Dict = {}
    per_start = []
    for s0 in range(wr.HOLD_WEEKS):
        reb = dates[s0::wr.HOLD_WEEKS]
        prev, rows = None, []
        for a, b in zip(reb[:-1], reb[1:]):
            ia, ib = u.row(a), u.row(b)
            if a not in snaps:
                snaps[a] = snap(a)
            df = snaps[a]
            if df is None or ib <= ia:
                prev = None
                continue
            w = weights_fn(df, None if prev is None else list(prev.index))
            w = w[w > 0]
            r = (u.px.iloc[ib][w.index] / u.px.iloc[ia][w.index] - 1).fillna(0.0)
            if prev is None:
                turnover = w.abs().sum()
            else:
                allv = set(w.index) | set(prev.index)
                turnover = sum(abs(w.get(t, 0.0) - prev.get(t, 0.0)) for t in allv)
            net = float((w * r).sum()) - cost * turnover
            bench = float(u.bench.iloc[ib] / u.bench.iloc[ia] - 1)
            rows.append({"start": a, "offset": s0, "net": net, "bench": bench, "excess": net - bench,
                         "turnover": turnover, "n": int(len(w))})
            grown = w * (1 + r)
            prev = grown / grown.sum()
        per_start.append(pd.DataFrame(rows))
    stats = []
    for p in per_start:
        if len(p) < 3:
            continue
        sd = p["excess"].std()
        stats.append({"win": float((p["excess"] > 0).mean()), "ann_excess": float(p["excess"].mean() * 13),
                      "ir": float(p["excess"].mean() / sd * math.sqrt(13)) if sd > 0 else 0.0,
                      "turnover": float(p["turnover"].mean()), "names": float(p["n"].mean())})
    allp = pd.concat(per_start, ignore_index=True)
    return {"stats": pd.DataFrame(stats).mean().to_dict(), "periods": allp}


def snapshot_fn(u, ear: EarTable) -> Callable:
    def snap(d):
        df = u.snapshot(d)
        if df is None:
            return None
        i = u.row(d)
        df = df.copy()
        df["rm"] = residual_momentum(u.px, u.bench, i, df.index)
        df["ear"] = ear.at(i, df.index).reindex(df.index)
        return df
    return snap


def universes():
    f500 = pd.read_parquet(SP500_FILINGS)
    fh = pd.read_parquet(HOLD_FILINGS)
    out = {}
    u = wr.sp500_universe()
    out["sp500"] = (u, EarTable(u.px, u.bench, f500[f500["items"].str.contains("2.02")]))
    for key in wr.INDEXES:
        u = wr.holdout_universe(key)
        out[key] = (u, EarTable(u.px, u.bench, fh))
    return out


# --------------------------------------------------------------------------- tests

def holm(pvals: Dict[str, float]) -> Dict[str, float]:
    order = sorted(pvals, key=pvals.get)
    m, out, run = len(order), {}, 0.0
    for k, name in enumerate(order):
        run = max(run, min(1.0, (m - k) * pvals[name]))
        out[name] = run
    return out


def long_window_ics() -> pd.DataFrame:
    """Weekly Spearman ICs of RM, 12-1 momentum and EAR vs the next 20 sessions (S&P 500, 2010-2024)."""
    from research.macro_control import universe as pit_members, _momentum
    px = pd.read_parquet(EXPERIMENTS_DIR / "macro_control" / "closes_long.parquet")
    px.index = pd.to_datetime(px.index).tz_localize(None)
    spy = pd.read_parquet(EXPERIMENTS_DIR / "macro_control" / "macro_closes.parquet")["SPY"]
    spy.index = pd.to_datetime(spy.index).tz_localize(None)
    spy = spy.reindex(px.index).ffill()
    f = pd.read_parquet(SP500_FILINGS)
    ear = EarTable(px, spy, f[f["items"].str.contains("2.02")])
    rows = []
    for d in pd.date_range(LONG_START, LONG_END, freq="W-MON"):
        i = int(px.index.searchsorted(d, side="right") - 1)
        if i < 252 or i + FWD >= len(px):
            continue
        names = [t for t in pit_members(d) if t in px.columns]
        fwd = (px.iloc[i + FWD][names] / px.iloc[i][names] - 1)
        sig = pd.DataFrame({"fwd": fwd, "mom": _momentum(px, names, i),
                            "rm": residual_momentum(px, spy, i, names), "ear": ear.at(i, names).reindex(names)})
        a = sig.dropna(subset=["fwd", "mom", "rm"])
        e = sig.dropna(subset=["fwd", "ear"])
        if len(a) < 100:
            continue
        rows.append({"date": d, "ic_mom": a["fwd"].corr(a["mom"], method="spearman"),
                     "ic_rm": a["fwd"].corr(a["rm"], method="spearman"),
                     "ic_ear": e["fwd"].corr(e["ear"], method="spearman") if len(e) >= 100 else np.nan,
                     "n": len(a), "n_ear": len(e)})
    return pd.DataFrame(rows)


def stage_test():
    from research.macro_control import _p
    from research.stages_4_6 import nw_mean
    OUT.mkdir(parents=True, exist_ok=True)
    res: Dict = {"universes": {}}
    diffs: Dict[str, List[pd.Series]] = {k: [] for k in BOOKS if k != "baseline"}
    oos_ics = {}
    for key, (u, ear) in universes().items():
        snap = snapshot_fn(u, ear)
        evs = {name: evaluate(u, snap, fn) for name, fn in BOOKS.items()}
        res["universes"][key] = {name: ev["stats"] for name, ev in evs.items()}
        base = evs["baseline"]["periods"].groupby("start")["excess"].mean()
        for name in diffs:
            v = evs[name]["periods"].groupby("start")["excess"].mean()
            diffs[name].append((v - base).rename(key))
        # OOS-window coverage and ICs (secondary, descriptive)
        ics = []
        for d in wr.mondays():
            df = snap(d)
            i, j = u.row(d), u.row(d) + FWD
            if df is None or j >= len(u.px):
                continue
            fwd = u.px.iloc[j][df.index] / u.px.iloc[i][df.index] - 1
            ics.append({"rm": fwd.corr(df["rm"], method="spearman"), "mom": fwd.corr(df["mom"], method="spearman"),
                        "ear": fwd.corr(df["ear"], method="spearman"), "ear_cov": df["ear"].notna().mean()})
        oos_ics[key] = pd.DataFrame(ics).mean().to_dict()
        print(f"{key}: " + ", ".join(f"{n} {s['ann_excess']:+.2%}" for n, s in res["universes"][key].items()), flush=True)
    res["oos_ic"] = oos_ics

    primary, pvals = {}, {}
    hyp = {"V1 resmom": "H22a", "V2 ear": "H22b", "V3 buffer": "H22c"}
    for name, parts in diffs.items():
        pooled = pd.concat(parts, axis=1).mean(axis=1)
        nw = nw_mean(pooled, lags=4)
        nw["p"] = _p(nw["t"], "greater")
        nw["per_universe_ann"] = {s.name: float(s.mean() * 13) for s in parts}
        primary[hyp[name]] = {"candidate": name, **nw}
        pvals[hyp[name]] = nw["p"]
    for h, p in holm(pvals).items():
        primary[h]["p_holm"] = p
        primary[h]["supported"] = bool(primary[h]["mean"] > 0 and p < 0.05)
    res["primary"] = primary

    lw = long_window_ics()
    lw.to_parquet(OUT / "long_window_ic.parquet")
    h20 = nw_mean(lw["ic_rm"] - lw["ic_mom"], lags=4)
    h20["p"] = _p(h20["t"], "greater")
    h21 = nw_mean(lw["ic_ear"].dropna(), lags=4)
    h21["p"] = _p(h21["t"], "greater")
    sec = holm({"H20": h20["p"], "H21": h21["p"]})
    h20["p_holm"], h21["p_holm"] = sec["H20"], sec["H21"]
    res["secondary"] = {"H20": h20, "H21": h21, "long_ic_means": lw[["ic_mom", "ic_rm", "ic_ear"]].mean().to_dict(),
                        "long_weeks": int(len(lw))}
    (OUT / "report.json").write_text(json.dumps(res, indent=2, default=str))
    write_report(res)


def write_report(res: Dict):
    md = ["# Stage 13 — new edge candidates", "",
          f"Pre-registered 277058d + amendment 0f1c8a9. {wr.START}..{wr.END}, 4-week holds, 4 staggered starts, "
          "5 bps per side. Benchmarks SPY / IJH / IJR.", "",
          "## Primary (pooled S&P 500 + 400 + 600 paired difference vs baseline, NW 4 lags, Holm)", "",
          "| Hypothesis | Candidate | Δ per 4 weeks | Δ p.a. | t | p | Holm p | Per universe Δ p.a. | Result |",
          "|---|---|---|---|---|---|---|---|---|"]
    for h, r in res["primary"].items():
        pu = ", ".join(f"{k} {v:+.2%}" for k, v in r["per_universe_ann"].items())
        md.append(f"| {h} | {r['candidate']} | {r['mean']:+.4f} | {r['mean'] * 13:+.2%} | {r['t']:+.2f} | "
                  f"{r['p']:.3f} | {r['p_holm']:.3f} | {pu} | {'**supported**' if r['supported'] else 'not supported'} |")
    md += ["", "## Per universe", "", "| Universe | Book | Win vs benchmark | Net excess p.a. | IR | Turnover / rebalance | Names |",
           "|---|---|---|---|---|---|---|"]
    for k, books in res["universes"].items():
        for name, s in books.items():
            md.append(f"| {k} | {name} | {s['win']:.1%} | {s['ann_excess']:+.2%} | {s['ir']:+.2f} | "
                      f"{s['turnover']:.2f} | {s['names']:.0f} |")
    s = res["secondary"]
    md += ["", "## Secondary", "",
           f"Long window S&P 500, {s['long_weeks']} weeks (2010-01..2024-05), 20-session forward IC: "
           f"mom {s['long_ic_means']['ic_mom']:+.4f}, RM {s['long_ic_means']['ic_rm']:+.4f}, "
           f"EAR {s['long_ic_means']['ic_ear']:+.4f}.",
           f"- **H20** RM IC − mom IC: {s['H20']['mean']:+.4f}, t {s['H20']['t']:+.2f}, p {s['H20']['p']:.3f}, "
           f"Holm {s['H20']['p_holm']:.3f}",
           f"- **H21** EAR IC: {s['H21']['mean']:+.4f}, t {s['H21']['t']:+.2f}, p {s['H21']['p']:.3f}, "
           f"Holm {s['H21']['p_holm']:.3f}", "",
           "OOS-window mean 20-session ICs: " + "; ".join(
               f"{k}: mom {v['mom']:+.4f}, RM {v['rm']:+.4f}, EAR {v['ear']:+.4f} (EAR coverage {v['ear_cov']:.0%})"
               for k, v in res["oos_ic"].items())]
    (OUT / "report.md").write_text("\n".join(md) + "\n")
    print("\n".join(md))


STAGES = {"filings": stage_filings, "test": stage_test}

if __name__ == "__main__":
    STAGES[sys.argv[1] if len(sys.argv) > 1 else "test"]()
