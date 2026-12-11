"""
Stage 15 of research/PREREGISTRATION.md: FinBERT earnings-release event strategy.

Usage (outputs under $KRONOS_STATE_DIR/experiments/stage15/):
  python -m research.stage15 filings   # EDGAR Item 2.02 index for the S&P 400/600 holdout (with accessions)
  python -m research.stage15 text      # press-release sentences (stage-3 code)
  python -m research.stage15 score     # FinBERT tone (stage-3 code; GPU if available)
  python -m research.stage15 prices    # holdout opens/closes from yfinance
  python -m research.stage15 events    # holdout events (stage-6 construction)
  python -m research.stage15 select    # pick the variant on the S&P 500 (stage-6 events)
  python -m research.stage15 test      # H25 and the secondary family -> report.md
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Dict, List

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))

from config.paths import EXPERIMENTS_DIR  # noqa: E402
from research.macro_control import _p, holm  # noqa: E402
from research.stages_4_6 import entry_index, nw_mean  # noqa: E402

OUT = EXPERIMENTS_DIR / "stage15"
SP_EVENTS = EXPERIMENTS_DIR / "stages_4_6" / "events.parquet"
SPY_OC = EXPERIMENTS_DIR / "stages_4_6" / "spy_oc.parquet"
HOLD_UNIVERSE = EXPERIMENTS_DIR / "winrate" / "holdout" / "universe.parquet"
HO_EVENTS = OUT / "events_holdout.parquet"

COST = 0.0010           # per side, per stock leg
REF_DAYS = 91           # tone-percentile reference window (calendar days)
MIN_REF = 200
TOP, BOTTOM = 0.80, 0.20
MIN_LEGS = 10           # legs per month
NW_LAGS = 4
SLEEVE_W = 0.02         # sleeve simulation: capital per leg
VARIANTS = {             # name: (return column, long-short?)
    "LS1": ("oc", True),
    "LS5": ("hold5", True),
    "L1": ("oc", False),
    "L5": ("hold5", False),
}
HOLD_SESSIONS = {"oc": 1, "hold5": 5}


# --------------------------------------------------------------------------- data (HPC)

def stage_filings():
    """Item 2.02 8-Ks of the holdout tickers, 2009-12..2026-11, with accession and primary document."""
    from research import sec_filings as sf
    OUT.mkdir(parents=True, exist_ok=True)
    ed = sf.Edgar()
    ct = ed.get("https://www.sec.gov/files/company_tickers.json").json()
    cik_of = {v["ticker"].upper().replace(".", "-"): int(v["cik_str"]) for v in ct.values()}
    tickers = sorted({t.replace(".", "-") for t in pd.read_parquet(HOLD_UNIVERSE)["Ticker"]})
    mapped = {t: cik_of[t] for t in tickers if t in cik_of}
    print(f"{len(mapped)}/{len(tickers)} holdout tickers have a current SEC CIK", flush=True)
    out_path = OUT / "filings.parquet"
    done = set(pd.read_parquet(out_path)["cik"]) if out_path.exists() else set()
    rows: List[Dict] = []
    for k, (ticker, cik) in enumerate(sorted(mapped.items())):
        if cik in done:
            continue
        j = ed.get(f"https://data.sec.gov/submissions/CIK{cik:010d}.json").json()
        blocks = [j["filings"]["recent"]]
        for extra in j["filings"].get("files", []):
            if extra.get("filingTo", "9999") >= sf.START:
                r = ed.get(f"https://data.sec.gov/submissions/{extra['name']}")
                if r is not None:
                    blocks.append(r.json())
        for b in blocks:
            for i, form in enumerate(b["form"]):
                items = b.get("items", [""] * len(b["form"]))[i] or ""
                fdate = b["filingDate"][i]
                if form == "8-K" and "2.02" in items and sf.START <= fdate <= sf.END:
                    rows.append({"ticker": ticker, "cik": cik, "accession": b["accessionNumber"][i],
                                 "filing_date": fdate, "accepted": b["acceptanceDateTime"][i],
                                 "items": items, "primary_doc": b["primaryDocument"][i]})
        if (k + 1) % 50 == 0:
            sf._append(out_path, rows)
            rows = []
            print(f"  indexed {k + 1}/{len(mapped)} companies ({ed.n} requests)", flush=True)
    sf._append(out_path, rows)
    f = pd.read_parquet(out_path)
    print(f"{len(f)} Item 2.02 filings for {f['ticker'].nunique()} holdout tickers")


def stage_text():
    """Stage-3 text extraction, pointed at the holdout index."""
    from research import sec_filings as sf
    sf.OUT, sf.TEXT_DIR = OUT, OUT / "text"
    sf.stage_text()


def stage_score():
    """Stage-3 FinBERT scoring, pointed at the holdout text (writes tone_v2.parquet here)."""
    from research import finbert_study as fs
    fs.OUT, fs.TEXT_DIR = OUT, OUT / "text"
    fs.stage_score()


def stage_prices():
    import yfinance as yf
    OUT.mkdir(parents=True, exist_ok=True)
    tickers = sorted(set(pd.read_parquet(OUT / "filings.parquet")["ticker"]))
    frames_o, frames_c = {}, {}
    for attempt in range(3):
        todo = [t for t in tickers if t not in frames_c]
        if not todo:
            break
        for i in range(0, len(todo), 100):
            part = todo[i:i + 100]
            try:
                raw = yf.download(part, start="2009-11-01", end="2026-11-26", auto_adjust=True,
                                  progress=False, group_by="ticker", threads=True)
            except Exception as e:  # noqa: BLE001
                print(f"  batch failed: {e}", flush=True)
                continue
            for t in part:
                try:
                    o, c = raw[t]["Open"].squeeze(), raw[t]["Close"].squeeze()
                except Exception:  # noqa: BLE001
                    continue
                if c.notna().sum() > 0:
                    frames_o[t], frames_c[t] = o.rename(t), c.rename(t)
            print(f"  attempt {attempt + 1}: {min(i + 100, len(todo))}/{len(todo)}", flush=True)
            time.sleep(2)
    for name, frames in (("opens", frames_o), ("closes", frames_c)):
        df = pd.concat(frames.values(), axis=1).sort_index()
        df.index = pd.to_datetime(df.index).tz_localize(None)
        df.to_parquet(OUT / f"{name}.parquet")
    print(f"{len(frames_c)}/{len(tickers)} tickers with prices")


def build_events(f: pd.DataFrame, o: pd.DataFrame, c: pd.DataFrame, spy: pd.DataFrame) -> pd.DataFrame:
    """Stage-6 construction: entry session, market-adjusted oc / gap / hold5."""
    acc = pd.to_datetime(f["accepted"], utc=True).dt.tz_convert("America/New_York")
    mins = acc.dt.hour * 60 + acc.dt.minute
    f = f.assign(acc_day=acc.dt.tz_localize(None).dt.normalize().values,
                 timing=np.where(mins < 570, "pre", np.where(mins >= 960, "post", "intraday")))
    f = f[f["timing"] != "intraday"]
    idx = c.index.intersection(spy.index)
    o, c, spy = o.reindex(idx), c.reindex(idx), spy.reindex(idx)
    rows = []
    for r in f.itertuples():
        if r.ticker not in c.columns:
            continue
        e = entry_index(idx, r.acc_day, r.timing)
        if e < 1 or e + 4 >= len(idx):
            continue
        oe, ce, cp, c5 = o[r.ticker].iloc[e], c[r.ticker].iloc[e], c[r.ticker].iloc[e - 1], c[r.ticker].iloc[e + 4]
        so, sc, scp, sc5 = spy["Open"].iloc[e], spy["Close"].iloc[e], spy["Close"].iloc[e - 1], spy["Close"].iloc[e + 4]
        if np.isnan([oe, ce, cp, c5]).any() or oe <= 0:
            continue
        rows.append({"date": idx[e], "ticker": r.ticker, "tone": r.tone,
                     "oc": (ce / oe - 1) - (sc / so - 1),
                     "gap": (oe / cp - 1) - (so / scp - 1),
                     "hold5": (c5 / oe - 1) - (sc5 / so - 1)})
    return pd.DataFrame(rows)


def stage_events():
    f = pd.read_parquet(OUT / "filings.parquet")
    tone = pd.read_parquet(OUT / "tone_v2.parquet")
    f = f[f["items"].str.contains("2.02", regex=False)].merge(tone, on="accession").dropna(subset=["tone"])
    o, c = pd.read_parquet(OUT / "opens.parquet"), pd.read_parquet(OUT / "closes.parquet")
    spy = pd.read_parquet(SPY_OC)
    ev = build_events(f, o, c, spy)
    sp = pd.read_parquet(SP_EVENTS)[["date", "ticker"]].assign(in_sp=True)
    ev = ev.merge(sp, on=["date", "ticker"], how="left")
    n_overlap = int(ev["in_sp"].fillna(False).sum())
    ev = ev[ev["in_sp"].isna()].drop(columns="in_sp").drop_duplicates(["date", "ticker"])
    ev.to_parquet(HO_EVENTS)
    print(f"{len(ev)} holdout events ({n_overlap} dropped as S&P 500 overlaps), "
          f"{ev['ticker'].nunique()} tickers, {ev['date'].min().date()}..{ev['date'].max().date()}")


# --------------------------------------------------------------------------- strategy

def tone_percentile(ev: pd.DataFrame) -> pd.Series:
    """Share of the universe's events in [entry − 91d, entry − 1d] with a lower tone (NaN if < 200)."""
    ev = ev.sort_values("date")
    dates = ev["date"].values.astype("datetime64[ns]")
    tones = ev["tone"].values
    out = np.full(len(ev), np.nan)
    for d in np.unique(dates):
        lo = np.searchsorted(dates, d - np.timedelta64(REF_DAYS, "D"), side="left")
        hi = np.searchsorted(dates, d - np.timedelta64(1, "D"), side="right")
        if hi - lo < MIN_REF:
            continue
        ref = np.sort(tones[lo:hi])
        m = dates == d
        out[m] = np.searchsorted(ref, tones[m], side="left") / len(ref)
    return pd.Series(out, index=ev.index).reindex(ev.index)


def legs(ev: pd.DataFrame, variant: str, cost: float = COST) -> pd.DataFrame:
    col, ls = VARIANTS[variant]
    top = ev[ev["pct"] >= TOP]
    out = [pd.DataFrame({"date": top["date"], "ticker": top["ticker"], "side": 1,
                         "net": top[col] - 2 * cost})]
    if ls:
        bot = ev[ev["pct"] <= BOTTOM]
        out.append(pd.DataFrame({"date": bot["date"], "ticker": bot["ticker"], "side": -1,
                                 "net": -bot[col] - 2 * cost}))
    return pd.concat(out, ignore_index=True).dropna(subset=["net"])


def monthly(lg: pd.DataFrame) -> pd.Series:
    g = lg.groupby(lg["date"].dt.to_period("M"))["net"]
    n, m = g.size(), g.mean()
    return m[n >= MIN_LEGS]


def test_variant(ev: pd.DataFrame, variant: str, cost: float = COST) -> Dict:
    lg = legs(ev, variant, cost)
    r = nw_mean(monthly(lg), lags=NW_LAGS)
    r["p"] = _p(r["t"], "greater") if r.get("t") is not None else 1.0
    r["legs"] = int(len(lg))
    r["mean_per_leg"] = float(lg["net"].mean()) if len(lg) else None
    return r


def sleeve(ev: pd.DataFrame, variant: str, sessions: pd.DatetimeIndex) -> Dict:
    """Each leg gets 2% of sleeve capital at entry; simple (non-compounded) P&L booked at entry month."""
    col, _ = VARIANTS[variant]
    lg = legs(ev, variant)
    pnl_m = (SLEEVE_W * lg.groupby(lg["date"].dt.to_period("M"))["net"].sum())
    months = pd.period_range(lg["date"].min(), lg["date"].max(), freq="M")
    pnl_m = pnl_m.reindex(months, fill_value=0.0)
    ann, vol = float(pnl_m.mean() * 12), float(pnl_m.std() * np.sqrt(12))
    # concurrency: legs open from entry session through the exit session
    pos = sessions.searchsorted(lg["date"].values)
    open_count = np.zeros(len(sessions) + HOLD_SESSIONS[col] + 1)
    np.add.at(open_count, pos, 1)
    np.add.at(open_count, pos + HOLD_SESSIONS[col], -1)
    gross = np.cumsum(open_count)[:len(sessions)] * SLEEVE_W
    return {"annual": ann, "vol": vol, "sharpe": ann / vol if vol > 0 else None,
            "max_gross": float(gross.max()), "mean_gross": float(gross[gross > 0].mean()) if (gross > 0).any() else 0.0,
            "legs_per_year": float(len(lg) / (len(months) / 12))}


def by_year(ev: pd.DataFrame, variant: str) -> Dict:
    lg = legs(ev, variant)
    g = lg.groupby(lg["date"].dt.year)["net"]
    return {int(y): {"legs": int(n), "mean": float(m)} for (y, n), m in zip(g.size().items(), g.mean())}


def _with_pct(ev: pd.DataFrame) -> pd.DataFrame:
    ev = ev.copy()
    ev["pct"] = tone_percentile(ev)
    return ev


def stage_select():
    OUT.mkdir(parents=True, exist_ok=True)
    sp = _with_pct(pd.read_parquet(SP_EVENTS))
    res = {v: test_variant(sp, v) for v in VARIANTS}
    best = max(res, key=lambda v: res[v]["t"])
    sel = {"selected": best, "sp500": res, "stop": res[best]["mean"] <= 0,
           "events": int(len(sp)), "with_pct": int(sp["pct"].notna().sum())}
    (OUT / "selection.json").write_text(json.dumps(sel, indent=2, default=float))
    for v, r in res.items():
        print(f"{v}: monthly mean {r['mean']:+.5f} t {r['t']:+.2f} (n {r['n']} months, {r['legs']} legs)")
    print(f"selected: {best}{' — mean ≤ 0, line stops' if sel['stop'] else ''}")


def stage_test():
    sel = json.loads((OUT / "selection.json").read_text())
    if sel["stop"]:
        raise SystemExit("selection stopped the line (selected variant mean ≤ 0); no holdout test")
    best = sel["selected"]
    sp = _with_pct(pd.read_parquet(SP_EVENTS))
    ho = _with_pct(pd.read_parquet(HO_EVENTS))

    h25 = test_variant(ho, best)
    h25["holds"] = bool(h25["mean"] > 0 and h25["p"] < 0.05)
    fam = [{"test": f"{v} on the holdout", **test_variant(ho, v)} for v in VARIANTS if v != best]
    fam.append({"test": f"{best}, holdout from 2024-01", **test_variant(ho[ho["date"] >= "2024-01-01"], best)})
    fam.append({"test": f"{best}, holdout at 20 bps per side", **test_variant(ho, best, cost=0.0020)})
    fam.append({"test": f"{best}, S&P 500 from 2024-06", **test_variant(sp[sp["date"] >= "2024-06-01"], best)})
    for x, a in zip(fam, holm([x["p"] for x in fam])):
        x["p_holm"] = a

    spy_idx = pd.read_parquet(SPY_OC).index
    res = {
        "selected": best, "selection": sel["sp500"],
        "events": {"sp500": int(len(sp)), "holdout": int(len(ho)),
                   "holdout_tickers": int(ho["ticker"].nunique())},
        "H25": h25, "secondary": fam,
        "sleeve": {"sp500": sleeve(sp, best, spy_idx), "holdout": sleeve(ho, best, spy_idx)},
        "by_year": {"sp500": by_year(sp, best), "holdout": by_year(ho, best)},
    }
    res["decision"] = ("H25 holds: build the dry shadow event book (no trading without the user's approval)"
                       if h25["holds"] else "H25 not supported: the FinBERT earnings-release line is closed")
    (OUT / "report.json").write_text(json.dumps(res, indent=2, default=float))
    write_report(res)
    print((OUT / "report.md").read_text())


def _row(name: str, r: Dict, extra: str = "") -> str:
    f = lambda x, s: "—" if x is None else format(x, s)  # noqa: E731
    return (f"| {name} | {r['n']} | {r['legs']} | {f(r['mean'], '+.4%')} | {f(r['se'], '.4%')} | "
            f"{f(r['t'], '+.2f')} | {f(r['p'], '.3f')} |{extra}")


def write_report(res: Dict):
    best = res["selected"]
    md = ["# Stage 15: FinBERT earnings-release event strategy", "",
          f"S&P 500 events {res['events']['sp500']:,}; holdout (S&P 400/600) events "
          f"{res['events']['holdout']:,} from {res['events']['holdout_tickers']} tickers. "
          "Per-leg net return = side × market-adjusted return − 20 bps; statistic = monthly mean per leg, NW 4 lags.", "",
          "## Selection on the S&P 500", "",
          "| Variant | Months | Legs | Mean | SE | t | p |", "|---|---|---|---|---|---|---|"]
    md += [_row(v + (" **(selected)**" if v == best else ""), r) for v, r in res["selection"].items()]
    h = res["H25"]
    md += ["", "## Primary (holdout)", "",
           "| Test | Months | Legs | Mean | SE | t | p (one-sided) | |", "|---|---|---|---|---|---|---|---|",
           _row(f"**H25** {best} on the holdout", h, f" {'**holds**' if h['holds'] else 'not supported'} |"),
           "", f"**Decision:** {res['decision']}", "",
           "## Secondary (Holm-adjusted)", "",
           "| Test | Months | Legs | Mean | SE | t | p | p (Holm) |", "|---|---|---|---|---|---|---|---|"]
    md += [_row(x["test"], x, f" {x['p_holm']:.3f} |") for x in res["secondary"]]
    md += ["", f"## Sleeve simulation ({best}; 2% of capital per leg, simple P&L)", "",
           "| Universe | Annual | Vol | Sharpe | Legs/yr | Mean gross | Max gross |", "|---|---|---|---|---|---|---|"]
    for u, s in res["sleeve"].items():
        md.append(f"| {u} | {s['annual']:+.2%} | {s['vol']:.2%} | {s['sharpe'] if s['sharpe'] is None else round(s['sharpe'], 2)} | "
                  f"{s['legs_per_year']:.0f} | {s['mean_gross']:.0%} | {s['max_gross']:.0%} |")
    md += ["", f"## By year ({best}, mean net per leg)", "", "| Year | S&P 500 legs | S&P 500 mean | Holdout legs | Holdout mean |",
           "|---|---|---|---|---|"]
    sp_y, ho_y = res["by_year"]["sp500"], res["by_year"]["holdout"]
    for y in sorted(set(sp_y) | set(ho_y), key=int):
        a, b = sp_y.get(y, {}), ho_y.get(y, {})
        md.append(f"| {y} | {a.get('legs', 0)} | {a['mean']:+.3%} | " if a else f"| {y} | 0 | — | ")
        md[-1] += f"{b.get('legs', 0)} | {b['mean']:+.3%} |" if b else "0 | — |"
    (OUT / "report.md").write_text("\n".join(md) + "\n")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=["filings", "text", "score", "prices", "events", "select", "test"])
    a = ap.parse_args()
    {"filings": stage_filings, "text": stage_text, "score": stage_score, "prices": stage_prices,
     "events": stage_events, "select": stage_select, "test": stage_test}[a.stage]()


if __name__ == "__main__":
    main()
