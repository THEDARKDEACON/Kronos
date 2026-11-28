"""
Frozen 50/50 blend vs actual S&P (SPY), with equal- and cap-weighted books.

Exploratory — does not modify FROZEN_SPEC.

Usage:
  python -m research.spy_cap_eval caps   # download/cache SPY + approx market caps
  python -m research.spy_cap_eval test   # excess vs SPY at weekly / 4-week, 5/10 bps
"""

from __future__ import annotations

import argparse
import json
import sys
import warnings
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))

from config.paths import EXPERIMENTS_DIR  # noqa: E402
from research.macro_control import _momentum, mondays, universe  # noqa: E402
from research.stages_4_6 import nw_mean  # noqa: E402

OUT = EXPERIMENTS_DIR / "spy_cap_eval"
OOS_DIR = EXPERIMENTS_DIR / "kronos_oos" / "kronos_eval"
MC = EXPERIMENTS_DIR / "macro_control"
OOS_START, OOS_END = "2024-06-03", "2026-11-09"


def _closes() -> pd.DataFrame:
    long = pd.read_parquet(MC / "closes_long.parquet")
    p = pd.read_parquet(OOS_DIR / "prices.parquet")
    p["timestamps"] = pd.to_datetime(p["timestamps"]).dt.tz_localize(None)
    oos = p.pivot_table(index="timestamps", columns="ticker", values="close")
    return oos.combine_first(long).sort_index()


def _spy() -> pd.Series:
    path = OUT / "spy_close.parquet"
    if path.exists():
        s = pd.read_parquet(path)["close"]
        s.index = pd.to_datetime(s.index).tz_localize(None)
        return s.sort_index()
    import yfinance as yf

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        raw = yf.download("SPY", start="2022-01-01", end="2026-11-21", auto_adjust=True, progress=False)
    if isinstance(raw.columns, pd.MultiIndex):
        raw.columns = [c[0] for c in raw.columns]
    s = raw["Close"].rename("close")
    s.index = pd.to_datetime(s.index).tz_localize(None)
    OUT.mkdir(parents=True, exist_ok=True)
    s.to_frame().to_parquet(path)
    return s


def _fetch_shares(ticker: str) -> Optional[pd.Series]:
    import yfinance as yf

    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            sh = yf.Ticker(ticker).get_shares_full(start="2022-01-01")
        if sh is None or len(sh) == 0:
            return None
        s = sh.copy()
        s.index = pd.to_datetime(s.index).tz_localize(None)
        s = s[~s.index.duplicated(keep="last")].sort_index().astype(float)
        return s
    except Exception:
        return None


def stage_caps(max_workers: int = 12):
    """Cache SPY and a shares panel; market cap ≈ shares_ffill × price."""
    OUT.mkdir(parents=True, exist_ok=True)
    px = _closes()
    spy = _spy()
    print(f"SPY bars={len(spy)} {spy.index.min().date()}..{spy.index.max().date()}", flush=True)

    tickers = sorted(set(px.columns) | {t for d in mondays(OOS_START, OOS_END) for t in universe(d)})
    print(f"fetching shares for {len(tickers)} tickers", flush=True)
    shares_path = OUT / "shares.parquet"
    existing = pd.read_parquet(shares_path) if shares_path.exists() else pd.DataFrame()
    have = set(existing.columns) if not existing.empty else set()
    todo = [t for t in tickers if t not in have]
    rows = {}
    if not existing.empty:
        for c in existing.columns:
            rows[c] = existing[c]

    done = 0
    with ThreadPoolExecutor(max_workers=max_workers) as ex:
        futs = {ex.submit(_fetch_shares, t): t for t in todo}
        for fut in as_completed(futs):
            t = futs[fut]
            done += 1
            s = fut.result()
            if s is not None and len(s):
                rows[t] = s
            if done % 50 == 0 or done == len(todo):
                print(f"  shares {done}/{len(todo)} ({len(rows)} ok)", flush=True)

    # Align on a clean union index (some share series have duplicate stamps)
    clean = {}
    for t, s in rows.items():
        s = s.copy()
        s.index = pd.to_datetime(s.index).tz_localize(None)
        s = s[~s.index.duplicated(keep="last")].sort_index().astype(float)
        clean[t] = s
    shares = pd.DataFrame(clean).sort_index()
    shares.to_parquet(shares_path)
    # Broad daily market-cap panel on price index
    sh = shares.reindex(px.index.union(shares.index)).sort_index().ffill()
    sh = sh.reindex(px.index).ffill()
    mcap = sh * px
    mcap.to_parquet(OUT / "mcap.parquet")
    print(f"saved mcap {mcap.shape}, non-null dens={mcap.notna().mean().mean():.2%}", flush=True)


def _blend_score(d: pd.Timestamp, px: pd.DataFrame, i: int) -> pd.Series:
    sig_f = OOS_DIR / "signals" / f"{d.date()}.parquet"
    if not sig_f.exists():
        return pd.Series(dtype=float)
    names = [t for t in universe(d) if t in px.columns]
    kron = pd.read_parquet(sig_f)["Score"].reindex(names)
    mom = _momentum(px, names, i)
    bl = pd.concat([kron.rename("k"), mom.rename("m")], axis=1).dropna()
    if len(bl) < 50:
        return pd.Series(dtype=float)
    return bl["k"].rank(pct=True) + bl["m"].rank(pct=True)


def _port_return(weights: pd.Series, rets: pd.Series) -> float:
    w = weights.reindex(rets.index).dropna()
    r = rets.reindex(w.index).dropna()
    w = w.reindex(r.index)
    if w.empty or w.sum() <= 0:
        return float("nan")
    w = w / w.sum()
    return float((w * r).sum())


def _scheme_vs_spy(
    books: List[Dict],
    spy_fwd: pd.Series,
    hold: int,
    cost: float,
    weight_key: str,
) -> Dict:
    """Staggered hold; strategy return and excess vs SPY over the same forward window."""
    series_s, series_x = [], []
    for start in range(hold):
        held_w, prev_w, out_s, out_x = None, {}, [], []
        for k, b in enumerate(books):
            c = 0.0
            if held_w is None or (k - start) % hold == 0:
                held_w = b[weight_key]
                new_w = held_w.to_dict()
                c = cost * sum(abs(new_w.get(t, 0) - prev_w.get(t, 0)) for t in set(new_w) | set(prev_w))
                prev_w = new_w
            r = b["fwd"]
            sr = _port_return(held_w, r) - c
            sp = float(spy_fwd.get(b["date"], np.nan))
            out_s.append(sr)
            out_x.append(sr - sp if np.isfinite(sr) and np.isfinite(sp) else np.nan)
        idx = [b["date"] for b in books]
        series_s.append(pd.Series(out_s, index=idx))
        series_x.append(pd.Series(out_x, index=idx))
    s = pd.concat(series_s, axis=1).mean(axis=1)
    x = pd.concat(series_x, axis=1).mean(axis=1)
    # weekly periods → *52
    return {
        "strat_ann": float(s.mean() * 52),
        "spy_ann": float(spy_fwd.reindex(s.index).mean() * 52),
        "excess_ann": float(x.mean() * 52),
        "excess_t": nw_mean(x.dropna())["t"],
        "n": int(x.notna().sum()),
        "hit": float((x > 0).mean()) if x.notna().any() else None,
    }


def stage_test():
    mcap_path = OUT / "mcap.parquet"
    if not mcap_path.exists():
        raise SystemExit("missing mcap.parquet — run: python -m research.spy_cap_eval caps")
    px = _closes()
    spy = _spy()
    mcap = pd.read_parquet(mcap_path)
    mcap.index = pd.to_datetime(mcap.index).tz_localize(None)
    idx = px.index
    books = []
    for d in mondays(OOS_START, OOS_END):
        i = idx.searchsorted(d, side="right") - 1
        if i < 252 or i + 5 >= len(idx):
            continue
        score = _blend_score(d, px, i)
        if score.empty:
            continue
        # 5-session forward returns (aligned with stage 5)
        fwd = (px.iloc[i + 5] / px.iloc[i] - 1).reindex(score.index).dropna()
        score = score.reindex(fwd.index).dropna()
        fwd = fwd.reindex(score.index)
        if len(score) < 50:
            continue
        # SPY over same calendar span
        spy_i = spy.index.searchsorted(idx[i], side="right") - 1
        spy_j = spy.index.searchsorted(idx[i + 5], side="right") - 1
        if spy_i < 0 or spy_j <= spy_i or spy_j >= len(spy):
            continue
        spy_ret = float(spy.iloc[spy_j] / spy.iloc[spy_i] - 1)

        top = score.nlargest(len(score) // 5).index
        ew = pd.Series(1.0 / len(top), index=top)
        caps = mcap.iloc[i].reindex(top).astype(float)
        if caps.notna().sum() < max(5, len(top) // 4):
            # fallback: skip cap book this week
            cw = pd.Series(dtype=float)
        else:
            caps = caps.fillna(caps.median())
            cw = caps / caps.sum()

        # Full-universe cap-weight (S&P-like basket of our PIT names)
        uni_caps = mcap.iloc[i].reindex(score.index).astype(float).dropna()
        uni_fwd = fwd.reindex(uni_caps.index).dropna()
        uni_caps = uni_caps.reindex(uni_fwd.index)
        uni_w = uni_caps / uni_caps.sum() if uni_caps.sum() > 0 else pd.Series(dtype=float)

        books.append(
            {
                "date": d,
                "fwd": fwd,
                "w_ew": ew,
                "w_cw": cw,
                "w_uni_cw": uni_w,
                "spy_fwd": spy_ret,
                "uni_cw_ret": _port_return(uni_w, uni_fwd) if len(uni_w) else np.nan,
            }
        )

    spy_fwd = pd.Series({b["date"]: b["spy_fwd"] for b in books})
    uni_cw = pd.Series({b["date"]: b["uni_cw_ret"] for b in books})

    res: Dict = {
        "window": [OOS_START, OOS_END],
        "n_weeks": len(books),
        "spy_ann_gross": float(spy_fwd.mean() * 52),
        "pit_cap_universe_ann_gross": float(uni_cw.mean() * 52),
        "pit_cap_minus_spy_ann": float((uni_cw - spy_fwd).mean() * 52),
        "schemes": {},
    }

    for cost in (0.0005, 0.0010):
        key = f"{int(cost * 1e4)}bps"
        res["schemes"][key] = {}
        for hold, label in ((1, "weekly"), (4, "every_4_weeks")):
            # only weeks with cap weights
            books_cw = [b for b in books if len(b["w_cw"])]
            res["schemes"][key][f"ew_top_vs_spy_{label}"] = _scheme_vs_spy(
                books, spy_fwd, hold, cost, "w_ew"
            )
            res["schemes"][key][f"cap_top_vs_spy_{label}"] = _scheme_vs_spy(
                books_cw, spy_fwd.reindex([b["date"] for b in books_cw]), hold, cost, "w_cw"
            )

    # Also EW-universe excess (old metric) for reference on same books
    old = {}
    for cost in (0.0005, 0.0010):
        key = f"{int(cost * 1e4)}bps"
        old[key] = {}
        for hold, label in ((1, "weekly"), (4, "every_4_weeks")):
            series = []
            for start in range(hold):
                held, prev_w, out = None, {}, []
                for k, b in enumerate(books):
                    c = 0.0
                    if held is None or (k - start) % hold == 0:
                        held = list(b["w_ew"].index)
                        new_w = {t: 1 / len(held) for t in held}
                        c = cost * sum(
                            abs(new_w.get(t, 0) - prev_w.get(t, 0)) for t in set(new_w) | set(prev_w)
                        )
                        prev_w = new_w
                    r = b["fwd"]
                    alive = [t for t in held if t in r.index]
                    out.append((r.reindex(alive).mean() - r.mean()) - c if alive else np.nan)
                series.append(pd.Series(out, index=[b["date"] for b in books]))
            net = pd.concat(series, axis=1).mean(axis=1)
            old[key][label] = float(net.mean() * 52)
    res["ew_universe_excess_ann"] = old  # previous definition

    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "report.json").write_text(json.dumps(res, indent=2, default=str))
    _write_md(res)
    print((OUT / "report.md").read_text())


def _pct(x):
    return "n/a" if x is None or (isinstance(x, float) and not np.isfinite(x)) else f"{x:+.2%}"


def _fmt(x, f):
    return "n/a" if x is None or (isinstance(x, float) and not np.isfinite(x)) else format(x, f)


def _write_md(res: Dict):
    md = [
        "# Frozen 50/50 vs actual S&P (SPY) — equal- vs cap-weighted books",
        "",
        f"Window {res['window'][0]} .. {res['window'][1]}, {res['n_weeks']} weeks.",
        "Signal: frozen 50/50 percentile ranks of Kronos Score + 12-1 momentum (unchanged).",
        "Benchmark: **SPY** total return over the same 5-session forward windows.",
        "Cap weights: shares outstanding (yfinance, ffilled) × price on the signal date.",
        "",
        f"SPY alone (gross, same windows): **{_pct(res['spy_ann_gross'])}** p.a.",
        f"PIT universe cap-weighted basket vs SPY: **{_pct(res['pit_cap_minus_spy_ann'])}** p.a. "
        f"(universe basket {_pct(res['pit_cap_universe_ann_gross'])}).",
        "",
        "## Excess vs SPY (strategy − SPY), net of costs",
        "",
    ]
    for cost in ("5bps", "10bps"):
        md += [f"### {cost} per side", "",
               "| Book | Weekly rebalance | Every 4 weeks |",
               "|---|---|---|"]
        s = res["schemes"][cost]
        for book, prefix in (("Equal-weight top quintile", "ew_top_vs_spy"),
                             ("Cap-weighted top quintile", "cap_top_vs_spy")):
            w, m = s[f"{prefix}_weekly"], s[f"{prefix}_every_4_weeks"]
            md.append(
                f"| {book} | {_pct(w['excess_ann'])} (strat {_pct(w['strat_ann'])}, "
                f"t={_fmt(w['excess_t'], '+.2f')}) | "
                f"{_pct(m['excess_ann'])} (strat {_pct(m['strat_ann'])}, "
                f"t={_fmt(m['excess_t'], '+.2f')}) |"
            )
        md.append("")

    md += [
        "## Reference: old metric (top EW quintile − EW universe)",
        "",
        "| Cost | Weekly | Every 4 weeks |",
        "|---|---|---|",
    ]
    for cost, vals in res["ew_universe_excess_ann"].items():
        md.append(f"| {cost} | {_pct(vals['weekly'])} | {_pct(vals['every_4_weeks'])} |")
    md += [
        "",
        "**Read:** positive excess vs SPY means the long book beat the actual S&P ETF on these windows.",
        "Cap-weighted top quintile is closer to how a real S&P-tilt portfolio would be sized;",
        "equal-weight top quintile matches the prior research construction.",
        "",
    ]
    (OUT / "report.md").write_text("\n".join(md) + "\n")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=["caps", "test"])
    a = ap.parse_args()
    if a.stage == "caps":
        stage_caps()
    else:
        stage_test()


if __name__ == "__main__":
    main()
