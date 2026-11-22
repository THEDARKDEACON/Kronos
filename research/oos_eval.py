"""Out-of-sample evaluation of Kronos signals and the frozen blend vs baselines.

Usage:
  python -m research.oos_eval prices   [--start 2024-06-03 --end 2026-11-09]
  python -m research.oos_eval signals  (GPU recommended; ~2.5 min/date on an RTX 3050)
  python -m research.oos_eval eval

Stages (resumable):
  prices   one yfinance download for the union of PIT S&P 500 members
  signals  weekly Kronos signals, one parquet per date
  eval     IC / deciles / excess returns vs momentum, reversal, low-vol

Universe: full PIT S&P 500 snapshot on or before each date (no fundamentals
filter, which would use today's fundamentals; no alphabetical truncation).
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))

from config.paths import EXPERIMENTS_DIR  # noqa: E402

WORK = EXPERIMENTS_DIR / "kronos_oos" / "kronos_eval"
PRICES = WORK / "prices.parquet"
SIG_DIR = WORK / "signals"
HORIZON = 5
LOOKBACK = 400


def rebalance_dates(start: str, end: str) -> list[pd.Timestamp]:
    return list(pd.date_range(start, end, freq="W-MON"))


def universe(d: pd.Timestamp) -> list[str]:
    from data.ingestion import get_universe
    u = get_universe(as_of_date=d.strftime("%Y-%m-%d"))
    return sorted({t.replace(".", "-") for t in u["Ticker"]})


def stage_prices(dates):
    import yfinance as yf
    tickers = sorted(set().union(*(universe(d) for d in dates)))
    print(f"{len(tickers)} tickers across {len(dates)} dates")
    start = (dates[0] - pd.offsets.BDay(LOOKBACK + 60)).strftime("%Y-%m-%d")
    raw = yf.download(tickers, start=start, auto_adjust=True, progress=False,
                      group_by="ticker", threads=True)
    frames = []
    for t in tickers:
        if t not in raw.columns.get_level_values(0):
            continue
        df = raw[t].dropna(subset=["Close"])
        if df.empty:
            continue
        df = df.rename(columns=str.lower).reset_index().rename(columns={"Date": "timestamps"})
        df["ticker"] = t
        frames.append(df[["ticker", "timestamps", "open", "high", "low", "close", "volume"]])
    out = pd.concat(frames, ignore_index=True)
    WORK.mkdir(parents=True, exist_ok=True)
    out.to_parquet(PRICES, index=False)
    print(f"saved {out['ticker'].nunique()} tickers, {len(out)} rows -> {PRICES}")


def load_prices() -> dict[str, pd.DataFrame]:
    p = pd.read_parquet(PRICES)
    p["timestamps"] = pd.to_datetime(p["timestamps"]).dt.tz_localize(None)
    return {t: g.drop(columns="ticker").sort_values("timestamps").reset_index(drop=True)
            for t, g in p.groupby("ticker")}


def stage_signals(dates, model_size: str, batch_size: int):
    from strategy.kronos_alpha import KronosAlphaGenerator
    data = load_prices()
    gen = KronosAlphaGenerator(model_size=model_size)
    gen.batch_size = batch_size
    SIG_DIR.mkdir(parents=True, exist_ok=True)
    for d in dates:
        out = SIG_DIR / f"{d.date()}.parquet"
        if out.exists():
            continue
        members = universe(d)
        cut = {}
        for t in members:
            df = data.get(t)
            if df is None:
                continue
            df = df[df["timestamps"] <= d]
            if len(df) >= LOOKBACK:
                cut[t] = df.iloc[-LOOKBACK:].reset_index(drop=True)
        t0 = time.time()
        sig = gen.generate_signals(cut, lookback=LOOKBACK, pred_len=HORIZON,
                                   as_of_date=d.strftime("%Y-%m-%d"))
        sig.to_parquet(out)
        print(f"{d.date()}  {len(sig):3d} names  {time.time() - t0:5.1f}s", flush=True)


def stage_eval(dates, out_dir: Path):
    from research.evaluate import (bootstrap_ci, decile_spreads, ic_series,
                                   ic_summary, signal_turnover)
    from signals.baselines import compute_all_baselines
    data = load_prices()

    cand, base, fwd = {}, {}, {}
    for d in dates:
        f = SIG_DIR / f"{d.date()}.parquet"
        if not f.exists():
            continue
        sig = pd.read_parquet(f)
        members = universe(d)
        cut = {t: data[t][data[t]["timestamps"] <= d] for t in members if t in data}
        # Forward return from last close <= d to HORIZON trading rows later.
        r = {}
        for t, df in cut.items():
            full = data[t]
            i = len(df) - 1
            if i < 0 or i + HORIZON >= len(full):
                continue
            r[t] = full["close"].iloc[i + HORIZON] / full["close"].iloc[i] - 1
        if len(r) < 50:
            continue
        fwd[d] = pd.Series(r)
        cand.setdefault("kronos_pred_return", {})[d] = sig["Predicted_Return"]
        cand.setdefault("kronos_score", {})[d] = sig["Score"]
        cand.setdefault("kronos_low_uncertainty", {})[d] = -sig["Pred_Std"]
        from signals.blend import kronos_momentum_blend
        bl = kronos_momentum_blend(sig, cut, as_of_date=d.strftime("%Y-%m-%d"), horizon_days=HORIZON)
        cand.setdefault("frozen_blend", {})[d] = bl["Score"]
        b = compute_all_baselines(cut, as_of=d.strftime("%Y-%m-%d"))
        for col in b.columns:
            base.setdefault(col, {})[d] = b[col]

    ret_panel = pd.DataFrame(fwd).T.sort_index()
    panels = {k: pd.DataFrame(v).T.sort_index() for k, v in {**cand, **base}.items()}
    ppy = 252 / HORIZON

    report = {"period": [str(ret_panel.index[0].date()), str(ret_panel.index[-1].date())],
              "n_dates": len(ret_panel), "horizon_days": HORIZON,
              "avg_names": float(ret_panel.notna().sum(axis=1).mean()), "signals": {}}
    for name, sp in panels.items():
        sp = sp.reindex(index=ret_panel.index, columns=ret_panel.columns)
        ics = ic_series(sp, ret_panel)
        s = ic_summary(ics)
        s["bootstrap_ci_95"] = list(bootstrap_ci(ics))
        dec = decile_spreads(sp, ret_panel)
        s["decile_long_short_per_period"] = dec["long_short"]
        s["decile_monotonicity"] = dec["monotonicity"]
        s["top40_turnover"] = signal_turnover(sp)
        # Top quintile minus equal-weight universe: excess, not beta.
        ex = []
        for d in ret_panel.index:
            sc = sp.loc[d].dropna()
            rr = ret_panel.loc[d].reindex(sc.index).dropna()
            sc = sc.reindex(rr.index)
            if len(sc) < 50:
                continue
            top = sc.nlargest(len(sc) // 5).index
            ex.append(rr.loc[top].mean() - rr.mean())
        ex = pd.Series(ex)
        s["top_quintile_excess_ann"] = float(ex.mean() * ppy)
        s["top_quintile_excess_sharpe"] = float(ex.mean() / ex.std() * np.sqrt(ppy)) if ex.std() > 0 else 0.0
        report["signals"][name] = s

    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "kronos_oos_eval.json").write_text(json.dumps(report, indent=2, default=str))
    rows = []
    for name, s in report["signals"].items():
        rows.append(f"| {name} | {s['mean']:+.4f} | {s['t_stat']:+.2f} | "
                    f"[{s['bootstrap_ci_95'][0]:+.4f}, {s['bootstrap_ci_95'][1]:+.4f}] | "
                    f"{s['hit_rate']:.0%} | {s['decile_monotonicity']:+.2f} | "
                    f"{s['top_quintile_excess_ann']:+.2%} | {s['top_quintile_excess_sharpe']:+.2f} | "
                    f"{s['top40_turnover']:.0%} |")
    md = [f"# Kronos out-of-sample evaluation",
          f"Period {report['period'][0]} to {report['period'][1]}, {report['n_dates']} weekly dates, "
          f"~{report['avg_names']:.0f} names, {HORIZON}-day forward returns, gross of costs.", "",
          "| Signal | Mean IC | t | 95% CI | Hit | Decile mono | Top-quintile excess (ann.) | Excess Sharpe | Top-40 turnover |",
          "|---|---|---|---|---|---|---|---|---|", *rows]
    (out_dir / "kronos_oos_eval.md").write_text("\n".join(md) + "\n")
    print("\n".join(md))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=["prices", "signals", "eval"])
    ap.add_argument("--start", default="2024-06-03")
    ap.add_argument("--end", default="2026-11-09")
    ap.add_argument("--limit-dates", type=int, default=None)
    ap.add_argument("--model-size", default="small")
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--out", default=str(EXPERIMENTS_DIR))
    a = ap.parse_args()
    dates = rebalance_dates(a.start, a.end)
    if a.limit_dates:
        dates = dates[: a.limit_dates]
    {"prices": lambda: stage_prices(dates),
     "signals": lambda: stage_signals(dates, a.model_size, a.batch_size),
     "eval": lambda: stage_eval(dates, Path(a.out))}[a.stage]()


if __name__ == "__main__":
    main()
