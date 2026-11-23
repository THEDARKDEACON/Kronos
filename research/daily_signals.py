"""
Daily Kronos signals for stage 7 (research/PREREGISTRATION.md).

Usage (resumable; outputs under $KRONOS_STATE_DIR/experiments/daily/):
  python -m research.daily_signals generate [--limit N] [--dates 2024-06-03,2024-06-10]
  python -m research.daily_signals validate   # Monday Score5 vs the saved weekly signals

The production KronosAlphaGenerator is used unchanged, so Score5 is exactly the
frozen signal. Its predictor's predict_batch is wrapped to also record each
sampled path's day-1 close, giving Score1 from the same samples at no extra cost.
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path
from typing import Dict, List

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))

from config.paths import EXPERIMENTS_DIR  # noqa: E402
from research.macro_control import universe  # noqa: E402

OUT = EXPERIMENTS_DIR / "daily"
SIG_DIR = OUT / "signals"
OOS_DIR = EXPERIMENTS_DIR / "kronos_oos" / "kronos_eval"
START, END = "2024-06-03", "2026-11-13"
LOOKBACK, HORIZON, N_SAMPLES, BATCH = 400, 5, 10, 64


def load_prices() -> Dict[str, pd.DataFrame]:
    p = pd.read_parquet(OOS_DIR / "prices.parquet")
    p["timestamps"] = pd.to_datetime(p["timestamps"]).dt.tz_localize(None)
    return {t: g.drop(columns="ticker").sort_values("timestamps").reset_index(drop=True)
            for t, g in p.groupby("ticker")}


def sessions(data: Dict[str, pd.DataFrame]) -> List[pd.Timestamp]:
    days = pd.DatetimeIndex(sorted(set().union(*(set(df["timestamps"]) for df in data.values()))))
    return [d for d in days if pd.Timestamp(START) <= d <= pd.Timestamp(END)]


class _Recorder:
    """Wraps predictor.predict_batch and keeps every returned path, in call order."""

    def __init__(self, predictor):
        self.inner = predictor.predict_batch
        self.paths: List[pd.DataFrame] = []

    def __call__(self, *args, **kwargs):
        out = self.inner(*args, **kwargs)
        self.paths.extend(out)
        return out


def generate_day(gen, data: Dict[str, pd.DataFrame], d: pd.Timestamp) -> pd.DataFrame:
    cut = {}
    for t in universe(d):
        df = data.get(t)
        if df is None:
            continue
        df = df[df["timestamps"] <= d]
        if len(df) >= LOOKBACK:
            cut[t] = df.iloc[-LOOKBACK:].reset_index(drop=True)
    rec = _Recorder(gen.predictor)
    gen.predictor.predict_batch = rec
    try:
        sig = gen.generate_signals(cut, lookback=LOOKBACK, pred_len=HORIZON, as_of_date=d.strftime("%Y-%m-%d"))
    finally:
        gen.predictor.predict_batch = rec.inner
    tickers = list(cut)  # generate_signals keeps input order for valid tickers (all have >= 360 rows)
    n = len(tickers)
    if len(rec.paths) != n * N_SAMPLES:
        raise RuntimeError(f"{d.date()}: recorded {len(rec.paths)} paths, expected {n * N_SAMPLES}")
    day1 = np.array([[rec.paths[s * n + i]["close"].iloc[0] for s in range(N_SAMPLES)] for i in range(n)])
    last = np.array([cut[t]["close"].iloc[-1] for t in tickers])
    r1 = (day1 - last[:, None]) / last[:, None]
    mean1, std1 = r1.mean(axis=1), r1.std(axis=1)
    one = pd.DataFrame({"Predicted_Return1": mean1, "Pred_Std1": std1,
                        "Score1": mean1 / np.where(std1 > 1e-8, std1, 1e-4)}, index=tickers)
    out = sig.rename(columns={"Predicted_Return": "Predicted_Return5", "Pred_Std": "Pred_Std5", "Score": "Score5"})
    return out.join(one, how="inner")


def stage_generate(limit: int | None, only: List[str] | None):
    from strategy.kronos_alpha import KronosAlphaGenerator
    data = load_prices()
    days = sessions(data)
    if only:
        days = [pd.Timestamp(x) for x in only]
    SIG_DIR.mkdir(parents=True, exist_ok=True)
    todo = [d for d in days if not (SIG_DIR / f"{d.date()}.parquet").exists()]
    if limit:
        todo = todo[:limit]
    print(f"{len(days) - len(todo)} done, {len(todo)} to generate", flush=True)
    gen = KronosAlphaGenerator(model_size="small", sample_count=N_SAMPLES, temperature=1.0, top_p=0.9)
    gen.batch_size = BATCH
    t0 = time.time()
    for k, d in enumerate(todo):
        generate_day(gen, data, d).to_parquet(SIG_DIR / f"{d.date()}.parquet")
        rate = (time.time() - t0) / (k + 1)
        print(f"{d.date()} done ({rate:.0f}s/day, ~{rate * (len(todo) - k - 1) / 3600:.1f} h left)", flush=True)


def stage_validate():
    rows = []
    for f in sorted(SIG_DIR.glob("*.parquet")):
        w = OOS_DIR / "signals" / f.name
        if not w.exists():
            continue
        a, b = pd.read_parquet(f), pd.read_parquet(w)
        j = a[["Score5"]].join(b[["Score"]], how="inner")
        rows.append({"date": f.stem, "n": len(j), "max_abs_diff": float((j["Score5"] - j["Score"]).abs().max()),
                     "corr": float(j["Score5"].corr(j["Score"]))})
    print(pd.DataFrame(rows).to_string(index=False) if rows else "no overlapping Mondays yet")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=["generate", "validate"])
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--dates", default=None, help="comma-separated dates (testing)")
    a = ap.parse_args()
    if a.stage == "generate":
        stage_generate(a.limit, a.dates.split(",") if a.dates else None)
    else:
        stage_validate()


if __name__ == "__main__":
    main()
