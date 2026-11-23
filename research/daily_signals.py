"""
Daily Kronos signals for stage 7 (research/PREREGISTRATION.md).

Usage (resumable; outputs under $KRONOS_STATE_DIR/experiments/daily/):
  python -m research.daily_signals generate [--limit N] [--dates 2024-06-03,2024-06-10]
  python -m research.daily_signals validate   # Monday Score5 vs the saved weekly signals
  python -m research.daily_signals test       # H10, H11 and the secondary family -> report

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


def stage_test():
    import json
    from research.macro_control import _momentum, _p, holm
    from research.stages_4_6 import nw_mean

    p = pd.read_parquet(OOS_DIR / "prices.parquet")
    p["timestamps"] = pd.to_datetime(p["timestamps"]).dt.tz_localize(None)
    px = p.pivot_table(index="timestamps", columns="ticker", values="close").sort_index()
    idx = px.index
    days = [pd.Timestamp(f.stem) for f in sorted(SIG_DIR.glob("*.parquet"))]

    rows, books = [], []
    for d in days:
        i = idx.get_indexer([d])[0]
        if i < 252 or i + 5 >= len(idx):
            continue
        sig = pd.read_parquet(SIG_DIR / f"{d.date()}.parquet")
        names = [t for t in universe(d) if t in sig.index and t in px.columns]
        mom = _momentum(px, names, i)
        both = pd.concat([sig.loc[names, "Score5"].rename("k"), mom.rename("m")], axis=1).dropna()
        blend = both["k"].rank(pct=True) + both["m"].rank(pct=True)
        r1 = (px.iloc[i + 1][names] / px.iloc[i][names] - 1).dropna()
        r5 = (px.iloc[i + 5][names] / px.iloc[i][names] - 1).dropna()

        def ic(sc, r):
            x = pd.concat([sc.rename("s"), r.rename("r")], axis=1).dropna()
            return x["s"].corr(x["r"], method="spearman") if len(x) >= 50 else np.nan

        rows.append({"date": d, "blend_r1": ic(blend, r1), "score5_r1": ic(sig["Score5"], r1),
                     "score1_r1": ic(sig["Score1"], r1), "score1_r5": ic(sig["Score1"], r5)})
        top = list(blend.reindex(r1.index).dropna().nlargest(int(blend.reindex(r1.index).notna().sum()) // 5).index)
        books.append({"date": d, "top": top, "r1": r1})
    ic_df = pd.DataFrame(rows).set_index("date")

    def scheme(hold: int, cost: float) -> pd.Series:
        series = []
        for start in range(hold):
            held, prev_w, out = None, {}, []
            for k, b in enumerate(books):
                c = 0.0
                if held is None or (k - start) % hold == 0:
                    held = b["top"]
                    new_w = {t: 1 / len(held) for t in held}
                    c = cost * sum(abs(new_w.get(t, 0) - prev_w.get(t, 0)) for t in set(new_w) | set(prev_w))
                    prev_w = new_w
                alive = [t for t in held if t in b["r1"].index]
                out.append((b["r1"].reindex(alive).mean() - b["r1"].mean()) - c if alive else np.nan)
            series.append(pd.Series(out, index=[b["date"] for b in books]))
        return pd.concat(series, axis=1).mean(axis=1)

    res = {"sessions": len(books)}
    comp = {}
    for cost in (0.0005, 0.0010):
        daily, every20 = scheme(1, cost), scheme(20, cost)
        diff = nw_mean(daily - every20, lags=5)
        diff["p"] = _p(diff["t"], "greater")
        comp[f"{int(cost * 1e4)}bps"] = {"daily_ann": float(daily.mean() * 252), "every20_ann": float(every20.mean() * 252),
                                         **{f"diff_{k}": v for k, v in diff.items()}}
    h10 = comp["5bps"]
    res["H10"] = {"n": h10["diff_n"], "mean": h10["diff_mean"], "se": h10["diff_se"], "t": h10["diff_t"],
                  "p": h10["diff_p"], "holds": h10["diff_mean"] > 0 and h10["diff_p"] < 0.05}
    h11 = nw_mean(ic_df["score1_r1"], lags=5); h11["p"] = _p(h11["t"], "greater")
    h11["holds"] = h11["mean"] > 0 and h11["p"] < 0.05
    res["H11"] = h11
    res["net_excess"] = comp
    fam = []
    c10 = comp["10bps"]
    fam.append({"test": "H10 at 10 bps (daily − 4-week)", "n": c10["diff_n"], "mean": c10["diff_mean"],
                "se": c10["diff_se"], "t": c10["diff_t"], "p": _p(c10["diff_t"], "two")})
    for name, col in [("Daily blend IC vs next session", "blend_r1"), ("Score5 IC vs next session", "score5_r1"),
                      ("Score1 IC vs 5 sessions", "score1_r5")]:
        r = nw_mean(ic_df[col], lags=5); r["p"] = _p(r["t"], "two"); fam.append({"test": name, **r})
    for f, a in zip(fam, holm([f["p"] for f in fam])):
        f["p_holm"] = a
    res["secondary"] = fam
    if res["H10"]["holds"]:
        res["decision"] = "switch the frozen spec to daily rebalancing"
    elif h11["holds"]:
        res["decision"] = "next-day Kronos signal is real but not worth daily trading costs here; keep the 4-week refresh"
    else:
        res["decision"] = "keep the 4-week refresh; no evidence for daily rebalancing or a next-day Kronos signal"

    def fmt(x, f):
        return format(x, f) if x is not None else "n/a"

    md = ["# Stage 7: daily rebalancing", "", f"{len(books)} sessions with daily signals.", "",
          "| Test | n | Mean | SE | t | p (one-sided) | Holds |", "|---|---|---|---|---|---|---|",
          f"| **H10** daily − 4-week net excess per session, 5 bps | {res['H10']['n']} | {fmt(res['H10']['mean'], '+.5f')} | "
          f"{fmt(res['H10']['se'], '.5f')} | {fmt(res['H10']['t'], '+.2f')} | {fmt(res['H10']['p'], '.3f')} | {'**yes**' if res['H10']['holds'] else 'no'} |",
          f"| **H11** Score1 IC vs next session | {h11['n']} | {fmt(h11['mean'], '+.4f')} | {fmt(h11['se'], '.4f')} | "
          f"{fmt(h11['t'], '+.2f')} | {fmt(h11['p'], '.3f')} | {'**yes**' if h11['holds'] else 'no'} |", "",
          "Net excess over the equal-weight universe, annualized:", "",
          "| Cost per side | Daily rebalance | 4-week refresh |", "|---|---|---|"]
    md += [f"| {k} | {v['daily_ann']:+.2%} | {v['every20_ann']:+.2%} |" for k, v in comp.items()]
    md += ["", f"**Decision:** {res['decision']}", "", "Secondary (Holm-adjusted):", "",
           "| Test | n | Mean | SE | t | p | p (Holm) |", "|---|---|---|---|---|---|---|"]
    md += [f"| {f['test']} | {f['n']} | {fmt(f['mean'], '+.5f')} | {fmt(f['se'], '.5f')} | {fmt(f['t'], '+.2f')} | "
           f"{f['p']:.3f} | {f['p_holm']:.3f} |" for f in fam]
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "stage7.json").write_text(json.dumps(res, indent=2, default=str))
    (OUT / "stage7.md").write_text("\n".join(md) + "\n")
    print("\n".join(md))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=["generate", "validate", "test"])
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--dates", default=None, help="comma-separated dates (testing)")
    a = ap.parse_args()
    if a.stage == "generate":
        stage_generate(a.limit, a.dates.split(",") if a.dates else None)
    elif a.stage == "validate":
        stage_validate()
    else:
        stage_test()


if __name__ == "__main__":
    main()
