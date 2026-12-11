"""
Stage 14 (pre-registered, research/PREREGISTRATION.md): Kronos-base (B) and fine-tuned
Kronos-small (F) against the frozen Kronos-small (S), inside the frozen blend.

  python -m research.stage14 signals ARM UNIVERSE   # ARM in S/B/F, UNIVERSE in sp500/holdout (GPU, HPC)
  python -m research.stage14 test                    # H23, H24 and secondary

Signals: $KRONOS_STATE_DIR/experiments/stage14/signals/<ARM>/<UNIVERSE>/<date>.parquet
"""

from __future__ import annotations

import copy
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))

from config.paths import EXPERIMENTS_DIR  # noqa: E402
from research import winrate as wr  # noqa: E402
from research.kronos_finetune import CKPT  # noqa: E402

OUT = EXPERIMENTS_DIR / "stage14"
SIG = OUT / "signals"
ARMS = {"S": ("small", None), "B": ("base", None), "F": ("small", CKPT / "best")}
LOOKBACK, HORIZON = 400, 5


def _load(path: Path):
    p = pd.read_parquet(path)
    p["timestamps"] = pd.to_datetime(p["timestamps"]).dt.tz_localize(None)
    return {t: g.drop(columns="ticker").sort_values("timestamps").reset_index(drop=True) for t, g in p.groupby("ticker")}


def stage_signals(arm: str, universe: str):
    from strategy.kronos_alpha import KronosAlphaGenerator
    size, path = ARMS[arm]
    if path is not None and not Path(path).exists():
        raise SystemExit(f"arm {arm}: checkpoint {path} missing; run research.kronos_finetune train first")
    if universe == "sp500":
        from research.macro_control import universe as pit_members
        data = _load(wr.OOS_DIR / "prices.parquet")
        members = pit_members
    else:
        data = _load(wr.HOLD / "prices.parquet")
        members = lambda d: sorted(data)  # noqa: E731 — static holdout membership, as stage 10
    out_dir = SIG / arm / universe
    out_dir.mkdir(parents=True, exist_ok=True)
    gen = KronosAlphaGenerator(model_size=size, sample_count=10, temperature=1.0, top_p=0.9,
                               model_path=str(path) if path else None)
    gen.batch_size = 64 if size == "small" else 32
    todo = [d for d in wr.mondays() if not (out_dir / f"{d.date()}.parquet").exists()]
    print(f"arm {arm} {universe}: {len(wr.mondays()) - len(todo)} done, {len(todo)} to generate", flush=True)
    t0 = time.time()
    for k, d in enumerate(todo):
        cut = {}
        for t in members(d):
            df = data.get(t)
            if df is None:
                continue
            df = df[df["timestamps"] <= d]
            if len(df) >= LOOKBACK:
                cut[t] = df.iloc[-LOOKBACK:].reset_index(drop=True)
        sig = gen.generate_signals(cut, lookback=LOOKBACK, pred_len=HORIZON, as_of_date=d.strftime("%Y-%m-%d"))
        sig.to_parquet(out_dir / f"{d.date()}.parquet")
        rate = (time.time() - t0) / (k + 1)
        print(f"{d.date()} {len(sig)} names ({rate:.0f}s/date, ~{rate * (len(todo) - k - 1) / 3600:.1f} h left)",
              flush=True)


# --------------------------------------------------------------------------- test

def arm_universe(base_u, arm: str, universe: str):
    u = copy.copy(base_u)
    d_dir = SIG / arm / universe

    def signal_fn(d):
        f = d_dir / f"{d.date()}.parquet"
        return pd.read_parquet(f) if f.exists() else None
    u.signal_fn = signal_fn
    return u


def kronos_ic(u) -> pd.Series:
    """Weekly Spearman IC of Kronos Score alone vs the 5-session forward return (snapshot names)."""
    out = {}
    for d in wr.mondays():
        df = u.snapshot(d)
        i = u.row(d)
        if df is None or i + HORIZON >= len(u.px):
            continue
        fwd = u.px.iloc[i + HORIZON][df.index] / u.px.iloc[i][df.index] - 1
        out[d] = fwd.corr(df["kronos"], method="spearman")
    return pd.Series(out)


def original_agreement(arm_dir: Path, orig_dir: Path) -> float:
    cs = []
    for f in sorted(arm_dir.glob("*.parquet")):
        g = orig_dir / f.name
        if g.exists():
            a, b = pd.read_parquet(f)["Score"], pd.read_parquet(g)["Score"]
            j = a.index.intersection(b.index)
            if len(j) > 50:
                cs.append(a[j].corr(b[j]))
    return float(np.median(cs)) if cs else float("nan")


def stage_test():
    from research.macro_control import _p
    from research.stage13 import evaluate, holm
    from research.stages_4_6 import nw_mean
    bases = {"sp500": (wr.sp500_universe(), "sp500")}
    for key in wr.INDEXES:
        bases[key] = (wr.holdout_universe(key), "holdout")
    res = {"universes": {}, "kronos_ic": {}}
    diff = {"B": [], "F": []}
    icd = {"B": [], "F": []}
    for key, (bu, sig_u) in bases.items():
        evs, ics = {}, {}
        for arm in ARMS:
            u = arm_universe(bu, arm, sig_u)
            evs[arm] = evaluate(u, u.snapshot, lambda df, prev: wr.w_baseline(df))
            ics[arm] = kronos_ic(u)
        res["universes"][key] = {a: e["stats"] for a, e in evs.items()}
        res["kronos_ic"][key] = {a: float(s.mean()) for a, s in ics.items()}
        base = evs["S"]["periods"].groupby("start")["excess"].mean()
        for arm in ("B", "F"):
            v = evs[arm]["periods"].groupby("start")["excess"].mean()
            diff[arm].append((v - base).rename(key))
            icd[arm].append((ics[arm] - ics["S"]).rename(key))
        print(key, {a: f"{s['ann_excess']:+.2%}" for a, s in res["universes"][key].items()}, flush=True)

    primary, pv = {}, {}
    for arm, h in (("B", "H23"), ("F", "H24")):
        pooled = pd.concat(diff[arm], axis=1).mean(axis=1)
        nw = nw_mean(pooled, lags=4)
        nw["p"] = _p(nw["t"], "greater")
        nw["per_universe_ann"] = {s.name: float(s.mean() * 13) for s in diff[arm]}
        primary[h] = {"arm": arm, **nw}
        pv[h] = nw["p"]
    for h, p in holm(pv).items():
        primary[h]["p_holm"] = p
        primary[h]["supported"] = bool(primary[h]["mean"] > 0 and p < 0.05)
    secondary, spv = {}, {}
    for arm in ("B", "F"):
        nw = nw_mean(pd.concat(icd[arm], axis=1).mean(axis=1), lags=4)
        nw["p"] = _p(nw["t"], "greater")
        secondary[f"IC {arm}-S"] = nw
        spv[f"IC {arm}-S"] = nw["p"]
    for k, p in holm(spv).items():
        secondary[k]["p_holm"] = p
    secondary["S agreement with original signals (median Score corr)"] = {
        "sp500 (laptop)": original_agreement(SIG / "S" / "sp500", wr.OOS_DIR / "signals"),
        "holdout (HPC GPU 1)": original_agreement(SIG / "S" / "holdout", wr.HOLD / "signals")}
    ft = CKPT / "log.json"
    secondary["finetune"] = json.loads(ft.read_text()) if ft.exists() else None
    res.update(primary=primary, secondary=secondary)
    (OUT / "report.json").write_text(json.dumps(res, indent=2, default=str))
    write_report(res)


def write_report(res):
    md = ["# Stage 14 — Kronos-base and fine-tuned Kronos-small vs Kronos-small", "",
          "Pre-registered 59a69ab. Frozen blend (Kronos Score + 12-1 momentum, EW top fifth), 4-week holds, "
          "4 starts, 5 bps per side; all signals from HPC GPU 0.", "",
          "## Primary (pooled paired difference vs arm S, NW 4 lags, Holm)", "",
          "| Hypothesis | Arm | Δ per 4 weeks | Δ p.a. | t | p | Holm p | Per universe Δ p.a. | Result |",
          "|---|---|---|---|---|---|---|---|---|"]
    for h, r in res["primary"].items():
        pu = ", ".join(f"{k} {v:+.2%}" for k, v in r["per_universe_ann"].items())
        md.append(f"| {h} | {r['arm']} | {r['mean']:+.4f} | {r['mean'] * 13:+.2%} | {r['t']:+.2f} | {r['p']:.3f} | "
                  f"{r['p_holm']:.3f} | {pu} | {'**supported**' if r['supported'] else 'not supported'} |")
    md += ["", "## Per universe", "", "| Universe | Arm | Win vs benchmark | Net excess p.a. | IR | Kronos-only 5-day IC |",
           "|---|---|---|---|---|---|"]
    for k, arms in res["universes"].items():
        for a, s in arms.items():
            md.append(f"| {k} | {a} | {s['win']:.1%} | {s['ann_excess']:+.2%} | {s['ir']:+.2f} | "
                      f"{res['kronos_ic'][k][a]:+.4f} |")
    sec = res["secondary"]
    md += ["", "## Secondary", ""]
    for k in ("IC B-S", "IC F-S"):
        s = sec[k]
        md.append(f"- Kronos-only IC difference {k[3:]}: {s['mean']:+.4f}, t {s['t']:+.2f}, p {s['p']:.3f}, "
                  f"Holm {s['p_holm']:.3f}")
    ag = sec["S agreement with original signals (median Score corr)"]
    md.append(f"- Arm S vs the original signals, median Score correlation: "
              + ", ".join(f"{k} {v:.3f}" for k, v in ag.items()))
    if sec["finetune"]:
        f = sec["finetune"]
        md.append(f"- Fine-tuning: pretrained validation loss {f['pretrained_val_loss']:.4f}, best "
                  f"{f.get('best_val_loss', float('nan')):.4f} at epoch {f.get('best_epoch')}")
    (OUT / "report.md").write_text("\n".join(md) + "\n")
    print("\n".join(md))


if __name__ == "__main__":
    cmd = sys.argv[1]
    if cmd == "signals":
        stage_signals(sys.argv[2], sys.argv[3])
    else:
        stage_test()
