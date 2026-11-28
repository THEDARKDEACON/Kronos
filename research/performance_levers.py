"""
Stage 9: performance levers (Gates A–E).

Pre-registered in research/PREREGISTRATION.md. Does NOT mutate FROZEN_SPEC.

Usage:
  python -m research.performance_levers baseline
  python -m research.performance_levers vol_sleeve
  python -m research.performance_levers path_n_generate   # Monday N=30 Kronos (GPU)
  python -m research.performance_levers path_n
  python -m research.performance_levers pred_std
  python -m research.performance_levers construction
  python -m research.performance_levers news             # placeholder / load panel
  python -m research.performance_levers llm_tilt
  python -m research.performance_levers all              # A–D; E if news panel exists
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))

from config.paths import EXPERIMENTS_DIR  # noqa: E402
from research.lever_metrics import (  # noqa: E402
    COST_5,
    COST_10,
    HORIZON,
    OOS_DIR,
    OOS_END,
    OOS_START,
    VOL_WINDOW,
    build_weekly_books,
    frozen_blend,
    ic_spearman,
    load_signal,
    oos_close,
    paired_sharpe_test,
    pre_oos_median_wml_vol,
    realized_vol,
    scheme_vs_spy,
    sharpe_weekly,
    summarize_book,
)
from research.macro_control import _momentum, _p, holm, mondays, universe  # noqa: E402
from research.stages_4_6 import nw_mean  # noqa: E402

OUT = EXPERIMENTS_DIR / "performance_levers"
MV = EXPERIMENTS_DIR / "mom_vol_scale"
SIG_N30 = OUT / "signals_n30"
HOLD = 4


def _save(name: str, res: Dict, md: List[str]):
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / f"{name}.json").write_text(json.dumps(res, indent=2, default=str))
    (OUT / f"{name}.md").write_text("\n".join(md) + "\n")
    print("\n".join(md))


def _fmt(x, f):
    if x is None or (isinstance(x, float) and not np.isfinite(x)):
        return "n/a"
    return format(x, f)


def _pct(x):
    return _fmt(x, "+.2%")


def _ensure_wml() -> pd.Series:
    path = MV / "wml_daily.parquet"
    if not path.exists():
        from research.mom_vol_scale import stage_wml

        stage_wml()
    return pd.read_parquet(path)["wml"]


# --- baseline ------------------------------------------------------------------

def stage_baseline():
    px = oos_close()
    books, spy_fwd = build_weekly_books(px)
    s5 = summarize_book(books, spy_fwd, HOLD, COST_5)
    s10 = summarize_book(books, spy_fwd, HOLD, COST_10)
    res = {
        "gate": "baseline",
        "n_weeks": len(books),
        "hold_weeks": HOLD,
        "metrics_5bps": s5,
        "metrics_10bps": s10,
    }
    md = [
        "# Stage 9 baseline — frozen 50/50, 4-week EW top quintile",
        "",
        f"{len(books)} weeks ({OOS_START}..{OOS_END}).",
        "",
        "| Cost | SPY excess p.a. | Sharpe (vs SPY) | EW-universe excess p.a. |",
        "|---|---|---|---|",
        f"| 5bps | {_pct(s5['spy_excess_ann'])} | {_fmt(s5['spy_excess_sharpe'], '+.2f')} | {_pct(s5['ew_universe_excess_ann'])} |",
        f"| 10bps | {_pct(s10['spy_excess_ann'])} | {_fmt(s10['spy_excess_sharpe'], '+.2f')} | {_pct(s10['ew_universe_excess_ann'])} |",
        "",
    ]
    _save("baseline", res, md)
    return res


# --- Gate A --------------------------------------------------------------------

def stage_vol_sleeve():
    px = oos_close()
    wml = _ensure_wml()
    sigma_star = pre_oos_median_wml_vol(wml)
    books, spy_fwd = build_weekly_books(px)

    gross_b: Dict[pd.Timestamp, float] = {}
    gross_m: Dict[pd.Timestamp, float] = {}
    for b in books:
        d = b["date"]
        sig = realized_vol(wml, d, VOL_WINDOW)
        if not np.isfinite(sig) or sig <= 0:
            continue
        gross_b[d] = float(np.clip(sigma_star / sig, 0.25, 1.0))
        gross_m[d] = float(np.clip((sigma_star ** 2) / (sig ** 2), 0.25, 1.0))

    books_ok = [b for b in books if b["date"] in gross_b]
    spy_ok = spy_fwd.reindex([b["date"] for b in books_ok])

    base_xs = scheme_vs_spy(books_ok, spy_ok, HOLD, COST_5, None)
    sleeve_xs = scheme_vs_spy(books_ok, spy_ok, HOLD, COST_5, gross_b)
    moreira_xs = scheme_vs_spy(books_ok, spy_ok, HOLD, COST_5, gross_m)

    # H13: Sharpe of sleeve excess > Sharpe of baseline — test via mean excess lift
    # plus report Sharpes; formal test on paired weekly excess difference
    h13 = paired_sharpe_test(sleeve_xs - base_xs)
    base_sh = sharpe_weekly(base_xs)
    sleeve_sh = sharpe_weekly(sleeve_xs)
    h13["baseline_sharpe"] = base_sh
    h13["sleeve_sharpe"] = sleeve_sh
    h13["sharpe_improves"] = np.isfinite(sleeve_sh) and np.isfinite(base_sh) and sleeve_sh > base_sh
    # Decision uses both mean-excess test and Sharpe improvement as stated
    h13["holds"] = bool(h13.get("holds")) and bool(h13["sharpe_improves"])

    base_m = summarize_book(books_ok, spy_ok, HOLD, COST_5)
    sleeve_m = summarize_book(books_ok, spy_ok, HOLD, COST_5, gross_b)
    moreira_m = summarize_book(books_ok, spy_ok, HOLD, COST_5, gross_m)
    sleeve_10 = summarize_book(books_ok, spy_ok, HOLD, COST_10, gross_b)

    spy_ok_gate = sleeve_m["spy_excess_ann"] >= base_m["spy_excess_ann"] - 1e-12
    decision = (
        "vol sleeve is a risk-overlay candidate (H13 + SPY excess ≥ baseline); still no FROZEN_SPEC edit"
        if h13["holds"] and spy_ok_gate
        else "keep frozen book without vol sleeve; H13 / SPY gate not cleared"
    )

    fam = []
    for name, series in (
        ("Moreira sleeve − baseline excess", moreira_xs - base_xs),
        ("Barroso sleeve − baseline @ 10bps proxy", scheme_vs_spy(books_ok, spy_ok, HOLD, COST_10, gross_b) - scheme_vs_spy(books_ok, spy_ok, HOLD, COST_10)),
    ):
        r = nw_mean(series.dropna(), lags=4)
        r["p"] = _p(r["t"], "two") if r.get("t") is not None else 1.0
        fam.append({"test": name, **r})
    for row, adj in zip(fam, holm([f["p"] for f in fam])):
        row["p_holm"] = adj

    res = {
        "gate": "A_vol_sleeve",
        "sigma_star": sigma_star,
        "mean_gross_barroso": float(np.mean(list(gross_b.values()))) if gross_b else None,
        "H13": h13,
        "baseline": base_m,
        "sleeve_barroso": sleeve_m,
        "sleeve_moreira": moreira_m,
        "sleeve_10bps": sleeve_10,
        "spy_excess_gate": spy_ok_gate,
        "decision": decision,
        "secondary": fam,
    }
    md = [
        "# Stage 9 Gate A — calibrated vol sleeve (outside blend)",
        "",
        f"σ* (pre-OOS median WML vol) = **{sigma_star:.3f}**; mean Barroso gross = {_fmt(res['mean_gross_barroso'], '.3f')}.",
        f"n={len(books_ok)} weeks with valid σ̂.",
        "",
        "| Book | SPY excess p.a. | Sharpe | EW-universe excess |",
        "|---|---|---|---|",
        f"| Frozen baseline | {_pct(base_m['spy_excess_ann'])} | {_fmt(base_m['spy_excess_sharpe'], '+.2f')} | {_pct(base_m['ew_universe_excess_ann'])} |",
        f"| Barroso sleeve | {_pct(sleeve_m['spy_excess_ann'])} | {_fmt(sleeve_m['spy_excess_sharpe'], '+.2f')} | {_pct(sleeve_m['ew_universe_excess_ann'])} |",
        f"| Moreira sleeve | {_pct(moreira_m['spy_excess_ann'])} | {_fmt(moreira_m['spy_excess_sharpe'], '+.2f')} | {_pct(moreira_m['ew_universe_excess_ann'])} |",
        "",
        f"**H13** (Sharpe↑ and mean excess↑): holds={h13['holds']}, "
        f"Δmean={_fmt(h13.get('mean'), '+.5f')}, t={_fmt(h13.get('t'), '+.2f')}, p={_fmt(h13.get('p'), '.3f')}; "
        f"Sharpe {_fmt(base_sh, '+.2f')} → {_fmt(sleeve_sh, '+.2f')}.",
        "",
        f"**Decision:** {decision}",
        "",
        "Secondary (Holm):",
        "",
        "| Test | n | Mean | t | p | p (Holm) |",
        "|---|---|---|---|---|---|",
    ]
    for f in fam:
        md.append(
            f"| {f['test']} | {f.get('n')} | {_fmt(f.get('mean'), '+.5f')} | {_fmt(f.get('t'), '+.2f')} | "
            f"{f['p']:.3f} | {f['p_holm']:.3f} |"
        )
    _save("gate_a_vol_sleeve", res, md)
    return res


# --- Gate B --------------------------------------------------------------------

def stage_path_n_generate(limit: Optional[int] = None):
    """Monday-only Kronos-small with sample_count=30 (GPU). Resumable."""
    from strategy.kronos_alpha import KronosAlphaGenerator

    SIG_N30.mkdir(parents=True, exist_ok=True)
    # prices from OOS parquet
    p = pd.read_parquet(OOS_DIR / "prices.parquet")
    p["timestamps"] = pd.to_datetime(p["timestamps"]).dt.tz_localize(None)
    data = {
        t: g.drop(columns="ticker").sort_values("timestamps").reset_index(drop=True)
        for t, g in p.groupby("ticker")
    }
    days = [d for d in mondays(OOS_START, OOS_END) if not (SIG_N30 / f"{d.date()}.parquet").exists()]
    # Only Mondays that exist in the N=10 panel
    days = [d for d in days if (OOS_DIR / "signals" / f"{d.date()}.parquet").exists()]
    if limit:
        days = days[:limit]
    print(f"{len(list(SIG_N30.glob('*.parquet')))} done, {len(days)} Mondays to generate (N=30)", flush=True)
    if not days:
        return
    gen = KronosAlphaGenerator(model_size="small", sample_count=30, temperature=1.0, top_p=0.9)
    gen.batch_size = 64
    lookback = 400
    for d in days:
        cut = {}
        for t in universe(d):
            df = data.get(t)
            if df is None:
                continue
            df = df[df["timestamps"] <= d]
            if len(df) >= lookback:
                cut[t] = df.iloc[-lookback:].reset_index(drop=True)
        if len(cut) < 50:
            print(f"{d.date()} skip (n={len(cut)})", flush=True)
            continue
        sig = gen.generate_signals(cut, lookback=lookback, pred_len=HORIZON, as_of_date=d.strftime("%Y-%m-%d"))
        sig.to_parquet(SIG_N30 / f"{d.date()}.parquet")
        print(f"{d.date()} done ({len(sig)} names)", flush=True)


def stage_path_n():
    px = oos_close()
    n30_files = list(SIG_N30.glob("*.parquet"))
    if len(n30_files) < 20:
        raise SystemExit(
            f"Need Monday N=30 signals in {SIG_N30} (found {len(n30_files)}). "
            "Run: python -m research.performance_levers path_n_generate "
            "(or scripts/hpc_queue_path_n.sh on WAAM-HPC)."
        )

    books10, spy_fwd = build_weekly_books(px, signals_dir=OOS_DIR / "signals")
    books30, spy30 = build_weekly_books(px, signals_dir=SIG_N30)
    # Align dates
    d30 = {b["date"] for b in books30}
    books10 = [b for b in books10 if b["date"] in d30]
    books30 = [b for b in books30 if b["date"] in {x["date"] for x in books10}]
    spy_fwd = spy_fwd.reindex([b["date"] for b in books10])

    # Score diagnostics + IC
    rows = []
    for b10, b30 in zip(
        sorted(books10, key=lambda x: x["date"]),
        sorted(books30, key=lambda x: x["date"]),
    ):
        d = b10["date"]
        s10 = load_signal(d, OOS_DIR / "signals")
        s30 = load_signal(d, SIG_N30)
        j = s10[["Score"]].join(s30[["Score"]], lsuffix="_10", rsuffix="_30", how="inner")
        mom = _momentum(px, list(j.index), int(px.index.get_loc(d)))
        bl10 = frozen_blend(j["Score_10"], mom)
        bl30 = frozen_blend(j["Score_30"], mom)
        fwd = b10["fwd"]
        rows.append(
            {
                "date": d,
                "corr_score": float(j["Score_10"].corr(j["Score_30"])) if len(j) > 5 else np.nan,
                "max_abs_diff": float((j["Score_10"] - j["Score_30"]).abs().max()) if len(j) else np.nan,
                "ic10": ic_spearman(bl10, fwd),
                "ic30": ic_spearman(bl30, fwd),
            }
        )
    panel = pd.DataFrame(rows).set_index("date")
    diff = (panel["ic30"] - panel["ic10"]).dropna()
    h14 = nw_mean(diff, lags=4)
    h14["p"] = _p(h14["t"], "greater") if h14.get("t") is not None else 1.0
    h14["holds"] = h14.get("mean") is not None and h14["mean"] > 0 and h14["p"] < 0.05

    m10 = summarize_book(books10, spy_fwd, HOLD, COST_5)
    m30 = summarize_book(books30, spy_fwd.reindex([b["date"] for b in books30]), HOLD, COST_5)
    spy_gate = m30["spy_excess_ann"] >= m10["spy_excess_ann"] - 1e-12
    decision = (
        "keep N=30 for research Score (H14 + SPY excess ≥ N=10); production sample_count needs later fixed prereg"
        if h14["holds"] and spy_gate
        else "keep N=10 research/production Score; H14 / SPY gate not cleared"
    )

    # IC21 secondary
    ic21 = []
    for d in panel.index:
        if d not in px.index:
            continue
        i = int(px.index.get_loc(d))
        if i + 21 >= len(px.index):
            continue
        s10 = load_signal(d, OOS_DIR / "signals")
        s30 = load_signal(d, SIG_N30)
        j = s10[["Score"]].join(s30[["Score"]], lsuffix="_10", rsuffix="_30", how="inner")
        mom = _momentum(px, list(j.index), i)
        fwd21 = (px.iloc[i + 21] / px.iloc[i] - 1).reindex(j.index).dropna()
        bl10 = frozen_blend(j["Score_10"], mom)
        bl30 = frozen_blend(j["Score_30"], mom)
        ic21.append({"date": d, "d": ic_spearman(bl30, fwd21) - ic_spearman(bl10, fwd21)})
    fam = []
    r21 = nw_mean(pd.Series({r["date"]: r["d"] for r in ic21}).dropna(), lags=6)
    r21["p"] = _p(r21["t"], "two") if r21.get("t") is not None else 1.0
    fam.append({"test": "IC21 (N30−N10)", **r21})
    fam.append(
        {
            "test": "mean Score corr (N10 vs N30)",
            "n": int(panel["corr_score"].notna().sum()),
            "mean": float(panel["corr_score"].mean()),
            "se": float(panel["corr_score"].std() / np.sqrt(panel["corr_score"].notna().sum())),
            "t": float(panel["corr_score"].mean() / (panel["corr_score"].std() / np.sqrt(len(panel)))),
            "p": 1.0,
        }
    )
    for row, adj in zip(fam, holm([f["p"] for f in fam])):
        row["p_holm"] = adj

    res = {
        "gate": "B_path_n",
        "n_weeks": len(panel),
        "mean_score_corr": float(panel["corr_score"].mean()),
        "mean_max_abs_diff": float(panel["max_abs_diff"].mean()),
        "H14": h14,
        "metrics_n10": m10,
        "metrics_n30": m30,
        "spy_excess_gate": spy_gate,
        "decision": decision,
        "secondary": fam,
    }
    panel.to_parquet(OUT / "gate_b_ic_panel.parquet")
    md = [
        "# Stage 9 Gate B — path ensemble N=30",
        "",
        f"Overlapping Mondays: {len(panel)}. Mean Score corr={_fmt(res['mean_score_corr'], '.4f')}, "
        f"mean max|ΔScore|={_fmt(res['mean_max_abs_diff'], '.4f')}.",
        "",
        f"**H14** IC(N30)−IC(N10): mean={_fmt(h14.get('mean'), '+.4f')}, t={_fmt(h14.get('t'), '+.2f')}, "
        f"p={_fmt(h14.get('p'), '.3f')}, holds={h14['holds']}.",
        "",
        "| N | SPY excess p.a. | Sharpe | EW-universe excess |",
        "|---|---|---|---|",
        f"| 10 | {_pct(m10['spy_excess_ann'])} | {_fmt(m10['spy_excess_sharpe'], '+.2f')} | {_pct(m10['ew_universe_excess_ann'])} |",
        f"| 30 | {_pct(m30['spy_excess_ann'])} | {_fmt(m30['spy_excess_sharpe'], '+.2f')} | {_pct(m30['ew_universe_excess_ann'])} |",
        "",
        f"**Decision:** {decision}",
        "",
    ]
    _save("gate_b_path_n", res, md)
    return res


# --- Gate C --------------------------------------------------------------------

def stage_pred_std():
    px = oos_close()
    books, spy_fwd = build_weekly_books(px)
    # Warm-up: first 26 Mondays with Pred_Std
    with_z = [b for b in books if np.isfinite(b["pred_std_med"])]
    if len(with_z) < 40:
        raise SystemExit("not enough Pred_Std weeks")
    warm = with_z[:26]
    test = with_z[26:]
    kappa = 0.5
    z0 = float(np.median([b["pred_std_med"] for b in warm]))
    gross = {
        b["date"]: float(np.clip(1.0 - kappa * max(b["pred_std_med"] - z0, 0.0), 0.5, 1.0))
        for b in test
    }
    spy_t = spy_fwd.reindex([b["date"] for b in test])
    base_xs = scheme_vs_spy(test, spy_t, HOLD, COST_5, None)
    over_xs = scheme_vs_spy(test, spy_t, HOLD, COST_5, gross)
    h15 = paired_sharpe_test(over_xs - base_xs)
    base_sh, over_sh = sharpe_weekly(base_xs), sharpe_weekly(over_xs)
    h15["baseline_sharpe"] = base_sh
    h15["overlay_sharpe"] = over_sh
    h15["sharpe_improves"] = np.isfinite(over_sh) and np.isfinite(base_sh) and over_sh > base_sh
    h15["holds"] = bool(h15.get("holds")) and bool(h15["sharpe_improves"])

    base_m = summarize_book(test, spy_t, HOLD, COST_5)
    over_m = summarize_book(test, spy_t, HOLD, COST_5, gross)
    spy_gate = over_m["spy_excess_ann"] >= base_m["spy_excess_ann"] - 1e-12
    decision = (
        "Pred_Std overlay is a risk-overlay candidate (H15 + SPY excess ≥ baseline)"
        if h15["holds"] and spy_gate
        else "keep frozen book without Pred_Std overlay; H15 / SPY gate not cleared"
    )

    # Stacked A+C secondary if gate A report exists
    fam = []
    r10 = paired_sharpe_test(
        scheme_vs_spy(test, spy_t, HOLD, COST_10, gross)
        - scheme_vs_spy(test, spy_t, HOLD, COST_10, None)
    )
    fam.append({"test": "overlay − baseline @ 10bps (mean excess)", **{k: r10.get(k) for k in ("n", "mean", "se", "t", "p")}})
    for row, adj in zip(fam, holm([f.get("p", 1.0) for f in fam])):
        row["p_holm"] = adj

    res = {
        "gate": "C_pred_std",
        "kappa": kappa,
        "z0": z0,
        "warm_weeks": len(warm),
        "test_weeks": len(test),
        "mean_gross": float(np.mean(list(gross.values()))),
        "H15": h15,
        "baseline": base_m,
        "overlay": over_m,
        "spy_excess_gate": spy_gate,
        "decision": decision,
        "secondary": fam,
    }
    md = [
        "# Stage 9 Gate C — Pred_Std soft overlay",
        "",
        f"Warm-up n={len(warm)}, κ={kappa}, z0={z0:.4f}; test n={len(test)}; mean gross={res['mean_gross']:.3f}.",
        "",
        "| Book | SPY excess p.a. | Sharpe |",
        "|---|---|---|",
        f"| Baseline | {_pct(base_m['spy_excess_ann'])} | {_fmt(base_m['spy_excess_sharpe'], '+.2f')} |",
        f"| Pred_Std overlay | {_pct(over_m['spy_excess_ann'])} | {_fmt(over_m['spy_excess_sharpe'], '+.2f')} |",
        "",
        f"**H15** holds={h15['holds']}, p={_fmt(h15.get('p'), '.3f')}.",
        "",
        f"**Decision:** {decision}",
        "",
    ]
    _save("gate_c_pred_std", res, md)
    return res


# --- Gate D --------------------------------------------------------------------

def stage_construction():
    px = oos_close()
    variants = [("quintile", "top quintile EW"), ("top40", "top 40 EW"), ("decile", "top decile EW")]
    metrics = {}
    books_by = {}
    spy_ref = None
    for mode, _label in variants:
        books, spy_fwd = build_weekly_books(px, select_mode=mode)
        books_by[mode] = books
        spy_ref = spy_fwd if spy_ref is None else spy_ref
        metrics[mode] = {
            "5bps": summarize_book(books, spy_fwd, HOLD, COST_5),
            "10bps": summarize_book(books, spy_fwd, HOLD, COST_10),
        }

    base = metrics["quintile"]["5bps"]
    base_sh = base["spy_excess_sharpe"]
    candidates = []
    for mode in ("top40", "decile"):
        m = metrics[mode]["5bps"]
        if np.isfinite(m["spy_excess_sharpe"]) and m["spy_excess_sharpe"] >= base_sh - 0.05:
            candidates.append((mode, m["spy_excess_ann"], m))
    winner = None
    if candidates:
        winner = max(candidates, key=lambda x: x[1] if np.isfinite(x[1]) else -np.inf)

    h16_holds = winner is not None and winner[1] > base["spy_excess_ann"]
    # 10bps not worse by >1 pp
    cost_ok = True
    if winner is not None:
        b10 = metrics["quintile"]["10bps"]["spy_excess_ann"]
        w10 = metrics[winner[0]]["10bps"]["spy_excess_ann"]
        cost_ok = np.isfinite(w10) and np.isfinite(b10) and (w10 >= b10 - 0.01)

    decision = (
        f"construction candidate: {winner[0]} (H16 + 10bps gate); selection count only — no FROZEN_SPEC edit"
        if h16_holds and cost_ok
        else "keep top-quintile EW construction; H16 / 10bps gate not cleared"
    )

    # Turnover secondary
    fam = []
    for mode, label in variants:
        books = books_by[mode]
        turns = []
        prev = set()
        for b in books:
            cur = set(b["top"])
            if prev:
                turns.append(1 - len(cur & prev) / max(len(cur | prev), 1))
            prev = cur
        fam.append(
            {
                "test": f"mean turnover {label}",
                "n": len(turns),
                "mean": float(np.mean(turns)) if turns else None,
                "se": float(np.std(turns) / np.sqrt(len(turns))) if len(turns) > 1 else None,
                "t": 0.0,
                "p": 1.0,
            }
        )
    for row, adj in zip(fam, holm([f["p"] for f in fam])):
        row["p_holm"] = adj

    res = {
        "gate": "D_construction",
        "metrics": metrics,
        "H16": {"holds": h16_holds, "winner": winner[0] if winner else None},
        "cost_10bps_ok": cost_ok,
        "decision": decision,
        "secondary": fam,
    }
    md = [
        "# Stage 9 Gate D — construction @ 4 weeks",
        "",
        "| Variant | SPY excess 5bps | Sharpe | SPY excess 10bps |",
        "|---|---|---|---|",
    ]
    for mode, label in variants:
        m5, m10 = metrics[mode]["5bps"], metrics[mode]["10bps"]
        md.append(
            f"| {label} | {_pct(m5['spy_excess_ann'])} | {_fmt(m5['spy_excess_sharpe'], '+.2f')} | "
            f"{_pct(m10['spy_excess_ann'])} |"
        )
    md += [
        "",
        f"**H16** holds={h16_holds}, winner={res['H16']['winner']}.",
        "",
        f"**Decision:** {decision}",
        "",
    ]
    _save("gate_d_construction", res, md)
    return res


# --- Gate E --------------------------------------------------------------------

def stage_news():
    """
    News/headline panel placeholder for Gate E.
    Writes an empty schema + README if no panel is present yet.
    """
    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / "news_monthly.parquet"
    readme = OUT / "NEWS_PANEL.md"
    if path.exists():
        df = pd.read_parquet(path)
        print(f"news panel exists: {len(df)} rows -> {path}")
        return
    # Schema: month-end, ticker, llm_score in [-1, 1]
    pd.DataFrame(columns=["month", "ticker", "llm_score"]).to_parquet(path, index=False)
    readme.write_text(
        "# Gate E news panel\n\n"
        "Provide monthly LLM sentiment scores with columns "
        "`month` (Timestamp), `ticker`, `llm_score` ∈ [-1, 1].\n"
        "Then re-run `python -m research.performance_levers news` (no-op if filled) "
        "and `llm_tilt`.\n"
    )
    print(f"wrote empty schema {path}; see {readme}")


def stage_llm_tilt():
    news_path = OUT / "news_monthly.parquet"
    if not news_path.exists():
        stage_news()
    news = pd.read_parquet(news_path)
    if news.empty or news["llm_score"].notna().sum() == 0:
        res = {
            "gate": "E_llm_tilt",
            "status": "skipped",
            "decision": "news panel empty — populate state/experiments/performance_levers/news_monthly.parquet then re-run",
        }
        _save(
            "gate_e_llm_tilt",
            res,
            [
                "# Stage 9 Gate E — monthly LLM mom tilt",
                "",
                "**Skipped:** news panel has no scores. See `NEWS_PANEL.md`.",
                "",
            ],
        )
        return res

    # Minimal implementation when panel exists
    px = oos_close()
    news["month"] = pd.to_datetime(news["month"])
    eta = 5.0
    months = sorted(news["month"].dropna().unique())
    # Use month-end Mondays nearest
    rows_s, rows_c = [], []
    for m in months:
        # signal date: last Monday on or before month end
        d = m
        while d.weekday() != 0:
            d -= pd.Timedelta(days=1)
        if d not in px.index or d < pd.Timestamp(OOS_START) or d > pd.Timestamp(OOS_END):
            continue
        i = int(px.index.get_loc(d))
        if i + 21 >= len(px.index):
            continue
        members = [t for t in universe(d) if t in px.columns]
        mom = _momentum(px, members, i).dropna()
        if len(mom) < 50:
            continue
        half = mom.nlargest(max(len(mom) // 2, 1))
        tilt = news.loc[news["month"] == m].set_index("ticker")["llm_score"]
        # control: top 50 of mom half by mom rank, equal then we use score weights
        scored = half.rank(pct=True)
        # LLM: mom_rank * exp(eta * llm)
        llm = tilt.reindex(half.index).fillna(0.0)
        tilted = scored * np.exp(eta * llm)
        top_llm = list(tilted.nlargest(min(50, len(tilted))).index)
        top_ctrl = list(scored.nlargest(min(50, len(scored))).index)
        fwd = (px.iloc[i + 21] / px.iloc[i] - 1)
        # value weights if mcap available else EW
        def port_ret(names: List[str]) -> float:
            r = fwd.reindex(names).dropna()
            if r.empty:
                return np.nan
            return float(r.mean())

        rows_s.append(port_ret(top_llm))
        rows_c.append(port_ret(top_ctrl))

    s = pd.Series(rows_s)
    c = pd.Series(rows_c)
    diff = s - c
    h17 = nw_mean(diff.dropna(), lags=1)
    h17["p"] = _p(h17["t"], "greater") if h17.get("t") is not None else 1.0
    # Sharpe comparison
    sh_s = float(s.mean() / s.std() * np.sqrt(12)) if s.std() > 0 else float("nan")
    sh_c = float(c.mean() / c.std() * np.sqrt(12)) if c.std() > 0 else float("nan")
    h17["sleeve_sharpe"] = sh_s
    h17["control_sharpe"] = sh_c
    h17["sharpe_improves"] = np.isfinite(sh_s) and np.isfinite(sh_c) and sh_s > sh_c
    h17["holds"] = bool(h17.get("mean") is not None and h17["mean"] > 0 and h17["p"] < 0.05 and h17["sharpe_improves"])
    decision = (
        "mom+LLM overlay is a candidate (H17); never weekly FinBERT-in-blend"
        if h17["holds"]
        else "do not add LLM mom tilt; H17 not cleared"
    )
    res = {"gate": "E_llm_tilt", "eta": eta, "n_months": int(diff.notna().sum()), "H17": h17, "decision": decision}
    md = [
        "# Stage 9 Gate E — monthly LLM mom tilt",
        "",
        f"n_months={res['n_months']}, η={eta}.",
        f"**H17** holds={h17['holds']}, p={_fmt(h17.get('p'), '.3f')}, "
        f"Sharpe {_fmt(sh_c, '+.2f')} → {_fmt(sh_s, '+.2f')}.",
        "",
        f"**Decision:** {decision}",
        "",
    ]
    _save("gate_e_llm_tilt", res, md)
    return res


# --- summary / all -------------------------------------------------------------

def stage_summary():
    OUT.mkdir(parents=True, exist_ok=True)
    parts = []
    for name in (
        "baseline",
        "gate_a_vol_sleeve",
        "gate_b_path_n",
        "gate_c_pred_std",
        "gate_d_construction",
        "gate_e_llm_tilt",
    ):
        p = OUT / f"{name}.json"
        if p.exists():
            parts.append(json.loads(p.read_text()))
    summary = {"gates": parts}
    decisions = [g.get("decision") for g in parts if g.get("decision")]
    md = [
        "# Stage 9 performance levers — summary",
        "",
        f"Reports present: {len(parts)}.",
        "",
        "## Decisions",
        "",
    ]
    for d in decisions:
        md.append(f"- {d}")
    md.append("")
    (OUT / "summary.json").write_text(json.dumps(summary, indent=2, default=str))
    (OUT / "summary.md").write_text("\n".join(md) + "\n")
    print("\n".join(md))


def stage_all():
    stage_baseline()
    stage_vol_sleeve()
    # path_n only if signals exist
    if len(list(SIG_N30.glob("*.parquet"))) >= 20:
        stage_path_n()
    else:
        print("skip path_n (no N=30 signals yet)")
    stage_pred_std()
    stage_construction()
    stage_news()
    stage_llm_tilt()  # writes skipped report if news panel empty
    stage_summary()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "stage",
        choices=[
            "baseline",
            "vol_sleeve",
            "path_n_generate",
            "path_n",
            "pred_std",
            "construction",
            "news",
            "llm_tilt",
            "summary",
            "all",
        ],
    )
    ap.add_argument("--limit", type=int, default=None, help="limit Mondays for path_n_generate")
    a = ap.parse_args()
    {
        "baseline": stage_baseline,
        "vol_sleeve": stage_vol_sleeve,
        "path_n_generate": lambda: stage_path_n_generate(a.limit),
        "path_n": stage_path_n,
        "pred_std": stage_pred_std,
        "construction": stage_construction,
        "news": stage_news,
        "llm_tilt": stage_llm_tilt,
        "summary": stage_summary,
        "all": stage_all,
    }[a.stage]()


if __name__ == "__main__":
    main()
