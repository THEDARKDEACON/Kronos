"""
Stage 8: Barroso / Moreira-style momentum vol-scaling vs the frozen blend.

Research-only. Does NOT import or mutate signals.blend.FROZEN_SPEC for production.
Pre-registered in research/PREREGISTRATION.md before any scaled-blend IC was computed.

Usage:
  python -m research.mom_vol_scale wml    # daily momentum WML returns (long + OOS)
  python -m research.mom_vol_scale test   # H12 + secondary family -> report.md
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))

from config.paths import EXPERIMENTS_DIR  # noqa: E402
from research.macro_control import (  # noqa: E402
    LONG_END,
    LONG_START,
    _momentum,
    _p,
    holm,
    mondays,
    universe,
)
from research.stages_4_6 import nw_mean  # noqa: E402

OUT = EXPERIMENTS_DIR / "mom_vol_scale"
OOS_DIR = EXPERIMENTS_DIR / "kronos_oos" / "kronos_eval"
MC = EXPERIMENTS_DIR / "macro_control"
OOS_START, OOS_END = "2024-06-03", "2026-11-09"

VOL_WINDOW = 126
TARGET_VOL = 0.40
MAX_SCALE = 2.0
HORIZON = 5
COST_BPS = 0.0005


def _oos_close() -> pd.DataFrame:
    p = pd.read_parquet(OOS_DIR / "prices.parquet")
    p["timestamps"] = pd.to_datetime(p["timestamps"]).dt.tz_localize(None)
    return p.pivot_table(index="timestamps", columns="ticker", values="close").sort_index()


def _combined_close() -> pd.DataFrame:
    """Long-history closes under OOS closes (prefer OOS when both exist)."""
    long = pd.read_parquet(MC / "closes_long.parquet")
    oos = _oos_close()
    return oos.combine_first(long).sort_index()


def _pit_members(dates: List[pd.Timestamp]) -> Dict[pd.Timestamp, List[str]]:
    return {d: universe(d) for d in dates}


def daily_wml_returns(
    px: pd.DataFrame,
    member_dates: Optional[Dict[pd.Timestamp, List[str]]] = None,
    start: Optional[pd.Timestamp] = None,
    end: Optional[pd.Timestamp] = None,
) -> pd.Series:
    """
    Equal-weight top−bottom quintile of 12-1 momentum, next-session return.
    member_dates maps calendar Mondays (or any dates) to PIT members; for each
    session we use the latest snapshot on or before that session.
    """
    idx = px.index
    if start is not None:
        idx = idx[idx >= start]
    if end is not None:
        idx = idx[idx <= end]
    # Build a session -> members map from sparse PIT snapshots.
    snap_dates = sorted(member_dates) if member_dates else []
    snap_members = [member_dates[d] for d in snap_dates] if member_dates else []

    def members_asof(ts: pd.Timestamp) -> List[str]:
        if not snap_dates:
            return [c for c in px.columns if pd.notna(px.at[ts, c])]
        j = int(np.searchsorted(snap_dates, ts, side="right") - 1)
        if j < 0:
            return []
        return [t for t in snap_members[j] if t in px.columns]

    rows = []
    pos = {d: i for i, d in enumerate(px.index)}
    for d in idx:
        i = pos[d]
        if i < 252 or i + 1 >= len(px.index):
            continue
        mem = members_asof(d)
        if len(mem) < 50:
            continue
        mom = _momentum(px, mem, i).dropna()
        if len(mom) < 50:
            continue
        n = max(len(mom) // 5, 1)
        top = mom.nlargest(n).index
        bot = mom.nsmallest(n).index
        nxt = px.index[i + 1]
        r1 = px.loc[nxt, top] / px.loc[d, top] - 1
        r0 = px.loc[nxt, bot] / px.loc[d, bot] - 1
        rows.append((nxt, float(r1.mean() - r0.mean())))
    return pd.Series({t: v for t, v in rows}).sort_index().rename("wml")


def realized_vol(wml: pd.Series, as_of: pd.Timestamp, window: int = VOL_WINDOW) -> float:
    hist = wml.loc[:as_of].iloc[-window:]
    if len(hist) < window:
        return float("nan")
    return float(np.sqrt(252.0 * np.mean(np.square(hist.values))))


def scale_barroso(sigma: float, target: float = TARGET_VOL, cap: float = MAX_SCALE) -> float:
    if not np.isfinite(sigma) or sigma <= 0:
        return float("nan")
    return float(min(cap, target / sigma))


def scale_moreira(sigma: float, target: float = TARGET_VOL, cap: float = MAX_SCALE) -> float:
    if not np.isfinite(sigma) or sigma <= 0:
        return float("nan")
    return float(min(cap, (target ** 2) / (sigma ** 2)))


def stage_wml():
    OUT.mkdir(parents=True, exist_ok=True)
    px = _combined_close()
    # PIT snapshots roughly semi-annually over the long window + every OOS Monday.
    long_dates = mondays(LONG_START, LONG_END)
    oos_dates = mondays(OOS_START, OOS_END)
    snaps = sorted(set(long_dates[::26] + [long_dates[-1]] + oos_dates))
    print(f"building WML on {px.shape[1]} names, {len(snaps)} PIT snaps", flush=True)
    members = _pit_members(snaps)
    wml = daily_wml_returns(
        px,
        members,
        start=pd.Timestamp("2009-01-01"),
        end=pd.Timestamp(OOS_END) + pd.Timedelta(days=10),
    )
    wml.to_frame().to_parquet(OUT / "wml_daily.parquet")
    print(f"saved {len(wml)} daily WML returns -> {OUT / 'wml_daily.parquet'}")
    print(f"mean {wml.mean():+.5f}  vol_ann {wml.std() * np.sqrt(252):.3f}  "
          f"sharpe {wml.mean() / wml.std() * np.sqrt(252):+.2f}")


def _blend_scores(
    kronos: pd.Series,
    mom: pd.Series,
    scale: float,
) -> Tuple[pd.Series, pd.Series]:
    df = pd.concat([kronos.rename("k"), mom.rename("m")], axis=1).dropna()
    if len(df) < 50:
        return pd.Series(dtype=float), pd.Series(dtype=float)
    rk = df["k"].rank(pct=True)
    rm = df["m"].rank(pct=True)
    frozen = 0.5 * rk + 0.5 * rm
    scaled = 0.5 * rk + 0.5 * scale * rm
    return frozen, scaled


def _top_quintile_ports(
    scores: Dict[pd.Timestamp, pd.Series],
    px: pd.DataFrame,
    horizon: int = HORIZON,
) -> List[Dict]:
    ports = []
    for d, score in scores.items():
        if d not in px.index:
            continue
        i = px.index.get_loc(d)
        if isinstance(i, slice) or not isinstance(i, (int, np.integer)):
            continue
        i = int(i)
        if i + horizon >= len(px.index):
            continue
        fwd = (px.iloc[i + horizon][score.index] / px.iloc[i][score.index] - 1).dropna()
        sc = score.reindex(fwd.index).dropna()
        fwd = fwd.reindex(sc.index)
        if len(sc) < 50:
            continue
        top = list(sc.nlargest(len(sc) // 5).index)
        ports.append({"date": d, "top": top, "fwd": fwd})
    return ports


def _scheme_net(ports: List[Dict], hold: int, cost: float) -> pd.Series:
    series = []
    for start in range(hold):
        held, prev_w, out = None, {}, []
        for w, p in enumerate(ports):
            c = 0.0
            if (w - start) % hold == 0 or held is None:
                held = p["top"]
                new_w = {t: 1 / len(held) for t in held}
                c = cost * sum(abs(new_w.get(t, 0) - prev_w.get(t, 0)) for t in set(new_w) | set(prev_w))
                prev_w = new_w
            r = p["fwd"]
            alive = [t for t in held if t in r.index]
            out.append((r.reindex(alive).mean() - r.mean()) - c if alive else np.nan)
        series.append(pd.Series(out, index=[p["date"] for p in ports]))
    return pd.concat(series, axis=1).mean(axis=1)


def _sharpe(r: pd.Series) -> float:
    r = r.dropna()
    if len(r) < 20 or r.std() == 0:
        return float("nan")
    return float(r.mean() / r.std() * np.sqrt(252))


def stage_test():
    OUT.mkdir(parents=True, exist_ok=True)
    wml_path = OUT / "wml_daily.parquet"
    if not wml_path.exists():
        stage_wml()
    wml = pd.read_parquet(wml_path)["wml"]
    px = _oos_close()
    dates = mondays(OOS_START, OOS_END)

    rows = []
    frozen_scores: Dict[pd.Timestamp, pd.Series] = {}
    scaled_scores: Dict[pd.Timestamp, pd.Series] = {}
    moreira_scores: Dict[pd.Timestamp, pd.Series] = {}

    for d in dates:
        f = OOS_DIR / "signals" / f"{d.date()}.parquet"
        if not f.exists() or d not in px.index:
            continue
        i = int(px.index.get_loc(d))
        if i + HORIZON >= len(px.index) or i + 21 >= len(px.index):
            continue
        sig = pd.read_parquet(f)
        members = [t for t in universe(d) if t in px.columns]
        if len(members) < 50:
            continue
        mom = _momentum(px, members, i)
        sigma = realized_vol(wml, d)
        s_b = scale_barroso(sigma)
        s_m = scale_moreira(sigma)
        if not np.isfinite(s_b):
            continue
        frozen, scaled = _blend_scores(sig["Score"], mom, s_b)
        _, moreira = _blend_scores(sig["Score"], mom, s_m)
        if frozen.empty:
            continue
        fwd5 = (px.iloc[i + HORIZON][frozen.index] / px.iloc[i][frozen.index] - 1).dropna()
        fwd21 = (px.iloc[i + 21][frozen.index] / px.iloc[i][frozen.index] - 1).dropna()

        def ic(score: pd.Series, fwd: pd.Series) -> float:
            x = pd.concat([score.rename("s"), fwd.rename("r")], axis=1).dropna()
            return float(x["s"].corr(x["r"], method="spearman")) if len(x) >= 50 else np.nan

        rows.append({
            "date": d,
            "sigma": sigma,
            "scale_barroso": s_b,
            "scale_moreira": s_m,
            "ic_frozen": ic(frozen, fwd5),
            "ic_scaled": ic(scaled, fwd5),
            "ic_moreira": ic(moreira, fwd5),
            "ic21_frozen": ic(frozen, fwd21),
            "ic21_scaled": ic(scaled, fwd21),
        })
        frozen_scores[d] = frozen
        scaled_scores[d] = scaled
        moreira_scores[d] = moreira

    panel = pd.DataFrame(rows).set_index("date").sort_index()
    panel.to_parquet(OUT / "weekly_panel.parquet")

    diff = panel["ic_scaled"] - panel["ic_frozen"]
    h12 = nw_mean(diff, lags=4)
    h12["p"] = _p(h12["t"], "greater")
    h12["holds"] = bool(h12["mean"] is not None and h12["mean"] > 0 and h12["p"] < 0.05)

    # Decision metric: 4-week top-quintile net excess (stage-5 scheme).
    ports_f = _top_quintile_ports(frozen_scores, px)
    ports_s = _top_quintile_ports(scaled_scores, px)
    net_f = _scheme_net(ports_f, hold=4, cost=COST_BPS)
    net_s = _scheme_net(ports_s, hold=4, cost=COST_BPS)
    # Align on common weeks present in both.
    common = net_f.index.intersection(net_s.index)
    net_f, net_s = net_f.reindex(common), net_s.reindex(common)
    decision_ok = h12["holds"] and float(net_s.mean()) >= float(net_f.mean())

    # Secondary 1: long-window WML Sharpe raw vs scaled.
    # Scale on day t uses WML returns strictly before t (no look-ahead).
    long_end = pd.Timestamp(LONG_END)
    wml_long = wml.loc[pd.Timestamp(LONG_START):long_end]
    scaled_long = []
    for t, r in wml_long.items():
        hist = wml.loc[:t].iloc[:-1]
        if len(hist) < VOL_WINDOW:
            continue
        sigma = float(np.sqrt(252.0 * np.mean(np.square(hist.iloc[-VOL_WINDOW:].values))))
        s = scale_barroso(sigma)
        if np.isfinite(s):
            scaled_long.append((t, r * s, r))
    long_df = pd.DataFrame(scaled_long, columns=["date", "scaled", "raw"]).set_index("date")
    sharpe_raw = _sharpe(long_df["raw"])
    sharpe_scaled = _sharpe(long_df["scaled"])

    # Secondary 2: Moreira–Muir paired IC.
    diff_m = panel["ic_moreira"] - panel["ic_frozen"]
    h_moreira = nw_mean(diff_m, lags=4)
    h_moreira["p"] = _p(h_moreira["t"], "greater")

    # Secondary 3: 21-day forward.
    diff21 = panel["ic21_scaled"] - panel["ic21_frozen"]
    h21 = nw_mean(diff21, lags=6)
    h21["p"] = _p(h21["t"], "greater")

    # Secondary 4: corr(s_t, VIX).
    vix_corr = None
    macro_path = MC / "macro.parquet"
    if macro_path.exists():
        macro = pd.read_parquet(macro_path)
        if "vix" in macro.columns:
            j = panel.join(macro[["vix"]], how="inner")
            if len(j) >= 20:
                vix_corr = float(j["scale_barroso"].corr(j["vix"]))

    fam = [
        {"test": "Long-window scaled WML Sharpe − raw Sharpe (descriptive)",
         "n": int(len(long_df)), "mean": sharpe_scaled - sharpe_raw,
         "se": None, "t": None, "p": 1.0,
         "sharpe_raw": sharpe_raw, "sharpe_scaled": sharpe_scaled},
        {"test": "Moreira–Muir blend IC − frozen IC", **h_moreira},
        {"test": "Barroso blend IC21 − frozen IC21", **h21},
        {"test": "corr(scale, VIX) descriptive", "n": int(len(panel)),
         "mean": vix_corr, "se": None, "t": None, "p": 1.0},
    ]
    # Holm only on the two formal secondary IC tests.
    formal_idx = [1, 2]
    formal_p = [fam[i]["p"] for i in formal_idx]
    adj = holm(formal_p)
    for i, a in zip(formal_idx, adj):
        fam[i]["p_holm"] = a

    res = {
        "weeks": len(panel),
        "scale": {
            "target_vol": TARGET_VOL,
            "window": VOL_WINDOW,
            "max_scale": MAX_SCALE,
            "mean_scale": float(panel["scale_barroso"].mean()),
            "median_scale": float(panel["scale_barroso"].median()),
            "mean_sigma": float(panel["sigma"].mean()),
        },
        "H12": h12,
        "ic_means": {
            "frozen": float(panel["ic_frozen"].mean()),
            "scaled": float(panel["ic_scaled"].mean()),
            "moreira": float(panel["ic_moreira"].mean()),
        },
        "net_excess_4w_5bps_ann": {
            "frozen": float(net_f.mean() * 52),
            "scaled": float(net_s.mean() * 52),
        },
        "decision_ok": decision_ok,
        "decision": (
            "H12 and 4-week net excess clear: draft a new pre-registration for a "
            "fixed momentum-leg scale rule before touching FROZEN_SPEC"
            if decision_ok
            else "keep frozen static blend unchanged; vol-scaling unsupported as a production change"
        ),
        "secondary": fam,
        "long_wml": {"sharpe_raw": sharpe_raw, "sharpe_scaled": sharpe_scaled, "n": int(len(long_df))},
    }

    def fmt(x, f):
        return format(x, f) if x is not None and (not isinstance(x, float) or np.isfinite(x)) else "n/a"

    md = [
        "# Stage 8: momentum vol-scaling vs frozen blend",
        "",
        "Research-only. `signals/blend.py` / `FROZEN_SPEC` were **not** modified.",
        "",
        f"{len(panel)} weeks ({OOS_START}..{OOS_END}). "
        f"Barroso scale s_t = clip({TARGET_VOL}/σ̂_t, 0, {MAX_SCALE}), "
        f"σ̂ from {VOL_WINDOW} daily WML returns.",
        "",
        f"Mean σ̂ = {res['scale']['mean_sigma']:.3f}, mean s_t = {res['scale']['mean_scale']:.3f}, "
        f"median s_t = {res['scale']['median_scale']:.3f}.",
        "",
        "| Signal | Mean weekly IC (5d) |",
        "|---|---|",
        f"| frozen 50/50 | {res['ic_means']['frozen']:+.4f} |",
        f"| mom vol-scaled (Barroso) | {res['ic_means']['scaled']:+.4f} |",
        f"| mom vol-scaled (Moreira–Muir) | {res['ic_means']['moreira']:+.4f} |",
        "",
        "| Test | Weeks | Mean | SE | t | p |",
        "|---|---|---|---|---|---|",
        (f"| **H12** IC_scaled − IC_frozen | {h12['n']} | {fmt(h12['mean'], '+.4f')} | "
         f"{fmt(h12['se'], '.4f')} | {fmt(h12['t'], '+.2f')} | {fmt(h12['p'], '.3f')} | "
         f"{'**holds**' if h12['holds'] else 'not supported'}"),
        "",
        "4-week top-quintile net excess over equal-weight universe (5 bps/side, ann.):",
        "",
        "| Signal | Net excess p.a. |",
        "|---|---|",
        f"| frozen | {res['net_excess_4w_5bps_ann']['frozen']:+.2%} |",
        f"| mom vol-scaled | {res['net_excess_4w_5bps_ann']['scaled']:+.2%} |",
        "",
        f"**Decision:** {res['decision']}",
        "",
        "Secondary:",
        "",
        "| Test | n | Mean / value | SE | t | p | p (Holm) |",
        "|---|---|---|---|---|---|---|",
    ]
    for f in fam:
        md.append(
            f"| {f['test']} | {f.get('n')} | {fmt(f.get('mean'), '+.4f')} | "
            f"{fmt(f.get('se'), '.4f')} | {fmt(f.get('t'), '+.2f')} | "
            f"{fmt(f.get('p'), '.3f')} | {fmt(f.get('p_holm'), '.3f')} |"
        )
    if res["long_wml"]["n"]:
        md += [
            "",
            f"Long-window WML (2010..2024-05): raw Sharpe {fmt(sharpe_raw, '+.2f')}, "
            f"vol-scaled Sharpe {fmt(sharpe_scaled, '+.2f')} (n={res['long_wml']['n']} days).",
        ]
    md += [
        "",
        "Runner: `python -m research.mom_vol_scale test`.",
    ]

    (OUT / "report.json").write_text(json.dumps(res, indent=2, default=str))
    (OUT / "report.md").write_text("\n".join(md) + "\n")
    print("\n".join(md))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=["wml", "test"])
    a = ap.parse_args()
    if a.stage == "wml":
        stage_wml()
    else:
        stage_test()


if __name__ == "__main__":
    main()
