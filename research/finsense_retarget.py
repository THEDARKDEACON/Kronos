"""
FinSense (AnkitAI) + offline dynamic retargeting — exploratory OOS study.

Reuses the SEC 8-K sentence corpus from research.finbert_study (text_v2).
Does NOT modify the frozen production blend (signals/blend.py FROZEN_SPEC).

Usage:
  python -m research.finsense_retarget score   # FinSense tone per filing (resumable)
  python -m research.finsense_retarget test    # IC tests + excess p.a. report

Dynamic retargeting (offline): each rebalance date, factor weights are the
trailing lookback of settled Spearman ICs for {kronos, momentum, finsense},
converted to IC-IR, floored at 0, shrunk toward equal weight. Factors missing
coverage that week have weight 0 and the rest are renormalized.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))

from config.paths import EXPERIMENTS_DIR  # noqa: E402
from research.macro_control import _momentum, _p, holm, mondays, universe  # noqa: E402
from research.stages_4_6 import nw_mean  # noqa: E402

OUT = EXPERIMENTS_DIR / "finsense_retarget"
FB = EXPERIMENTS_DIR / "finbert"
TEXT_DIR = FB / "text_v2"
OOS_DIR = EXPERIMENTS_DIR / "kronos_oos" / "kronos_eval"
DAILY_DIR = EXPERIMENTS_DIR / "daily" / "signals"
MC = EXPERIMENTS_DIR / "macro_control"

FINSENSE_MODEL = "AnkitAI/FinSense-ModernBERT-Financial-News-Sentiment-Analysis"
OOS_START, OOS_END = "2024-06-03", "2026-11-09"
DAILY_END = "2026-11-13"
MIN_NAMES = 20
TRAIL = 8
SHRINK_PRIOR = 26
TONE_WINDOW_DAYS = 7


# --- scoring -------------------------------------------------------------------

def stage_score(chunk_filings: int = 2000, token_budget: int = 24000):
    """Tone = mean over sentences of P(positive) - P(negative). Resumable."""
    import torch
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    tone_path = OUT / "tone_finsense.parquet"
    OUT.mkdir(parents=True, exist_ok=True)
    done = set(pd.read_parquet(tone_path)["accession"]) if tone_path.exists() else set()
    files = [f for f in sorted(TEXT_DIR.glob("*.json")) if f.stem not in done]
    print(f"FinSense model={FINSENSE_MODEL}", flush=True)
    print(f"{len(done)} scored, {len(files)} to score", flush=True)
    if not files:
        return

    device = "cuda" if torch.cuda.is_available() else "cpu"
    tok = AutoTokenizer.from_pretrained(FINSENSE_MODEL)
    model = AutoModelForSequenceClassification.from_pretrained(FINSENSE_MODEL).to(device).eval()
    labels = {str(v).lower(): int(k) for k, v in model.config.id2label.items()}
    i_pos, i_neg = labels["positive"], labels["negative"]

    t0 = pd.Timestamp.now()
    for c in range(0, len(files), chunk_filings):
        chunk = files[c : c + chunk_filings]
        owners, sents = [], []
        for j, f in enumerate(chunk):
            for s_ in json.loads(f.read_text())["sentences"]:
                owners.append(j)
                sents.append(s_)
        scores = np.full(len(sents), np.nan)
        if sents:
            ids = tok(sents, truncation=True, max_length=128)["input_ids"]
            order = np.argsort([len(x) for x in ids])
            b = 0
            while b < len(order):
                e = b
                while e < len(order) and (e - b + 1) * len(ids[order[e]]) <= token_budget:
                    e += 1
                e = max(e, b + 1)
                idx = order[b:e]
                batch = tok.pad({"input_ids": [ids[k] for k in idx]}, return_tensors="pt")
                # DistilBERT/ModernBERT: drop token_type_ids if the tokenizer emitted them
                batch = {
                    k: v.to(device)
                    for k, v in batch.items()
                    if k in ("input_ids", "attention_mask")
                }
                with torch.no_grad(), torch.autocast(
                    device_type=device, dtype=torch.float16, enabled=(device == "cuda")
                ):
                    p = torch.softmax(model(**batch).logits.float(), dim=-1)
                scores[idx] = (p[:, i_pos] - p[:, i_neg]).cpu().numpy()
                b = e
        df = pd.DataFrame({"j": owners, "score": scores})
        agg = df.groupby("j")["score"].agg(["mean", "count"])
        rows = []
        for j, f in enumerate(chunk):
            if j in agg.index:
                rows.append(
                    {
                        "accession": f.stem,
                        "tone": float(agg.loc[j, "mean"]),
                        "n_sent": int(agg.loc[j, "count"]),
                    }
                )
            else:
                rows.append({"accession": f.stem, "tone": np.nan, "n_sent": 0})
        _append(tone_path, rows)
        elapsed = (pd.Timestamp.now() - t0).total_seconds()
        n = c + len(chunk)
        print(
            f"  scored {n}/{len(files)} ({len(sents)} sentences; {elapsed:.0f}s, "
            f"~{elapsed / n * (len(files) - n) / 60:.0f} min left)",
            flush=True,
        )


def _append(path: Path, rows: List[Dict]):
    if not rows:
        return
    new = pd.DataFrame(rows)
    if path.exists():
        new = pd.concat([pd.read_parquet(path), new], ignore_index=True).drop_duplicates(
            "accession", keep="last"
        )
    new.to_parquet(path, index=False)


# --- data helpers --------------------------------------------------------------

def _closes() -> pd.DataFrame:
    long = pd.read_parquet(MC / "closes_long.parquet")
    p = pd.read_parquet(OOS_DIR / "prices.parquet")
    p["timestamps"] = pd.to_datetime(p["timestamps"]).dt.tz_localize(None)
    oos = p.pivot_table(index="timestamps", columns="ticker", values="close")
    return oos.combine_first(long).sort_index()


def _filings_with_tone(tone_path: Path) -> pd.DataFrame:
    f = pd.read_parquet(FB / "filings.parquet")
    tone = pd.read_parquet(tone_path)
    f = f.merge(tone, on="accession", how="inner").dropna(subset=["tone"])
    acc = pd.to_datetime(f["accepted"], utc=True).dt.tz_convert("America/New_York")
    eff_day = acc.dt.normalize() + pd.to_timedelta((acc.dt.hour >= 16).astype(int), unit="D")
    f["eff_day"] = eff_day.dt.tz_localize(None)
    f["is_202"] = f["items"].str.contains("2.02", regex=False)
    return f


def _tone_cs(f: pd.DataFrame, d: pd.Timestamp, days: int = TONE_WINDOW_DAYS) -> pd.Series:
    w = f[(f["eff_day"] > d - pd.Timedelta(days=days)) & (f["eff_day"] <= d) & f["is_202"]]
    return w.sort_values("accepted").groupby("ticker")["tone"].last()


def _ic(s: pd.Series, fwd: pd.Series) -> Optional[float]:
    x = pd.concat([s.rename("s"), fwd.rename("r")], axis=1).dropna()
    if len(x) < MIN_NAMES:
        return None
    return float(x["s"].corr(x["r"], method="spearman"))


def _rank_blend(parts: Dict[str, pd.Series], weights: Dict[str, float]) -> pd.Series:
    cols = {}
    for name, s in parts.items():
        w = weights.get(name, 0.0)
        if w <= 0 or s is None or s.empty:
            continue
        cols[name] = s.rank(pct=True) * w
    if not cols:
        return pd.Series(dtype=float)
    df = pd.DataFrame(cols).dropna(how="any")
    if df.empty:
        return pd.Series(dtype=float)
    return df.sum(axis=1)


def _dynamic_weights(
    history: Dict[str, List[float]],
    factors: Sequence[str],
    trail: int = TRAIL,
    shrink_prior: int = SHRINK_PRIOR,
) -> Dict[str, float]:
    """IC-IR weights shrunk toward equal among factors with enough history."""
    stats = {}
    for f in factors:
        xs = [x for x in history.get(f, []) if x is not None and np.isfinite(x)][-trail:]
        if len(xs) < max(3, trail // 2):
            continue
        mu, sd = float(np.mean(xs)), float(np.std(xs, ddof=1)) if len(xs) > 1 else 0.0
        ir = mu / sd if sd > 1e-8 else (mu if mu > 0 else 0.0)
        stats[f] = max(ir, 0.0)
    if not stats:
        eq = 1.0 / len(factors)
        return {f: eq for f in factors}
    raw = np.array([stats[f] for f in stats], dtype=float)
    if raw.sum() <= 0:
        eq = 1.0 / len(stats)
        w = {f: eq for f in stats}
    else:
        w = {f: float(stats[f] / raw.sum()) for f in stats}
    n = min(len(history.get(next(iter(stats)), [])), trail)
    lam = n / (n + shrink_prior)
    eq = 1.0 / len(w)
    out = {f: (1 - lam) * eq + lam * w[f] for f in w}
    # Factors with no stats get 0; renormalize over active only
    tot = sum(out.values())
    return {f: out.get(f, 0.0) / tot for f in factors}


def _scheme(ports: List[Dict], hold: int, cost: float, periods_per_year: float) -> Dict:
    series = []
    for start in range(hold):
        held, prev_w, out = None, {}, []
        for k, p in enumerate(ports):
            c = 0.0
            if held is None or (k - start) % hold == 0:
                held = p["top"]
                new_w = {t: 1 / len(held) for t in held}
                c = cost * sum(abs(new_w.get(t, 0) - prev_w.get(t, 0)) for t in set(new_w) | set(prev_w))
                prev_w = new_w
            r = p["fwd"]
            alive = [t for t in held if t in r.index]
            out.append((r.reindex(alive).mean() - r.mean()) - c if alive else np.nan)
        series.append(pd.Series(out, index=[p["date"] for p in ports]))
    net = pd.concat(series, axis=1).mean(axis=1)
    return {
        "ann": float(net.mean() * periods_per_year),
        "mean": float(net.mean()),
        "n": int(net.notna().sum()),
    }


# --- panel builders ------------------------------------------------------------

def _build_weekly_ports(
    filings: pd.DataFrame,
    mode: str,
) -> Tuple[List[Dict], pd.DataFrame, List[Dict]]:
    """
    mode: static50 | static_eq3 | dynamic
    Returns ports, ic_frame, weight_log
    """
    px = _closes()
    idx = px.index
    hist: Dict[str, List[float]] = {"kronos": [], "momentum": [], "finsense": []}
    ports, rows, wlog = [], [], []
    factors = ("kronos", "momentum", "finsense")

    for d in mondays(OOS_START, OOS_END):
        i = idx.searchsorted(d, side="right") - 1
        sig_f = OOS_DIR / "signals" / f"{d.date()}.parquet"
        if i < 252 or i + 5 >= len(idx) or not sig_f.exists():
            continue
        names = [t for t in universe(d) if t in px.columns]
        kron = pd.read_parquet(sig_f)["Score"].reindex(names)
        mom = _momentum(px, names, i)
        tone = _tone_cs(filings, d).reindex(names)
        fwd = (px.iloc[i + 5][names] / px.iloc[i][names] - 1).dropna()

        parts = {"kronos": kron.dropna(), "momentum": mom.dropna(), "finsense": tone.dropna()}
        if mode == "static50":
            weights = {"kronos": 0.5, "momentum": 0.5, "finsense": 0.0}
        elif mode == "static_eq3":
            # equal among factors with coverage this week
            active = [f for f in factors if len(parts[f]) >= MIN_NAMES]
            if "kronos" not in active or "momentum" not in active:
                continue
            if "finsense" not in active:
                weights = {"kronos": 0.5, "momentum": 0.5, "finsense": 0.0}
            else:
                weights = {f: 1 / 3 for f in factors}
        else:  # dynamic
            weights = _dynamic_weights(hist, factors)
            # need at least kronos+mom present
            if weights.get("kronos", 0) + weights.get("momentum", 0) <= 0:
                weights = {"kronos": 0.5, "momentum": 0.5, "finsense": 0.0}

        # drop finsense from blend if sparse this week
        if len(parts["finsense"]) < MIN_NAMES:
            w_fs = weights.get("finsense", 0.0)
            weights = {**weights, "finsense": 0.0}
            rem = weights["kronos"] + weights["momentum"]
            if rem > 0 and w_fs > 0:
                weights["kronos"] += w_fs * (weights["kronos"] / rem)
                weights["momentum"] += w_fs * (weights["momentum"] / rem)

        score = _rank_blend(parts, weights)
        if len(score) < 50:
            continue
        top = list(score.reindex(fwd.index).dropna().nlargest(max(len(fwd) // 5, 1)).index)
        ports.append({"date": d, "top": top, "fwd": fwd})
        wlog.append({"date": d, **{f"w_{k}": weights.get(k, 0.0) for k in factors}})

        # settle component ICs for next week's dynamic weights
        row = {"date": d}
        for name, s in parts.items():
            ic = _ic(s, fwd)
            row[f"ic_{name}"] = ic
            if ic is not None:
                hist[name].append(ic)
        row["ic_blend"] = _ic(score, fwd)
        rows.append(row)

    return ports, pd.DataFrame(rows).set_index("date"), wlog


def _build_daily_ports(filings: pd.DataFrame, mode: str) -> Tuple[List[Dict], pd.DataFrame, List[Dict]]:
    px = _closes()
    idx = px.index
    days = sorted(pd.Timestamp(f.stem) for f in DAILY_DIR.glob("*.parquet"))
    days = [d for d in days if pd.Timestamp(OOS_START) <= d <= pd.Timestamp(DAILY_END)]
    hist: Dict[str, List[float]] = {"kronos": [], "momentum": [], "finsense": []}
    ports, rows, wlog = [], [], []
    factors = ("kronos", "momentum", "finsense")

    for d in days:
        i = idx.searchsorted(d, side="right") - 1
        if i < 252 or i + 1 >= len(idx):
            continue
        sig = pd.read_parquet(DAILY_DIR / f"{d.date()}.parquet")
        if "Score5" not in sig.columns:
            continue
        names = [t for t in universe(d) if t in px.columns and t in sig.index]
        kron = sig.loc[names, "Score5"]
        mom = _momentum(px, names, i)
        tone = _tone_cs(filings, d).reindex(names)
        fwd = (px.iloc[i + 1][names] / px.iloc[i][names] - 1).dropna()

        parts = {"kronos": kron.dropna(), "momentum": mom.dropna(), "finsense": tone.dropna()}
        if mode == "static50":
            weights = {"kronos": 0.5, "momentum": 0.5, "finsense": 0.0}
        elif mode == "static_eq3":
            if len(parts["finsense"]) >= MIN_NAMES:
                weights = {f: 1 / 3 for f in factors}
            else:
                weights = {"kronos": 0.5, "momentum": 0.5, "finsense": 0.0}
        else:
            weights = _dynamic_weights(hist, factors)
            if weights.get("kronos", 0) + weights.get("momentum", 0) <= 0:
                weights = {"kronos": 0.5, "momentum": 0.5, "finsense": 0.0}
            if len(parts["finsense"]) < MIN_NAMES:
                w_fs = weights.get("finsense", 0.0)
                weights = {**weights, "finsense": 0.0}
                rem = weights["kronos"] + weights["momentum"]
                if rem > 0 and w_fs > 0:
                    weights["kronos"] += w_fs * (weights["kronos"] / rem)
                    weights["momentum"] += w_fs * (weights["momentum"] / rem)

        score = _rank_blend(parts, weights)
        if len(score) < 50:
            continue
        n_top = max(int(score.reindex(fwd.index).notna().sum()) // 5, 1)
        top = list(score.reindex(fwd.index).dropna().nlargest(n_top).index)
        ports.append({"date": d, "top": top, "fwd": fwd})
        wlog.append({"date": d, **{f"w_{k}": weights.get(k, 0.0) for k in factors}})

        row = {"date": d}
        for name, s in parts.items():
            ic = _ic(s, fwd)
            row[f"ic_{name}"] = ic
            if ic is not None:
                hist[name].append(ic)
        row["ic_blend"] = _ic(score, fwd)
        rows.append(row)

    return ports, pd.DataFrame(rows).set_index("date"), wlog


def _excess_table(ports: List[Dict], grid: str) -> Dict:
    """grid: weekly -> holds 1 and 4 weeks; daily -> holds 1, 5, 20 sessions."""
    out = {}
    if grid == "weekly":
        specs = [("weekly", 1, 52), ("every_4_weeks", 4, 52)]
        ppy_label = "weeks"
    else:
        specs = [("daily", 1, 252), ("weekly_5d", 5, 252), ("every_20_sessions", 20, 252)]
        ppy_label = "sessions"
    for cost in (0.0005, 0.0010):
        key = f"{int(cost * 1e4)}bps"
        out[key] = {}
        for name, hold, ppy in specs:
            out[key][name] = _scheme(ports, hold, cost, ppy)
        out[key]["n"] = len(ports)
        out[key]["grid"] = ppy_label
    return out


# --- test stage ----------------------------------------------------------------

def stage_test():
    tone_path = OUT / "tone_finsense.parquet"
    if not tone_path.exists():
        raise SystemExit(f"missing {tone_path}; run: python -m research.finsense_retarget score")

    filings = _filings_with_tone(tone_path)
    print(f"filings with FinSense tone: {len(filings)}", flush=True)

    # --- tone IC diagnostics (FinSense vs prior FinBERT decision) ---
    px = _closes()
    idx = px.index
    tone_rows = []
    for d in mondays(OOS_START, OOS_END):
        i = idx.searchsorted(d, side="right") - 1
        if i < 252 or i + 5 >= len(idx):
            continue
        names = [t for t in universe(d) if t in px.columns]
        fwd = (px.iloc[i + 5][names] / px.iloc[i][names] - 1).dropna()
        t7 = _tone_cs(filings, d).reindex(names).dropna()
        mom = _momentum(px, names, i)
        rev = -(px.iloc[i][names] / px.iloc[i - 5][names] - 1)
        row = {"date": d, "n7": len(t7), "ic_tone": _ic(t7, fwd)}
        sig_f = OOS_DIR / "signals" / f"{d.date()}.parquet"
        if sig_f.exists() and len(t7) >= MIN_NAMES:
            kron = pd.read_parquet(sig_f)["Score"]
            # residual tone on kronos+mom+rev ranks
            X = pd.concat([kron.rename("k"), mom.rename("m"), rev.rename("r")], axis=1)
            df = pd.concat([t7.rename("y"), X], axis=1).dropna()
            if len(df) >= MIN_NAMES:
                r = df.rank(pct=True)
                A = np.column_stack([np.ones(len(r)), r[["k", "m", "r"]].values])
                beta, *_ = np.linalg.lstsq(A, r["y"].values, rcond=None)
                resid = pd.Series(r["y"].values - A @ beta, index=r.index)
                row["ic_tone_resid"] = _ic(resid, fwd)
        tone_rows.append(row)
    tone_ic = pd.DataFrame(tone_rows).set_index("date")

    h_tone = nw_mean(tone_ic["ic_tone"].dropna(), lags=4)
    h_tone["p"] = _p(h_tone["t"], "greater") if h_tone.get("t") is not None else 1.0
    h_tone["holds"] = h_tone["mean"] is not None and h_tone["mean"] > 0 and h_tone["p"] < 0.05
    h_resid = nw_mean(tone_ic["ic_tone_resid"].dropna(), lags=4) if tone_ic["ic_tone_resid"].notna().any() else {}
    if h_resid.get("t") is not None:
        h_resid["p"] = _p(h_resid["t"], "greater")
        h_resid["holds"] = h_resid["mean"] > 0 and h_resid["p"] < 0.05

    modes = ["static50", "static_eq3", "dynamic"]
    results: Dict = {
        "model": FINSENSE_MODEL,
        "oos": [OOS_START, OOS_END],
        "trail": TRAIL,
        "tone_ic": h_tone,
        "tone_resid_ic": h_resid,
        "tone_coverage_median": float(tone_ic["n7"].median()),
        "schemes": {},
    }

    for mode in modes:
        print(f"building weekly ports: {mode}", flush=True)
        w_ports, w_ic, w_wlog = _build_weekly_ports(filings, mode)
        print(f"building daily ports: {mode}", flush=True)
        d_ports, d_ic, d_wlog = _build_daily_ports(filings, mode)
        entry = {
            "weekly_excess": _excess_table(w_ports, "weekly"),
            "daily_excess": _excess_table(d_ports, "daily"),
            "weekly_ic_mean": {
                c: float(w_ic[c].mean()) for c in w_ic.columns if c.startswith("ic_")
            },
            "daily_ic_mean": {
                c: float(d_ic[c].mean()) for c in d_ic.columns if c.startswith("ic_")
            },
            "n_weekly": len(w_ports),
            "n_daily": len(d_ports),
        }
        if mode == "dynamic":
            ww = pd.DataFrame(w_wlog)
            dd = pd.DataFrame(d_wlog)
            entry["mean_weights_weekly"] = {
                c: float(ww[c].mean()) for c in ww.columns if c.startswith("w_")
            }
            entry["mean_weights_daily"] = {
                c: float(dd[c].mean()) for c in dd.columns if c.startswith("w_")
            }
            ww.to_parquet(OUT / "weights_weekly_dynamic.parquet", index=False)
            dd.to_parquet(OUT / "weights_daily_dynamic.parquet", index=False)
        results["schemes"][mode] = entry
        w_ic.to_parquet(OUT / f"ic_weekly_{mode}.parquet")
        d_ic.to_parquet(OUT / f"ic_daily_{mode}.parquet")

    # Decision vs frozen: does dynamic or FinSense-equal beat static50 at 5bps on weekly & 4-week?
    base_w = results["schemes"]["static50"]["weekly_excess"]["5bps"]
    dyn_w = results["schemes"]["dynamic"]["weekly_excess"]["5bps"]
    eq_w = results["schemes"]["static_eq3"]["weekly_excess"]["5bps"]
    base_d = results["schemes"]["static50"]["daily_excess"]["5bps"]
    dyn_d = results["schemes"]["dynamic"]["daily_excess"]["5bps"]

    better = []
    if dyn_w["weekly"]["ann"] > base_w["weekly"]["ann"]:
        better.append("dynamic>static50 weekly")
    if dyn_w["every_4_weeks"]["ann"] > base_w["every_4_weeks"]["ann"]:
        better.append("dynamic>static50 4-week")
    if eq_w["weekly"]["ann"] > base_w["weekly"]["ann"]:
        better.append("eq3>static50 weekly")
    if not h_tone.get("holds"):
        decision = (
            "FinSense 8-K tone IC does not hold OOS; keep frozen 50/50 Kronos+momentum; "
            "dynamic retargeting is exploratory only"
        )
    elif better and dyn_w["every_4_weeks"]["ann"] >= base_w["every_4_weeks"]["ann"]:
        decision = (
            "FinSense tone IC holds and dynamic/eq weights look competitive on net excess — "
            "pre-register a fixed rule before touching FROZEN_SPEC"
        )
    else:
        decision = (
            "FinSense may have tone IC but does not clearly beat frozen 50/50 on net excess; "
            "keep FROZEN_SPEC"
        )
    results["decision"] = decision
    results["comparison_notes"] = better

    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "report.json").write_text(json.dumps(results, indent=2, default=str))
    _write_md(results)
    print((OUT / "report.md").read_text())


def _fmt_pct(x):
    return "n/a" if x is None else f"{x:+.2%}"


def _fmt(x, f):
    return format(x, f) if x is not None else "n/a"


def _write_md(res: Dict):
    ht = res["tone_ic"]
    hr = res.get("tone_resid_ic") or {}
    md = [
        "# FinSense + dynamic retargeting (offline OOS)",
        "",
        f"Model: `{res['model']}`",
        f"Window: {res['oos'][0]} .. {res['oos'][1]} (daily signals through {DAILY_END}).",
        f"Tone coverage: median {res['tone_coverage_median']:.0f} names/week with Item 2.02 in prior {TONE_WINDOW_DAYS}d.",
        f"Dynamic weights: trailing {res['trail']} settled ICs → IC-IR, shrink prior {SHRINK_PRIOR}, floor at 0.",
        "",
        "## FinSense tone IC (weekly, 5-day forward)",
        "",
        "| Test | n | Mean | SE | t | p (one-sided) | Holds |",
        "|---|---|---|---|---|---|---|",
        f"| Tone IC | {ht.get('n')} | {_fmt(ht.get('mean'), '+.4f')} | {_fmt(ht.get('se'), '.4f')} | "
        f"{_fmt(ht.get('t'), '+.2f')} | {_fmt(ht.get('p'), '.3f')} | {'**yes**' if ht.get('holds') else 'no'} |",
    ]
    if hr.get("n"):
        md.append(
            f"| Tone residual IC (vs Kronos+mom+rev) | {hr.get('n')} | {_fmt(hr.get('mean'), '+.4f')} | "
            f"{_fmt(hr.get('se'), '.4f')} | {_fmt(hr.get('t'), '+.2f')} | {_fmt(hr.get('p'), '.3f')} | "
            f"{'**yes**' if hr.get('holds') else 'no'} |"
        )

    md += ["", "## Net excess p.a. (top quintile − equal-weight universe)", ""]

    for mode, label in (
        ("static50", "Frozen-like static 50/50 Kronos+momentum"),
        ("static_eq3", "Static equal Kronos+momentum+FinSense (when covered)"),
        ("dynamic", "Dynamic retargeting (trailing IC-IR weights)"),
    ):
        s = res["schemes"][mode]
        md += [f"### {label}", "", f"n_weekly={s['n_weekly']}, n_daily={s['n_daily']}", ""]
        # weekly grid table
        md += [
            "Weekly signal grid:",
            "",
            "| Cost | Weekly rebalance | Every 4 weeks |",
            "|---|---|---|",
        ]
        for cost in ("5bps", "10bps"):
            e = s["weekly_excess"][cost]
            md.append(
                f"| {cost} | {_fmt_pct(e['weekly']['ann'])} | {_fmt_pct(e['every_4_weeks']['ann'])} |"
            )
        md += [
            "",
            "Daily signal grid:",
            "",
            "| Cost | Daily | Weekly (5 sessions) | ~Monthly (20 sessions) |",
            "|---|---|---|---|",
        ]
        for cost in ("5bps", "10bps"):
            e = s["daily_excess"][cost]
            md.append(
                f"| {cost} | {_fmt_pct(e['daily']['ann'])} | {_fmt_pct(e['weekly_5d']['ann'])} | "
                f"{_fmt_pct(e['every_20_sessions']['ann'])} |"
            )
        md.append("")
        if mode == "dynamic":
            mw = s.get("mean_weights_weekly", {})
            md += [
                "Mean dynamic weights (weekly grid): "
                + ", ".join(f"{k}={v:.2f}" for k, v in mw.items()),
                "",
            ]

    # comparison snapshot at 5bps
    md += ["## Snapshot at 5 bps", "", "| Scheme | Weekly grid: weekly | Weekly grid: 4-week | Daily grid: daily | Daily grid: 20-sess |",
           "|---|---|---|---|---|"]
    for mode in ("static50", "static_eq3", "dynamic"):
        s = res["schemes"][mode]
        w, d = s["weekly_excess"]["5bps"], s["daily_excess"]["5bps"]
        md.append(
            f"| {mode} | {_fmt_pct(w['weekly']['ann'])} | {_fmt_pct(w['every_4_weeks']['ann'])} | "
            f"{_fmt_pct(d['daily']['ann'])} | {_fmt_pct(d['every_20_sessions']['ann'])} |"
        )
    md += ["", f"**Decision:** {res['decision']}", ""]
    if res.get("comparison_notes"):
        md += ["Notes: " + "; ".join(res["comparison_notes"]), ""]

    (OUT / "report.md").write_text("\n".join(md) + "\n")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=["score", "test"])
    a = ap.parse_args()
    if a.stage == "score":
        stage_score()
    else:
        stage_test()


if __name__ == "__main__":
    main()
