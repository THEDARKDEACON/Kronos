"""
FinBERT on SEC 8-K text — tests pre-registered in research/PREREGISTRATION.md (stage 3).

Usage (after research.sec_filings index/text, and research.macro_control prices/macro):
  python -m research.finbert_study score   # FinBERT tone per filing (GPU if available; resumable)
  python -m research.finbert_study test    # H3, H4 and the secondary family -> report.md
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
from research.macro_control import _momentum, _p, _z, holm, ols_nw, mondays, universe  # noqa: E402

OUT = EXPERIMENTS_DIR / "finbert"
TEXT_DIR = OUT / "text_v2"
MC = EXPERIMENTS_DIR / "macro_control"
OOS_DIR = EXPERIMENTS_DIR / "kronos_oos" / "kronos_eval"
HORIZON = 5
MIN_NAMES = 20
FULL_START, OOS_START, END = "2010-01-04", "2024-06-03", "2026-11-09"
ALL_ITEMS_FROM = "2024-06-03"


# --- scoring -------------------------------------------------------------------

def stage_score(chunk_filings: int = 4000, token_budget: int = 24000):
    """
    Tone per filing = mean over sentences of P(positive) - P(negative).

    Sentences from many filings are pooled, sorted by token length and batched
    by a token budget (little padding), with fp16 autocast on GPU. Results are
    checkpointed every chunk, so the stage is resumable.
    """
    import torch
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    tone_path = OUT / "tone_v2.parquet"
    done = set(pd.read_parquet(tone_path)["accession"]) if tone_path.exists() else set()
    files = [f for f in sorted(TEXT_DIR.glob("*.json")) if f.stem not in done]
    print(f"{len(done)} scored, {len(files)} to score", flush=True)
    if not files:
        return
    device = "cuda" if torch.cuda.is_available() else "cpu"
    tok = AutoTokenizer.from_pretrained("ProsusAI/finbert")
    model = AutoModelForSequenceClassification.from_pretrained("ProsusAI/finbert").to(device).eval()
    labels = {v.lower(): k for k, v in model.config.id2label.items()}
    i_pos, i_neg = labels["positive"], labels["negative"]

    t0 = pd.Timestamp.now()
    for c in range(0, len(files), chunk_filings):
        chunk = files[c:c + chunk_filings]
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
                # grow the batch while padded size stays within the token budget
                e = b
                while e < len(order) and (e - b + 1) * len(ids[order[e]]) <= token_budget:
                    e += 1
                e = max(e, b + 1)
                idx = order[b:e]
                batch = tok.pad({"input_ids": [ids[k] for k in idx]}, return_tensors="pt").to(device)
                with torch.no_grad(), torch.autocast(device_type=device, dtype=torch.float16, enabled=device == "cuda"):
                    p = torch.softmax(model(**batch).logits.float(), dim=-1)
                scores[idx] = (p[:, i_pos] - p[:, i_neg]).cpu().numpy()
                b = e
        df = pd.DataFrame({"j": owners, "score": scores})
        agg = df.groupby("j")["score"].agg(["mean", "count"])
        rows = []
        for j, f in enumerate(chunk):
            if j in agg.index:
                rows.append({"accession": f.stem, "tone": float(agg.loc[j, "mean"]), "n_sent": int(agg.loc[j, "count"])})
            else:
                rows.append({"accession": f.stem, "tone": np.nan, "n_sent": 0})
        _append(tone_path, rows)
        elapsed = (pd.Timestamp.now() - t0).total_seconds()
        n = c + len(chunk)
        print(f"  scored {n}/{len(files)} ({len(sents)} sentences in chunk; {elapsed:.0f}s, "
              f"~{elapsed / n * (len(files) - n) / 60:.0f} min left)", flush=True)


def _append(path: Path, rows: List[Dict]):
    if not rows:
        return
    new = pd.DataFrame(rows)
    if path.exists():
        new = pd.concat([pd.read_parquet(path), new], ignore_index=True).drop_duplicates("accession", keep="last")
    new.to_parquet(path, index=False)


# --- data assembly -------------------------------------------------------------

def _closes() -> pd.DataFrame:
    long = pd.read_parquet(MC / "closes_long.parquet")
    p = pd.read_parquet(OOS_DIR / "prices.parquet")
    p["timestamps"] = pd.to_datetime(p["timestamps"]).dt.tz_localize(None)
    oos = p.pivot_table(index="timestamps", columns="ticker", values="close")
    # Recent window from the OOS download, history from the long download
    px = oos.combine_first(long).sort_index()
    return px


def _filings_with_tone() -> pd.DataFrame:
    f = pd.read_parquet(OUT / "filings.parquet")
    tone = pd.read_parquet(OUT / "tone_v2.parquet")
    f = f.merge(tone, on="accession", how="inner").dropna(subset=["tone"])
    # acceptanceDateTime is UTC; signal cutoff is 16:00 New York time
    acc = pd.to_datetime(f["accepted"], utc=True).dt.tz_convert("America/New_York")
    # Accepted after 16:00 ET belongs to the next calendar day's cutoff
    eff_day = acc.dt.normalize() + pd.to_timedelta((acc.dt.hour >= 16).astype(int), unit="D")
    f["eff_day"] = eff_day.dt.tz_localize(None)
    f["is_202"] = f["items"].str.contains("2.02", regex=False)
    return f


def _week_tone(f: pd.DataFrame, d: pd.Timestamp, days: int, earnings_only: bool) -> pd.Series:
    """Most recent qualifying filing's tone per ticker with eff_day in (d - days, d]."""
    w = f[(f["eff_day"] > d - pd.Timedelta(days=days)) & (f["eff_day"] <= d)]
    if earnings_only:
        w = w[w["is_202"]]
    return w.sort_values("accepted").groupby("ticker")["tone"].last()


def _rank_resid(y: pd.Series, X: pd.DataFrame) -> pd.Series:
    df = pd.concat([y.rename("y"), X], axis=1).dropna()
    if len(df) < MIN_NAMES:
        return pd.Series(dtype=float)
    r = df.rank(pct=True)
    A = np.column_stack([np.ones(len(r)), r.drop(columns="y").values])
    beta, *_ = np.linalg.lstsq(A, r["y"].values, rcond=None)
    return pd.Series(r["y"].values - A @ beta, index=r.index)


def _ic(s: pd.Series, fwd: pd.Series) -> Optional[float]:
    x = pd.concat([s.rename("s"), fwd.rename("r")], axis=1).dropna()
    if len(x) < MIN_NAMES:
        return None
    return float(x["s"].corr(x["r"], method="spearman"))


def build_weekly() -> pd.DataFrame:
    f = _filings_with_tone()
    px = _closes()
    idx = px.index
    rows = []
    for d in mondays(FULL_START, END):
        i = idx.searchsorted(d, side="right") - 1
        if i < 252 or i + HORIZON >= len(idx):
            continue
        members = [t for t in universe(d) if t in px.columns]
        fwd = (px.iloc[i + HORIZON][members] / px.iloc[i][members] - 1).dropna()
        mom = _momentum(px, members, i)
        rev = -(px.iloc[i][members] / px.iloc[i - 5][members] - 1)
        t7 = _week_tone(f, d, 7, True).reindex(members).dropna()
        t30 = _week_tone(f, d, 30, True).reindex(members).dropna()
        row = {"date": d, "n7": len(t7), "n30": len(t30),
               "ic_h3": _ic(t7, fwd), "ic_30d": _ic(t30, fwd),
               "ic_h4long": _ic(_rank_resid(t7, pd.concat([mom.rename("mom"), rev.rename("rev")], axis=1)), fwd)}
        if d >= pd.Timestamp(OOS_START):
            sig_f = OOS_DIR / "signals" / f"{d.date()}.parquet"
            kron = pd.read_parquet(sig_f)["Score"] if sig_f.exists() else pd.Series(dtype=float)
            X = pd.concat([kron.rename("kronos"), mom.rename("mom"), rev.rename("rev")], axis=1)
            row["ic_h4"] = _ic(_rank_resid(t7, X), fwd)
            tall = _week_tone(f, d, 7, False).reindex(members).dropna()
            row["n_all"] = len(tall)
            row["ic_all_items"] = _ic(tall, fwd)
            # Filter mode: within the static blend's top quintile
            bl = pd.concat([kron.rename("k"), mom.rename("m")], axis=1).dropna()
            if len(bl) >= 50:
                score = bl["k"].rank(pct=True) + bl["m"].rank(pct=True)
                top = score.nlargest(len(score) // 5).index
                if len(t7) >= 2:
                    z = (t7 - t7.mean()) / (t7.std() or 1.0)
                    flagged = [t for t in top if t in z.index and z[t] < -1.5]
                    rest = [t for t in top if t not in flagged]
                    if flagged and rest:
                        row["filter_gap"] = float(fwd.reindex(flagged).mean() - fwd.reindex(rest).mean())
                        row["n_flagged"] = len(flagged)
        rows.append(row)
    return pd.DataFrame(rows).set_index("date")


# --- tests -----------------------------------------------------------------------

def _mean_test(y: pd.Series) -> Dict:
    """Mean of a weekly series with a Newey-West (Bartlett, 4 lags) standard error."""
    y = y.dropna().astype(float)
    n = len(y)
    if n < 3:
        return {"n": n, "mean": float(y.mean()) if n else None, "se": None, "t": None}
    e = (y - y.mean()).values
    s = float(np.sum(e * e))
    for lag in range(1, 5):
        s += 2 * (1 - lag / 5) * float(np.sum(e[lag:] * e[:-lag]))
    se = float(np.sqrt(max(s, 0.0)) / n)
    return {"n": n, "mean": float(y.mean()), "se": se, "t": float(y.mean() / se) if se > 0 else 0.0}


def stage_test():
    wk = build_weekly()
    wk.to_parquet(OUT / "weekly.parquet")
    macro = pd.read_parquet(MC / "macro.parquet")

    res: Dict = {"weeks_total": len(wk)}
    h3 = _mean_test(wk["ic_h3"])
    h3["p_one_sided"] = _p(h3["t"], "greater")
    h3["holds"] = h3["mean"] > 0 and h3["p_one_sided"] < 0.05
    h4 = _mean_test(wk["ic_h4"]) if "ic_h4" in wk else {"n": 0}
    if h4.get("n", 0) >= 3:
        h4["p_one_sided"] = _p(h4["t"], "greater")
        h4["holds"] = h4["mean"] > 0 and h4["p_one_sided"] < 0.05
    res["H3"], res["H4"] = h3, h4

    fam = []
    for name, col in [("H3 30-day window", "ic_30d"), ("All 8-K items, 2024+", "ic_all_items"),
                      ("H4-long: resid on momentum+reversal", "ic_h4long"),
                      ("Filter: flagged minus rest of top quintile", "filter_gap")]:
        if col in wk:
            r = _mean_test(wk[col])
            r["p"] = _p(r["t"], "two") if r.get("t") is not None else 1.0
            fam.append({"test": name, **r})
    j = wk[["ic_h3"]].join(macro[["vix"]], how="inner").dropna()
    if len(j) >= 20:
        r = ols_nw(j["ic_h3"], _z(j["vix"]))
        fam.append({"test": "Tone IC vs VIX (slope per SD)", "n": r["n"], "mean": r["slope"], "se": r["se"],
                    "t": r["t"], "p": _p(r["t"], "two")})
    for row, adj in zip(fam, holm([f["p"] for f in fam])):
        row["p_holm"] = adj
    res["secondary"] = fam

    if h3["holds"] and h4.get("holds"):
        res["decision"] = "H3 and H4 hold: pre-register a fixed FinBERT weight before adding it to the blend"
    elif h3["holds"]:
        res["decision"] = "H3 holds, H4 does not: tone is real but redundant with existing factors; keep the frozen blend"
    else:
        res["decision"] = "H3 fails: filing tone does not predict returns here; keep the frozen blend; FinBERT stays a live-collection experiment"

    res["coverage"] = {"median_names_7d": float(wk["n7"].median()), "weeks_with_h3": int(wk["ic_h3"].notna().sum())}
    (OUT / "report.json").write_text(json.dumps(res, indent=2, default=str))
    _write_md(res)
    print((OUT / "report.md").read_text())


def _fmt(x, f):
    return format(x, f) if x is not None else "n/a"


def _write_md(res: Dict):
    def prim(name, r):
        return (f"| {name} | {r.get('n')} | {_fmt(r.get('mean'), '+.4f')} | {_fmt(r.get('se'), '.4f')} | "
                f"{_fmt(r.get('t'), '+.2f')} | {_fmt(r.get('p_one_sided'), '.3f')} | {'**yes**' if r.get('holds') else 'no'} |")
    md = ["# FinBERT on SEC 8-K text — pre-registered tests", "",
          f"Weekly rank IC vs 5-day forward return; weeks with < {MIN_NAMES} covered names skipped; "
          "Newey-West SE (4 lags). Coverage: median "
          f"{res['coverage']['median_names_7d']:.0f} names/week with an earnings release in the prior 7 days.", "",
          "## Primary", "",
          "| Hypothesis | Weeks | Mean IC | SE | t | p (one-sided) | Holds |", "|---|---|---|---|---|---|---|",
          prim("H3: earnings-release tone predicts returns (2010–2026)", res["H3"]),
          prim("H4: tone adds beyond Kronos, momentum, reversal (2024–2026)", res["H4"]), "",
          f"**Decision:** {res['decision']}", "",
          "## Secondary (exploratory, Holm-adjusted)", "",
          "| Test | Weeks | Mean / slope | SE | t | p | p (Holm) |", "|---|---|---|---|---|---|---|"]
    for f in res["secondary"]:
        md.append(f"| {f['test']} | {f['n']} | {_fmt(f.get('mean'), '+.4f')} | {_fmt(f.get('se'), '.4f')} | "
                  f"{_fmt(f.get('t'), '+.2f')} | {f['p']:.3f} | {f['p_holm']:.3f} |")
    (OUT / "report.md").write_text("\n".join(md) + "\n")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=["score", "test"])
    a = ap.parse_args()
    {"score": stage_score, "test": stage_test}[a.stage]()


if __name__ == "__main__":
    main()
