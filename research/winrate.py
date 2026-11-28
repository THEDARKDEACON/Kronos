"""
Stage 10 (research/PREREGISTRATION.md): win rate and gains, steps A–D.

Usage (resumable; outputs under $KRONOS_STATE_DIR/experiments/winrate/):
  python -m research.winrate holdout_universe   # S&P 400/600 members archived on/before 2024-06-03
  python -m research.winrate holdout_prices     # OHLCV, shares, IJH/IJR/SPY
  python -m research.winrate holdout_signals    # Kronos-small Mondays (laptop GPU, ~11 h)
  python -m research.winrate ab                 # steps A and B on the S&P 500 window
  python -m research.winrate holdout            # step C
  python -m research.winrate meta               # step D
"""

from __future__ import annotations

import argparse
import io
import json
import math
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))

from config.paths import EXPERIMENTS_DIR  # noqa: E402

OUT = EXPERIMENTS_DIR / "winrate"
HOLD = OUT / "holdout"
OOS_DIR = EXPERIMENTS_DIR / "kronos_oos" / "kronos_eval"
START, END = "2024-06-03", "2026-11-09"
COST = 0.0005
HOLD_WEEKS = 4
INDEXES = {"sp400": ("List_of_S%26P_400_companies", "IJH"), "sp600": ("List_of_S%26P_600_companies", "IJR")}
UA = {"User-Agent": "Mozilla/5.0 (research client)"}


def mondays() -> List[pd.Timestamp]:
    return list(pd.date_range(START, END, freq="W-MON"))


# --- holdout data ----------------------------------------------------------------

def stage_holdout_universe():
    """Static membership from the last Wayback snapshot of each Wikipedia list on/before 2024-06-03."""
    import requests
    raw = HOLD / "raw"
    raw.mkdir(parents=True, exist_ok=True)
    out = {}
    for key, (page, _) in INDEXES.items():
        url = f"en.wikipedia.org/wiki/{page}"
        cdx = requests.get("https://web.archive.org/cdx/search/cdx",
                           params={"url": url, "to": "20240603", "output": "json", "limit": "-1",
                                   "filter": "statuscode:200"}, headers=UA, timeout=60).json()
        if len(cdx) < 2:
            raise SystemExit(f"no archived snapshot for {url}")
        ts = cdx[-1][1]
        html = requests.get(f"https://web.archive.org/web/{ts}id_/https://{url}", headers=UA, timeout=60).text
        (raw / f"{key}_{ts}.html").write_text(html)
        tables = pd.read_html(io.StringIO(html))
        tbl = next(t for t in tables if any("symbol" in str(c).lower() for c in t.columns))
        sym = next(c for c in tbl.columns if "symbol" in str(c).lower())
        sec = next((c for c in tbl.columns if "sector" in str(c).lower()), None)
        df = pd.DataFrame({"Ticker": tbl[sym].astype(str).str.strip().str.replace(".", "-", regex=False),
                           "Sector": tbl[sec].astype(str).str.strip() if sec is not None else "Unknown"})
        df = df[df["Ticker"].str.match(r"^[A-Z][A-Z0-9-]*$")].drop_duplicates("Ticker")
        df["index"] = key
        df["snapshot"] = ts
        out[key] = df
        print(f"{key}: snapshot {ts}, {len(df)} members, {df['Sector'].nunique()} sectors", flush=True)
        time.sleep(2)
    uni = pd.concat(out.values(), ignore_index=True)
    uni.to_parquet(HOLD / "universe.parquet", index=False)


def stage_holdout_prices():
    import yfinance as yf
    from concurrent.futures import ThreadPoolExecutor, as_completed
    from research.spy_cap_eval import _fetch_shares

    uni = pd.read_parquet(HOLD / "universe.parquet")
    tickers = sorted(uni["Ticker"].unique())
    start = (pd.Timestamp(START) - pd.offsets.BDay(460)).strftime("%Y-%m-%d")
    frames = []
    for i in range(0, len(tickers), 100):
        part = tickers[i:i + 100]
        raw = yf.download(part, start=start, auto_adjust=True, progress=False, group_by="ticker", threads=True)
        for t in part:
            try:
                df = raw[t].dropna(subset=["Close"])
            except Exception:
                continue
            if df.empty:
                continue
            df = df.rename(columns=str.lower).reset_index().rename(columns={"Date": "timestamps"})
            df["ticker"] = t
            frames.append(df[["ticker", "timestamps", "open", "high", "low", "close", "volume"]])
        print(f"  prices {min(i + 100, len(tickers))}/{len(tickers)}", flush=True)
    prices = pd.concat(frames, ignore_index=True)
    prices["timestamps"] = pd.to_datetime(prices["timestamps"]).dt.tz_localize(None)
    prices.to_parquet(HOLD / "prices.parquet", index=False)
    print(f"prices: {prices['ticker'].nunique()} of {len(tickers)} tickers", flush=True)

    etf = yf.download(["SPY", "IJH", "IJR"], start=start, auto_adjust=True, progress=False)["Close"]
    etf.index = pd.to_datetime(etf.index).tz_localize(None)
    etf.to_parquet(HOLD / "benchmarks.parquet")

    shares = {}
    with ThreadPoolExecutor(max_workers=8) as ex:
        futs = {ex.submit(_fetch_shares, t): t for t in prices["ticker"].unique()}
        for k, fut in enumerate(as_completed(futs)):
            s = fut.result()
            if s is not None and len(s):
                shares[futs[fut]] = s
            if (k + 1) % 100 == 0:
                print(f"  shares {k + 1}/{len(futs)}", flush=True)
    pd.DataFrame(shares).sort_index().to_parquet(HOLD / "shares.parquet")
    print(f"shares: {len(shares)} tickers", flush=True)


def stage_holdout_signals():
    """Kronos-small Mondays for the holdout universe, same settings and code path as the S&P 500 run."""
    from strategy.kronos_alpha import KronosAlphaGenerator
    p = pd.read_parquet(HOLD / "prices.parquet")
    data = {t: g.drop(columns="ticker").sort_values("timestamps").reset_index(drop=True) for t, g in p.groupby("ticker")}
    sig_dir = HOLD / "signals"
    sig_dir.mkdir(parents=True, exist_ok=True)
    gen = KronosAlphaGenerator(model_size="small", sample_count=10, temperature=1.0, top_p=0.9)
    gen.batch_size = 64
    todo = [d for d in mondays() if not (sig_dir / f"{d.date()}.parquet").exists()]
    print(f"{len(mondays()) - len(todo)} done, {len(todo)} to generate", flush=True)
    t0 = time.time()
    for k, d in enumerate(todo):
        cut = {}
        for t in sorted(data):
            df = data[t][data[t]["timestamps"] <= d]
            if len(df) >= 400:
                cut[t] = df.iloc[-400:].reset_index(drop=True)
        sig = gen.generate_signals(cut, lookback=400, pred_len=5, as_of_date=d.strftime("%Y-%m-%d"))
        sig.to_parquet(sig_dir / f"{d.date()}.parquet")
        rate = (time.time() - t0) / (k + 1)
        print(f"{d.date()} {len(sig)} names ({rate:.0f}s/date, ~{rate * (len(todo) - k - 1) / 3600:.1f} h left)", flush=True)


# --- engine: universes, constructions, evaluation -----------------------------------

class Universe:
    """Everything a construction needs on one universe, indexed by signal Monday."""

    def __init__(self, name, px, mcap, bench, members_fn, sector_fn, signal_fn):
        self.name, self.px, self.mcap, self.bench = name, px, mcap, bench
        self.members_fn, self.sector_fn, self.signal_fn = members_fn, sector_fn, signal_fn
        self.idx = px.index

    def row(self, d) -> int:
        return int(self.idx.searchsorted(d, side="right") - 1)

    def snapshot(self, d) -> Optional[pd.DataFrame]:
        """Per-name frame at Monday d: kronos, mom, blend, mcap, sector (names with all fields)."""
        from research.macro_control import _momentum
        i = self.row(d)
        sig = self.signal_fn(d)
        if i < 252 or sig is None or sig.empty:
            return None
        names = [t for t in self.members_fn(d) if t in self.px.columns]
        mom = _momentum(self.px, names, i)
        df = pd.DataFrame({"kronos": sig["Score"].reindex(names), "mom": mom.reindex(names),
                           "mcap": self.mcap.iloc[i].reindex(names), "sector": self.sector_fn(d).reindex(names)})
        df["sector"] = df["sector"].fillna("Unknown")
        df = df.dropna(subset=["kronos", "mom", "mcap"])
        df = df[df["mcap"] > 0]
        if len(df) < 50:
            return None
        df["k_pct"] = df["kronos"].rank(pct=True)
        df["m_pct"] = df["mom"].rank(pct=True)
        df["blend"] = df["k_pct"] + df["m_pct"]
        return df


def buckets(df: pd.DataFrame) -> pd.Series:
    """Sector x size tercile within sector (a sector with < 3 names is one bucket)."""
    def tercile(g):
        if len(g) < 3:
            return pd.Series(0, index=g.index)
        return pd.qcut(g["mcap"].rank(method="first"), 3, labels=False)
    terc = df.groupby("sector", group_keys=False).apply(tercile)
    return df["sector"].astype(str) + "|" + terc.astype(int).astype(str)


def w_baseline(df: pd.DataFrame) -> pd.Series:
    top = df["blend"].nlargest(len(df) // 5).index
    return pd.Series(1.0 / len(top), index=top)


def w_bucketed(df: pd.DataFrame, q: float = 0.20, agreement: bool = False,
               score: Optional[pd.Series] = None, equal_within: bool = False) -> pd.Series:
    """
    Step A (agreement=False, q=0.2) and step B (agreement=True): within each
    sector x size bucket pick ceil(q * n) names, cap-weighted, buckets at their
    share of universe market cap. `score` overrides the ranking (step D).
    """
    b = buckets(df)
    rank_by = score.reindex(df.index) if score is not None else df["blend"]
    agree = (df["k_pct"] >= 2 / 3) & (df["m_pct"] >= 2 / 3)
    total = df["mcap"].sum()
    out = {}
    for key, idx in b.groupby(b).groups.items():
        g = df.loc[idx]
        k = max(1, math.ceil(q * len(g)))
        order = rank_by.loc[idx].sort_values(ascending=False)
        if agreement:
            first = [t for t in order.index if agree.loc[t]]
            order_idx = first + [t for t in order.index if t not in set(first)]
        else:
            order_idx = list(order.index)
        pick = order_idx[:k]
        bw = g["mcap"].sum() / total
        cw = (pd.Series(1.0 / len(pick), index=pick) if equal_within
              else g.loc[pick, "mcap"] / g.loc[pick, "mcap"].sum())
        for t, w in cw.items():
            out[t] = out.get(t, 0.0) + bw * w
    return pd.Series(out)


def evaluate(u: Universe, weights_fn, cost: float = COST, starts: int = HOLD_WEEKS,
             dates: Optional[List[pd.Timestamp]] = None) -> Dict:
    """
    4-week buy-and-hold periods from one rebalance Monday's close to the next
    (every 4th Monday), `starts` staggered offsets. Costs on traded weight vs
    the previous book drifted to the rebalance date. Excess vs u.bench.
    """
    dates = dates if dates is not None else mondays()
    snaps = {}
    per_start = []
    for s0 in range(starts):
        reb = dates[s0::HOLD_WEEKS]  # hold length is always 4 weeks; `starts` = offsets averaged
        prev, rows = None, []
        for a, b in zip(reb[:-1], reb[1:]):
            ia, ib = u.row(a), u.row(b)
            if a not in snaps:
                snaps[a] = u.snapshot(a)
            df = snaps[a]
            if df is None or ib <= ia:
                prev = None
                continue
            w = weights_fn(df)
            w = w[w > 0]
            r = (u.px.iloc[ib][w.index] / u.px.iloc[ia][w.index] - 1).fillna(0.0)
            if prev is None:
                turnover = w.abs().sum()
            else:
                allv = set(w.index) | set(prev.index)
                turnover = sum(abs(w.get(t, 0.0) - prev.get(t, 0.0)) for t in allv)
            gross = float((w * r).sum())
            net = gross - cost * turnover
            bench = float(u.bench.iloc[ib] / u.bench.iloc[ia] - 1)
            rows.append({"start": a, "net": net, "bench": bench, "excess": net - bench, "turnover": turnover,
                         "n": int(len(w))})
            grown = w * (1 + r)
            prev = grown / grown.sum()
        per_start.append(pd.DataFrame(rows))
    allp = pd.concat(per_start, ignore_index=True)
    stats = []
    for p in per_start:
        if len(p) < 3:
            continue
        sd = p["excess"].std()
        stats.append({"win": float((p["excess"] > 0).mean()), "ann_excess": float(p["excess"].mean() * 13),
                      "ir": float(p["excess"].mean() / sd * math.sqrt(13)) if sd > 0 else 0.0,
                      "te": float(sd * math.sqrt(13)), "turnover": float(p["turnover"].mean()),
                      "names": float(p["n"].mean())})
    st = pd.DataFrame(stats).mean().to_dict()
    st["periods"] = int(len(allp))
    return {"stats": st, "periods": allp.sort_values("start").reset_index(drop=True)}


def sp500_universe() -> Universe:
    from data.ingestion import get_universe
    from research.macro_control import universe as pit_members
    p = pd.read_parquet(OOS_DIR / "prices.parquet")
    p["timestamps"] = pd.to_datetime(p["timestamps"]).dt.tz_localize(None)
    px = p.pivot_table(index="timestamps", columns="ticker", values="close").sort_index()
    cap = pd.read_parquet(EXPERIMENTS_DIR / "spy_cap_eval" / "mcap.parquet")
    cap.index = pd.to_datetime(cap.index).tz_localize(None)
    cap = cap.reindex(px.index.union(cap.index)).sort_index().ffill().reindex(px.index)
    spy = pd.read_parquet(EXPERIMENTS_DIR / "spy_cap_eval" / "spy_close.parquet").squeeze()
    spy.index = pd.to_datetime(spy.index).tz_localize(None)
    spy = spy.reindex(px.index).ffill()
    sectors: Dict[pd.Timestamp, pd.Series] = {}

    def sector_fn(d):
        if d not in sectors:
            u = get_universe(as_of_date=d.strftime("%Y-%m-%d"))
            sectors[d] = pd.Series(u["Sector"].values, index=u["Ticker"].str.replace(".", "-", regex=False))
        return sectors[d]

    def signal_fn(d):
        f = OOS_DIR / "signals" / f"{d.date()}.parquet"
        return pd.read_parquet(f) if f.exists() else None

    return Universe("sp500", px, cap, spy, pit_members, sector_fn, signal_fn)


DESIGNS = {
    "baseline": w_baseline,
    "A": lambda df: w_bucketed(df, q=0.20),
    "B_q10": lambda df: w_bucketed(df, q=0.10, agreement=True),
    "B_q20": lambda df: w_bucketed(df, q=0.20, agreement=True),
}
# Amendment 1 (post hoc, registered before running): equal weight within buckets
DESIGNS_A2 = {"A2": lambda df: w_bucketed(df, q=0.20, equal_within=True)}


def stage_a2():
    u = sp500_universe()
    base = json.loads((OUT / "ab.json").read_text())["stats"]["baseline"]
    res = evaluate(u, DESIGNS_A2["A2"])
    st = res["stats"]
    keep = st["win"] > base["win"] and st["ir"] > base["ir"] and st["ann_excess"] >= base["ann_excess"]
    res["periods"].to_parquet(OUT / "ab_periods_A2.parquet")
    (OUT / "a2.json").write_text(json.dumps({"stats": st, "baseline": base, "keep_A2": keep}, indent=2))
    md = ["# Stage 10 amendment 1 — A2 (equal weight within buckets), S&P 500 window", "",
          "| Design | 4-week win rate vs SPY | Net excess p.a. | IR | Tracking error | Turnover / rebalance | Names |",
          "|---|---|---|---|---|---|---|", _row("baseline", base), _row("A2", st), "",
          f"**Decision:** {'keep A2 as the chosen design for steps C-E' if keep else 'A2 not kept; chosen design stays baseline'}."]
    (OUT / "a2.md").write_text("\n".join(md) + "\n")
    print("\n".join(md))


def _row(name, st):
    return (f"| {name} | {st['win']:.1%} | {st['ann_excess']:+.2%} | {st['ir']:+.2f} | {st['te']:.2%} | "
            f"{st['turnover']:.2f} | {st['names']:.0f} |")


def choose_design(stats: Dict[str, Dict]) -> Dict:
    """Pre-registered A/B decision rules (stage 10)."""
    base, a = stats["baseline"], stats["A"]
    keep_a = a["win"] > base["win"] and a["ir"] > base["ir"] and a["ann_excess"] >= base["ann_excess"]
    if not keep_a:
        return {"chosen": "baseline", "keep_A": False, "keep_B": False,
                "why": "A did not beat the baseline on win rate, IR and net excess together"}
    eligible = {k: v for k, v in stats.items() if k.startswith("B_") and v["ir"] >= a["ir"]}
    if eligible:
        best = max(eligible, key=lambda k: eligible[k]["ann_excess"])
        if eligible[best]["ann_excess"] > a["ann_excess"]:
            return {"chosen": best, "keep_A": True, "keep_B": True,
                    "why": f"{best}: IR >= A and higher net excess"}
    return {"chosen": "A", "keep_A": True, "keep_B": False, "why": "no B variant had IR >= A with higher net excess"}


def stage_ab():
    u = sp500_universe()
    res = {k: evaluate(u, fn) for k, fn in DESIGNS.items()}
    stats = {k: v["stats"] for k, v in res.items()}
    decision = choose_design(stats)
    OUT.mkdir(parents=True, exist_ok=True)
    for k, v in res.items():
        v["periods"].to_parquet(OUT / f"ab_periods_{k}.parquet")
    (OUT / "ab.json").write_text(json.dumps({"stats": stats, "decision": decision}, indent=2, default=str))
    md = ["# Stage 10 steps A and B — S&P 500 window (selection, not confirmation)", "",
          f"{START}..{END}; 4-week holds, 4 staggered starts averaged; 5 bps per side; benchmark SPY.", "",
          "| Design | 4-week win rate vs SPY | Net excess p.a. | IR | Tracking error | Turnover / rebalance | Names |",
          "|---|---|---|---|---|---|---|"]
    md += [_row(k, st) for k, st in stats.items()]
    md += ["", f"**Decision:** chosen = `{decision['chosen']}` — {decision['why']}.",
           "Counts only if step C confirms it on the S&P 400/600 holdout."]
    (OUT / "ab.md").write_text("\n".join(md) + "\n")
    print("\n".join(md))


# --- step D: meta-labeling ----------------------------------------------------------

SECTORS = ["Communication Services", "Consumer Discretionary", "Consumer Staples", "Energy", "Financials",
           "Health Care", "Industrials", "Information Technology", "Materials", "Real Estate", "Utilities", "Unknown"]
FEATURES = ["kronos", "pred_std", "mom", "rev5", "vol60", "blend_rank", "size_rank", "dist_high", "vix"] + \
           [f"sec_{i}" for i in range(len(SECTORS))]
POOL = 0.40
REFIT_WEEKS, MIN_TRAIN_WEEKS = 4, 52


def _vix() -> pd.Series:
    m = pd.read_parquet(EXPERIMENTS_DIR / "macro_control" / "macro.parquet")
    return m["vix"]


def features(u: Universe, d: pd.Timestamp, df: pd.DataFrame, vix: pd.Series) -> pd.DataFrame:
    """Meta-label features for the candidate pool (top 40% by blend), all known at the close on d."""
    i = u.row(d)
    pool = df["blend"].nlargest(int(len(df) * POOL)).index
    px = u.px.iloc[: i + 1][pool]
    sig = u.signal_fn(d)
    lr = np.log(px).diff().iloc[-60:]
    f = pd.DataFrame(index=pool)
    f["kronos"] = df.loc[pool, "kronos"]
    f["pred_std"] = sig["Pred_Std"].reindex(pool) if "Pred_Std" in sig else np.nan
    f["mom"] = df.loc[pool, "mom"]
    f["rev5"] = -(px.iloc[-1] / px.iloc[-6] - 1)
    f["vol60"] = lr.std() * np.sqrt(252)
    f["blend_rank"] = df["blend"].rank(pct=True).loc[pool]
    f["size_rank"] = df["mcap"].rank(pct=True).loc[pool]
    f["dist_high"] = px.iloc[-1] / px.iloc[-252:].max() - 1
    v = vix[vix.index <= d]
    f["vix"] = float(v.iloc[-1]) if len(v) else np.nan
    sec = df.loc[pool, "sector"].where(df.loc[pool, "sector"].isin(SECTORS), "Unknown")
    for k, name in enumerate(SECTORS):
        f[f"sec_{k}"] = (sec == name).astype(float)
    return f


def label_rows(u: Universe, dates: List[pd.Timestamp], vix: pd.Series) -> pd.DataFrame:
    """Feature rows with label = 4-week return beats the benchmark; `end` = when the label is known."""
    rows = []
    for a, b in zip(dates[:-HOLD_WEEKS], dates[HOLD_WEEKS:]):
        df = u.snapshot(a)
        ia, ib = u.row(a), u.row(b)
        if df is None or ib <= ia:
            continue
        f = features(u, a, df, vix)
        r = u.px.iloc[ib][f.index] / u.px.iloc[ia][f.index] - 1
        bench = u.bench.iloc[ib] / u.bench.iloc[ia] - 1
        f["y"] = (r > bench).astype(float).where(r.notna())
        f["start"], f["end"] = a, b
        rows.append(f.dropna(subset=["y"]))
    return pd.concat(rows) if rows else pd.DataFrame()


def walk_forward_models(train: pd.DataFrame, dates: List[pd.Timestamp]) -> Dict[pd.Timestamp, object]:
    """Refit every 4 weeks on labels whose window closed strictly before the date (>= 52 label weeks)."""
    from sklearn.ensemble import HistGradientBoostingClassifier
    models, current, last_fit = {}, None, None
    for k, d in enumerate(dates):
        avail = train[train["end"] < d]
        if avail["start"].nunique() < MIN_TRAIN_WEEKS:
            continue
        if current is None or k - last_fit >= REFIT_WEEKS:
            current = HistGradientBoostingClassifier(random_state=0).fit(avail[FEATURES], avail["y"])
            last_fit = k
        models[d] = current
    return models


def evaluate_meta(u: Universe, models: Dict, vix: pd.Series, dates: List[pd.Timestamp]) -> Dict:
    """Baseline count k = n/5 chosen from the pool by P(win), equal weight (amended step D)."""
    cache = {}

    def weights_for(df: pd.DataFrame) -> pd.Series:
        d = df.attrs["date"]
        f = features(u, d, df, vix)
        p = pd.Series(models[d].predict_proba(f[FEATURES])[:, 1], index=f.index)
        pick = p.nlargest(len(df) // 5).index
        return pd.Series(1.0 / len(pick), index=pick)

    orig = u.snapshot

    def snap_with_date(d):
        if d not in cache:
            df = orig(d)
            if df is not None:
                df.attrs["date"] = d
            cache[d] = df
        return cache[d]

    u.snapshot = snap_with_date
    try:
        return evaluate(u, weights_for, dates=dates)
    finally:
        u.snapshot = orig


def stage_meta():
    """Step D on the S&P 500 walk-forward weeks; the same models are applied to the holdout in stage_holdout."""
    import pickle
    u = sp500_universe()
    vix = _vix()
    dates = mondays()
    train = label_rows(u, dates, vix)
    train.to_parquet(OUT / "meta_train.parquet")
    models = walk_forward_models(train, dates)
    wf = [d for d in dates if d in models]
    with open(OUT / "meta_models.pkl", "wb") as fh:
        pickle.dump(models, fh)
    base = evaluate(u, w_baseline, dates=wf)["stats"]
    meta = evaluate_meta(u, models, vix, wf)["stats"]
    keep_sp = meta["ir"] > base["ir"] and meta["ann_excess"] >= base["ann_excess"]
    res = {"walk_forward_weeks": len(wf), "first": str(wf[0].date()) if wf else None,
           "train_rows": int(len(train)), "baseline": base, "meta": meta, "sp500_condition": keep_sp}
    (OUT / "meta.json").write_text(json.dumps(res, indent=2, default=str))
    md = ["# Stage 10 step D — meta-labeling, S&P 500 walk-forward weeks", "",
          f"{len(wf)} walk-forward Mondays from {res['first']}; {len(train)} labeled candidate rows; "
          f"refit every {REFIT_WEEKS} weeks after {MIN_TRAIN_WEEKS} label weeks.", "",
          "| Design | 4-week win rate vs SPY | Net excess p.a. | IR | Tracking error | Turnover / rebalance | Names |",
          "|---|---|---|---|---|---|---|", _row("baseline (same weeks)", base), _row("meta-labeled", meta), "",
          f"S&P 500 condition (IR up, net excess not lower): **{'met' if keep_sp else 'not met'}**. "
          "Step D is kept only if the holdout conditions also hold (stage_holdout)."]
    (OUT / "meta.md").write_text("\n".join(md) + "\n")
    print("\n".join(md))


# --- step C: holdout ---------------------------------------------------------------

def holdout_universe(key: str) -> Universe:
    uni = pd.read_parquet(HOLD / "universe.parquet")
    uni = uni[uni["index"] == key]
    p = pd.read_parquet(HOLD / "prices.parquet")
    px = p.pivot_table(index="timestamps", columns="ticker", values="close").sort_index()
    sh = pd.read_parquet(HOLD / "shares.parquet")
    sh.index = pd.to_datetime(sh.index).tz_localize(None)
    sh = sh.reindex(px.index.union(sh.index)).sort_index().ffill().reindex(px.index)
    mcap = sh.reindex(columns=px.columns) * px
    etf = pd.read_parquet(HOLD / "benchmarks.parquet")
    bench = etf[INDEXES[key][1]].reindex(px.index).ffill()
    members = [t for t in uni["Ticker"] if t in px.columns]
    sectors = pd.Series(uni["Sector"].values, index=uni["Ticker"].values)

    def signal_fn(d):
        f = HOLD / "signals" / f"{d.date()}.parquet"
        return pd.read_parquet(f) if f.exists() else None

    return Universe(key, px, mcap, bench, lambda d: members, lambda d: sectors, signal_fn)


def stage_holdout():
    """H19 (pooled 4-week net excess of the chosen design > 0) and D on the holdout."""
    import pickle
    from research.macro_control import _p
    from research.stages_4_6 import nw_mean
    chosen = "baseline"  # stage 10 A/B/A2 decisions (see PREREGISTRATION.md)
    with open(OUT / "meta_models.pkl", "rb") as fh:
        models = pickle.load(fh)
    vix = _vix()
    res, series = {}, []
    for key in INDEXES:
        u = holdout_universe(key)
        ev = evaluate(u, w_baseline)
        res[key] = {"baseline": ev["stats"]}
        series.append(ev["periods"].groupby("start")["excess"].mean().rename(key))
        wf = [d for d in mondays() if d in models]
        res[key]["baseline_wf_weeks"] = evaluate(u, w_baseline, dates=wf)["stats"]
        res[key]["meta_wf_weeks"] = evaluate_meta(u, models, vix, wf)["stats"]
    pooled = pd.concat(series, axis=1).mean(axis=1)
    h19 = nw_mean(pooled, lags=4)
    h19["p"] = _p(h19["t"], "greater")
    h19["holds"] = bool(h19["mean"] > 0 and h19["p"] < 0.05)
    d_keep = all(res[k]["meta_wf_weeks"]["ir"] > res[k]["baseline_wf_weeks"]["ir"] and
                 res[k]["meta_wf_weeks"]["ann_excess"] >= res[k]["baseline_wf_weeks"]["ann_excess"] for k in INDEXES)
    out = {"chosen": chosen, "universes": res, "H19": h19, "D_holdout_condition": d_keep}
    (OUT / "holdout.json").write_text(json.dumps(out, indent=2, default=str))
    md = ["# Stage 10 step C — S&P 400 / 600 holdout (benchmarks IJH / IJR)", "",
          "Static membership from Wayback snapshots (S&P 400 2024-01-20, S&P 600 2023-12-13); "
          f"{START}..{END}; 4-week holds, 4 staggered starts; 5 bps per side.", "",
          "| Universe | Design | 4-week win rate vs ETF | Net excess p.a. | IR | Tracking error | Names |",
          "|---|---|---|---|---|---|---|"]
    for k, v in res.items():
        for name, key2 in (("baseline", "baseline"), ("baseline (D weeks)", "baseline_wf_weeks"),
                           ("meta-labeled (D weeks)", "meta_wf_weeks")):
            st = v[key2]
            md.append(f"| {k} | {name} | {st['win']:.1%} | {st['ann_excess']:+.2%} | {st['ir']:+.2f} | "
                      f"{st['te']:.2%} | {st['names']:.0f} |")
    md += ["", f"**H19** pooled 4-week net excess (per period) {h19['mean']:+.4f}, t {h19['t']:+.2f}, "
               f"p {h19['p']:.3f} — {'**holds**' if h19['holds'] else 'not supported'}.",
           f"Step D holdout condition: {'met' if d_keep else 'not met'} (D was already not kept on the S&P 500)."]
    (OUT / "holdout.md").write_text("\n".join(md) + "\n")
    print("\n".join(md))


STAGES = {
    "holdout_universe": stage_holdout_universe,
    "holdout_prices": stage_holdout_prices,
    "holdout_signals": stage_holdout_signals,
    "ab": stage_ab,
    "a2": stage_a2,
    "meta": stage_meta,
    "holdout": stage_holdout,
}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=sorted(STAGES))
    STAGES[ap.parse_args().stage]()


if __name__ == "__main__":
    main()
