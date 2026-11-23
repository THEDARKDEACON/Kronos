"""
Stages 4–6 of research/PREREGISTRATION.md.

Usage (outputs under $KRONOS_STATE_DIR/experiments/stages_4_6/):
  python -m research.stages_4_6 opens   # long-history open/close prices for stage 6
  python -m research.stages_4_6 vol     # stage 4: Kronos as a volatility forecaster (H5, H6)
  python -m research.stages_4_6 decay   # stage 5: IC persistence and rebalance frequency (H7)
  python -m research.stages_4_6 event   # stage 6: earnings releases at the next open (H8, H9)
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Dict, List

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))

from config.paths import EXPERIMENTS_DIR  # noqa: E402
from research.macro_control import _download_closes, _momentum, _p, holm, mondays, universe  # noqa: E402

OUT = EXPERIMENTS_DIR / "stages_4_6"
OOS_DIR = EXPERIMENTS_DIR / "kronos_oos" / "kronos_eval"
MC = EXPERIMENTS_DIR / "macro_control"
FB = EXPERIMENTS_DIR / "finbert"
OOS_START, OOS_END = "2024-06-03", "2026-11-09"


def nw_mean(y: pd.Series, lags: int = 4) -> Dict:
    """Mean with a Newey-West (Bartlett) standard error."""
    y = pd.Series(y).dropna().astype(float)
    n = len(y)
    if n < 3:
        return {"n": n, "mean": float(y.mean()) if n else None, "se": None, "t": None}
    e = (y - y.mean()).values
    s = float(np.sum(e * e))
    for lag in range(1, lags + 1):
        s += 2 * (1 - lag / (lags + 1)) * float(np.sum(e[lag:] * e[:-lag]))
    se = float(np.sqrt(max(s, 0.0)) / n)
    return {"n": n, "mean": float(y.mean()), "se": se, "t": float(y.mean() / se) if se > 0 else 0.0}


def _oos_ohlc(field: str) -> pd.DataFrame:
    p = pd.read_parquet(OOS_DIR / "prices.parquet")
    p["timestamps"] = pd.to_datetime(p["timestamps"]).dt.tz_localize(None)
    return p.pivot_table(index="timestamps", columns="ticker", values=field).sort_index()


def _signal(d: pd.Timestamp) -> pd.DataFrame:
    f = OOS_DIR / "signals" / f"{d.date()}.parquet"
    return pd.read_parquet(f) if f.exists() else pd.DataFrame()


def _fmt(x, f):
    return format(x, f) if x is not None else "n/a"


def _row(name, r, p_key="p"):
    return (f"| {name} | {r.get('n')} | {_fmt(r.get('mean'), '+.4f')} | {_fmt(r.get('se'), '.4f')} | "
            f"{_fmt(r.get('t'), '+.2f')} | {_fmt(r.get(p_key), '.3f')} |")


def _save(name: str, res: Dict, md: List[str]):
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / f"{name}.json").write_text(json.dumps(res, indent=2, default=str))
    (OUT / f"{name}.md").write_text("\n".join(md) + "\n")
    print("\n".join(md))


# --- opens -------------------------------------------------------------------

def stage_opens():
    import yfinance as yf
    OUT.mkdir(parents=True, exist_ok=True)
    tickers = list(pd.read_parquet(MC / "closes_long.parquet").columns)
    frames_o, frames_c = [], []
    for i in range(0, len(tickers), 100):
        part = tickers[i:i + 100]
        raw = yf.download(part, start="2009-11-01", end="2022-10-01", auto_adjust=True,
                          progress=False, group_by="ticker", threads=True)
        for t in part:
            try:
                frames_o.append(raw[t]["Open"].squeeze().rename(t))
                frames_c.append(raw[t]["Close"].squeeze().rename(t))
            except Exception:
                continue
        print(f"  downloaded {min(i + 100, len(tickers))}/{len(tickers)}", flush=True)
    for name, frames in (("opens_long", frames_o), ("oc_closes_long", frames_c)):
        df = pd.concat(frames, axis=1).sort_index()
        df.index = pd.to_datetime(df.index).tz_localize(None)
        df.to_parquet(OUT / f"{name}.parquet")
    spy = yf.download("SPY", start="2009-11-01", auto_adjust=True, progress=False)
    spy.columns = [c[0] if isinstance(c, tuple) else c for c in spy.columns]
    spy.index = pd.to_datetime(spy.index).tz_localize(None)
    spy[["Open", "Close"]].to_parquet(OUT / "spy_oc.parquet")
    print("saved opens/closes", pd.read_parquet(OUT / "opens_long.parquet").shape)


# --- stage 4 -------------------------------------------------------------------

def _qlike(rv: pd.Series, f: pd.Series) -> float:
    x = (rv ** 2) / (f ** 2)
    return float(np.mean(x - np.log(x) - 1))


def _ols_coefs(y: np.ndarray, X: np.ndarray) -> np.ndarray:
    A = np.column_stack([np.ones(len(y)), X])
    beta, *_ = np.linalg.lstsq(A, y, rcond=None)
    return beta


def stage_vol():
    px = _oos_ohlc("close")
    lr = np.log(px).diff()
    ewma = lr.pow(2).ewm(alpha=1 - 0.94, adjust=False, min_periods=20).mean()
    idx = px.index
    weeks = []
    for d in mondays(OOS_START, OOS_END):
        sig = _signal(d)
        i = idx.searchsorted(d, side="right") - 1
        if sig.empty or i < 60 or i + 5 >= len(idx):
            continue
        names = [t for t in universe(d) if t in sig.index and t in px.columns]
        rv = np.sqrt(lr.iloc[i + 1:i + 6][names].pow(2).sum(min_count=5))
        hist = lr.iloc[i - 59:i + 1][names].std() * np.sqrt(5)
        ew = np.sqrt(ewma.iloc[i][names] * 5)
        k = sig.loc[names, "Pred_Std"]
        df = pd.DataFrame({"rv": rv, "hist": hist, "ewma": ew, "kronos": k}).replace([np.inf, -np.inf], np.nan).dropna()
        df = df[(df > 0).all(axis=1)]
        if len(df) >= 50:
            weeks.append((d, df))

    res: Dict = {"weeks": len(weeks)}
    coef_hist, coef_ewma, rho_diff = [], [], []
    for d, df in weeks:
        lg = np.log(df)
        coef_hist.append(_ols_coefs(lg["rv"].values, lg[["hist", "kronos"]].values)[2])
        coef_ewma.append(_ols_coefs(lg["rv"].values, lg[["ewma", "kronos"]].values)[2])
        rho_diff.append(df["kronos"].corr(df["rv"], method="spearman") - df["hist"].corr(df["rv"], method="spearman"))

    # Walk-forward calibration (prior 26 weeks, pooled median RV/forecast), then weekly QLIKE
    loss = {k: [] for k in ("hist", "ewma", "kronos", "combo")}
    for w in range(26, len(weeks)):
        prior = pd.concat([weeks[j][1] for j in range(w - 26, w)])
        scale = {c: float(np.median(prior["rv"] / prior[c])) for c in ("hist", "ewma", "kronos")}
        df = weeks[w][1]
        cal = {c: df[c] * scale[c] for c in scale}
        cal["combo"] = np.exp(0.5 * np.log(cal["kronos"]) + 0.5 * np.log(cal["hist"]))
        for c in loss:
            loss[c].append(_qlike(df["rv"], cal[c]))
    L = pd.DataFrame(loss)

    h5 = nw_mean(pd.Series(coef_hist)); h5["p"] = _p(h5["t"], "greater"); h5["holds"] = h5["mean"] > 0 and h5["p"] < 0.05
    h6 = nw_mean(L["hist"] - L["kronos"]); h6["p"] = _p(h6["t"], "greater"); h6["holds"] = h6["mean"] > 0 and h6["p"] < 0.05
    res["H5"], res["H6"] = h5, h6
    res["mean_qlike"] = L.mean().round(4).to_dict()
    fam = []
    for name, series in [("H5 vs EWMA: coef on log Kronos", pd.Series(coef_ewma)),
                         ("H6 vs EWMA: QLIKE(EWMA) − QLIKE(Kronos)", L["ewma"] - L["kronos"]),
                         ("Spearman(Kronos,RV) − Spearman(HIST,RV)", pd.Series(rho_diff)),
                         ("QLIKE(HIST) − QLIKE(50/50 combo)", L["hist"] - L["combo"])]:
        r = nw_mean(series); r["p"] = _p(r["t"], "two"); fam.append({"test": name, **r})
    for f, a in zip(fam, holm([f["p"] for f in fam])):
        f["p_holm"] = a
    res["secondary"] = fam
    res["mean_coef_hist_model"] = float(np.mean(coef_hist))

    md = ["# Stage 4: Kronos as a 5-day volatility forecaster", "",
          f"{len(weeks)} weeks ({OOS_START}..{OOS_END}); QLIKE on {len(L)} weeks after 26-week calibration. "
          f"Mean QLIKE (lower is better): " + ", ".join(f"{k} {v:.4f}" for k, v in res["mean_qlike"].items()), "",
          "| Test | Weeks | Mean | SE | t | p |", "|---|---|---|---|---|---|",
          _row("**H5** weekly coef on log Kronos (with log HIST)", h5) + f" {'**holds**' if h5['holds'] else 'not supported'}",
          _row("**H6** QLIKE(HIST) − QLIKE(Kronos)", h6) + f" {'**holds**' if h6['holds'] else 'not supported'}",
          "", "Secondary (Holm-adjusted):", "", "| Test | Weeks | Mean | SE | t | p | p (Holm) |", "|---|---|---|---|---|---|---|"]
    md += [_row(f["test"], f) + f" {f['p_holm']:.3f} |" for f in fam]
    _save("stage4_vol", res, md)


# --- stage 5 -------------------------------------------------------------------

def stage_decay():
    px = _oos_ohlc("close")
    idx = px.index
    H = [5, 10, 15, 21]
    rows, ports = [], []
    for d in mondays(OOS_START, OOS_END):
        sig = _signal(d)
        i = idx.searchsorted(d, side="right") - 1
        if sig.empty or i < 252 or i + 5 >= len(idx):
            continue
        names = [t for t in universe(d) if t in px.columns]
        mom = _momentum(px, names, i)
        bl = pd.concat([sig["Score"].rename("k"), mom.rename("m")], axis=1).reindex(names).dropna()
        score = bl["k"].rank(pct=True) + bl["m"].rank(pct=True)
        row = {"date": d}
        for h in H:
            if i + h < len(idx):
                fwd = (px.iloc[i + h][score.index] / px.iloc[i][score.index] - 1).dropna()
                x = pd.concat([score.rename("s"), fwd.rename("r")], axis=1).dropna()
                row[f"ic{h}"] = x["s"].corr(x["r"], method="spearman")
                for comp, s in (("kronos", bl["k"]), ("mom", bl["m"])):
                    y = pd.concat([s.rename("s"), fwd.rename("r")], axis=1).dropna()
                    row[f"ic{h}_{comp}"] = y["s"].corr(y["r"], method="spearman")
        rows.append(row)
        fwd5 = (px.iloc[i + 5][score.index] / px.iloc[i][score.index] - 1).dropna()
        top = list(score.reindex(fwd5.index).nlargest(len(fwd5) // 5).index)
        ports.append({"date": d, "top": top, "fwd": fwd5})
    ic = pd.DataFrame(rows).set_index("date")

    def scheme(hold: int, cost: float) -> pd.Series:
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

    res: Dict = {"weeks": len(ic)}
    h7 = nw_mean(ic["ic21"], lags=6); h7["p"] = _p(h7["t"], "greater"); h7["holds"] = h7["mean"] > 0 and h7["p"] < 0.05
    res["H7"] = h7
    res["ic_by_horizon"] = {f"{h}d": {c: float(ic[f"ic{h}{s}"].mean()) for c, s in (("blend", ""), ("kronos", "_kronos"), ("momentum", "_mom"))}
                            for h in H}
    comp = {}
    for cost in (0.0005, 0.0010):
        wk, m4 = scheme(1, cost), scheme(4, cost)
        diff = nw_mean(m4 - wk)
        comp[f"{int(cost * 1e4)}bps"] = {"weekly_ann": float(wk.mean() * 52), "every4_ann": float(m4.mean() * 52),
                                         "diff_ann": float(diff["mean"] * 52), "diff_t": diff["t"]}
    res["net_excess"] = comp
    switch = h7["holds"] and comp["5bps"]["every4_ann"] >= comp["5bps"]["weekly_ann"]
    res["decision"] = ("switch frozen rebalance to every 4 weeks before paper trading" if switch
                       else "keep weekly rebalancing")
    fam = []
    for h in (10, 15):
        r = nw_mean(ic[f"ic{h}"], lags=4 if h == 10 else 5); r["p"] = _p(r["t"], "two"); fam.append({"test": f"Blend IC at {h} days", **r})
    for f, a in zip(fam, holm([f["p"] for f in fam])):
        f["p_holm"] = a
    res["secondary"] = fam

    md = ["# Stage 5: signal persistence and rebalance frequency", "",
          f"{len(ic)} weeks ({OOS_START}..{OOS_END}).", "",
          "| Horizon | Blend IC | Kronos IC | Momentum IC |", "|---|---|---|---|"]
    md += [f"| {h} | {v['blend']:+.4f} | {v['kronos']:+.4f} | {v['momentum']:+.4f} |" for h, v in res["ic_by_horizon"].items()]
    md += ["", "| Test | Weeks | Mean | SE | t | p |", "|---|---|---|---|---|---|",
           _row("**H7** blend IC at 21 days (NW lags 6)", h7) + f" {'**holds**' if h7['holds'] else 'not supported'}",
           "", "Top-quintile excess over the equal-weight universe, annualized, net of costs:", "",
           "| Cost per side | Weekly rebalance | Every 4 weeks | Difference | t |", "|---|---|---|---|---|"]
    md += [f"| {k} | {v['weekly_ann']:+.2%} | {v['every4_ann']:+.2%} | {v['diff_ann']:+.2%} | {_fmt(v['diff_t'], '+.2f')} |" for k, v in comp.items()]
    md += ["", f"**Decision:** {res['decision']}", "", "Secondary (Holm-adjusted):", "",
           "| Test | Weeks | Mean | SE | t | p | p (Holm) |", "|---|---|---|---|---|---|---|"]
    md += [_row(f["test"], f) + f" {f['p_holm']:.3f} |" for f in fam]
    _save("stage5_decay", res, md)


# --- stage 6 -------------------------------------------------------------------

def _event_prices():
    o = pd.read_parquet(OUT / "opens_long.parquet")
    c = pd.read_parquet(OUT / "oc_closes_long.parquet")
    o = _oos_ohlc("open").combine_first(o).sort_index()
    c = _oos_ohlc("close").combine_first(c).sort_index()
    spy = pd.read_parquet(OUT / "spy_oc.parquet")
    idx = c.index.intersection(spy.index)
    return o.reindex(idx), c.reindex(idx), spy.reindex(idx)


def entry_index(sessions: pd.DatetimeIndex, acc_day: pd.Timestamp, timing: str) -> int:
    """
    First session whose open follows the release.
    Pre-open release on day D: D itself if D is a session, else the next session.
    After-close release on day D: the next session after D.
    """
    side = "left" if timing == "pre" else "right"
    return int(sessions.searchsorted(acc_day, side=side))


def _rank_resid(y: pd.Series, x: pd.Series) -> pd.Series:
    r = pd.concat([y.rank(pct=True), x.rank(pct=True)], axis=1).dropna()
    b = _ols_coefs(r.iloc[:, 0].values, r.iloc[:, [1]].values)
    return pd.Series(r.iloc[:, 0].values - (b[0] + b[1] * r.iloc[:, 1].values), index=r.index)


def stage_event():
    f = pd.read_parquet(FB / "filings.parquet")
    tone = pd.read_parquet(FB / "tone_v2.parquet")
    f = f[f["items"].str.contains("2.02", regex=False)].merge(tone, on="accession").dropna(subset=["tone"])
    acc = pd.to_datetime(f["accepted"], utc=True).dt.tz_convert("America/New_York")
    mins = acc.dt.hour * 60 + acc.dt.minute
    f["acc_day"] = acc.dt.tz_localize(None).dt.normalize()
    f["timing"] = np.where(mins < 570, "pre", np.where(mins >= 960, "post", "intraday"))
    f = f[f["timing"] != "intraday"]

    o, c, spy = _event_prices()
    idx = c.index
    rows = []
    for r in f.itertuples():
        if r.ticker not in c.columns:
            continue
        e = entry_index(idx, r.acc_day, r.timing)
        if e < 1 or e + 4 >= len(idx):
            continue
        oe, ce, cp, c5 = o[r.ticker].iloc[e], c[r.ticker].iloc[e], c[r.ticker].iloc[e - 1], c[r.ticker].iloc[e + 4]
        so, sc, scp, sc5 = spy["Open"].iloc[e], spy["Close"].iloc[e], spy["Close"].iloc[e - 1], spy["Close"].iloc[e + 4]
        if np.isnan([oe, ce, cp, c5]).any() or oe <= 0:
            continue
        rows.append({"date": idx[e], "ticker": r.ticker, "tone": r.tone,
                     "oc": (ce / oe - 1) - (sc / so - 1),
                     "gap": (oe / cp - 1) - (so / scp - 1),
                     "hold5": (c5 / oe - 1) - (sc5 / so - 1)})
    ev = pd.DataFrame(rows)
    ev["q"] = ev["date"].dt.to_period("Q")
    ev.to_parquet(OUT / "events.parquet")

    def per_quarter(df, col, resid=False):
        out = {}
        for q, g in df.groupby("q"):
            if len(g) < 50:
                continue
            s = _rank_resid(g["tone"], g["gap"]) if resid else g["tone"]
            out[q] = pd.concat([s.rename("s"), g[col].rename("r")], axis=1).dropna().corr(method="spearman").iloc[0, 1]
        return pd.Series(out)

    res: Dict = {"events": len(ev), "quarters": int(ev["q"].nunique())}
    h8 = nw_mean(per_quarter(ev, "oc"), lags=1); h8["p"] = _p(h8["t"], "greater"); h8["holds"] = h8["mean"] > 0 and h8["p"] < 0.05
    h9 = nw_mean(per_quarter(ev, "oc", resid=True), lags=1); h9["p"] = _p(h9["t"], "greater"); h9["holds"] = h9["mean"] > 0 and h9["p"] < 0.05
    res["H8"], res["H9"] = h8, h9

    # Long-only rule: tone above the prior quarter's 80th percentile, net 10 bps round trip
    qs = sorted(ev["q"].unique())
    rule = {}
    for a, b in zip(qs[:-1], qs[1:]):
        thr = ev.loc[ev["q"] == a, "tone"].quantile(0.8)
        g = ev[(ev["q"] == b) & (ev["tone"] > thr)]
        if len(g):
            rule[b] = float(g["oc"].mean() - 0.0010)
    fam = []
    for name, series, lags in [("5-session hold: quarterly IC", per_quarter(ev, "hold5"), 1),
                               ("2024+ only: quarterly IC (open-to-close)", per_quarter(ev[ev["date"] >= "2024-01-01"], "oc"), 1),
                               ("Long-only rule, net 10 bps, mean per quarter", pd.Series(rule), 1)]:
        r = nw_mean(series, lags=lags); r["p"] = _p(r["t"], "two") if r.get("t") is not None else 1.0
        fam.append({"test": name, **r})
    for x, a in zip(fam, holm([x["p"] for x in fam])):
        x["p_holm"] = a
    res["secondary"] = fam
    by_year = ev.groupby(ev["date"].dt.year).apply(lambda g: pd.Series({
        "n": len(g), "tone_vs_gap": g["tone"].corr(g["gap"], method="spearman"),
        "tone_vs_oc": g["tone"].corr(g["oc"], method="spearman")}))
    res["by_year"] = by_year.round(4).to_dict(orient="index")
    res["decision"] = ("H8 and H9 hold: design an event-driven paper strategy in a new pre-registration"
                       if h8["holds"] and h9["holds"] else
                       "release text offers nothing tradable at the open with daily data")

    md = ["# Stage 6: earnings releases traded at the next open", "",
          f"{len(ev)} releases (pre-open or after-close), {res['quarters']} quarters. Returns are market-adjusted (minus SPY).", "",
          "| Test | Quarters | Mean IC | SE | t | p (one-sided) |", "|---|---|---|---|---|---|",
          _row("**H8** tone vs open-to-close", h8) + f" {'**holds**' if h8['holds'] else 'not supported'}",
          _row("**H9** tone beyond the overnight gap", h9) + f" {'**holds**' if h9['holds'] else 'not supported'}",
          "", f"**Decision:** {res['decision']}", "", "Secondary (Holm-adjusted):", "",
          "| Test | Quarters | Mean | SE | t | p | p (Holm) |", "|---|---|---|---|---|---|---|"]
    md += [_row(x["test"], x) + f" {x['p_holm']:.3f} |" for x in fam]
    md += ["", "By year (descriptive): rank correlation of tone with the overnight gap and with the open-to-close move", "",
           "| Year | Events | Tone vs gap | Tone vs open-to-close |", "|---|---|---|---|"]
    md += [f"| {y} | {int(v['n'])} | {v['tone_vs_gap']:+.3f} | {v['tone_vs_oc']:+.3f} |" for y, v in res["by_year"].items()]
    _save("stage6_event", res, md)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=["opens", "vol", "decay", "event"])
    a = ap.parse_args()
    {"opens": stage_opens, "vol": stage_vol, "decay": stage_decay, "event": stage_event}[a.stage]()


if __name__ == "__main__":
    main()
