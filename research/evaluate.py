"""
Vectorized signal evaluation — no GPU.

Computes rank IC, IC decay, decile spreads, turnover, hit rate, bootstrap CI,
deflated Sharpe. Always compares against baselines.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from kronos_logging import get_logger

logger = get_logger("evaluate")


def rank_ic(signals: pd.Series, forward_returns: pd.Series) -> float:
    common = signals.dropna().index.intersection(forward_returns.dropna().index)
    if len(common) < 5:
        return float("nan")
    corr, _ = spearmanr(signals.loc[common], forward_returns.loc[common])
    return float(corr) if corr == corr else float("nan")


def ic_series(
    signal_panel: pd.DataFrame,
    return_panel: pd.DataFrame,
) -> pd.Series:
    """
    signal_panel / return_panel: index=date, columns=ticker
    """
    dates = signal_panel.index.intersection(return_panel.index)
    ics = {}
    for d in dates:
        ics[d] = rank_ic(signal_panel.loc[d], return_panel.loc[d])
    return pd.Series(ics).dropna()


def ic_summary(ics: pd.Series) -> Dict:
    if ics.empty:
        return {"mean": 0.0, "std": 0.0, "t_stat": 0.0, "n": 0, "hit_rate": 0.0}
    mu = float(ics.mean())
    sigma = float(ics.std(ddof=1)) if len(ics) > 1 else 0.0
    t = mu / (sigma / np.sqrt(len(ics))) if sigma > 0 else 0.0
    return {
        "mean": mu,
        "std": sigma,
        "t_stat": float(t),
        "n": int(len(ics)),
        "hit_rate": float((ics > 0).mean()),
    }


def ic_decay(
    signal_panel: pd.DataFrame,
    prices: pd.DataFrame,
    horizons: List[int] = (1, 5, 10, 21),
) -> Dict[int, Dict]:
    """prices: date x ticker close levels."""
    out = {}
    for h in horizons:
        fwd = prices.pct_change(h).shift(-h)
        # Align to signal dates
        common_cols = signal_panel.columns.intersection(fwd.columns)
        common_idx = signal_panel.index.intersection(fwd.index)
        ics = ic_series(signal_panel.loc[common_idx, common_cols], fwd.loc[common_idx, common_cols])
        out[h] = ic_summary(ics)
    return out


def decile_spreads(
    signal_panel: pd.DataFrame,
    return_panel: pd.DataFrame,
    n_deciles: int = 10,
) -> Dict:
    """Mean forward return by signal decile; long-short = D10 - D1."""
    dates = signal_panel.index.intersection(return_panel.index)
    bucket_rets = {i: [] for i in range(1, n_deciles + 1)}
    for d in dates:
        s = signal_panel.loc[d].dropna()
        r = return_panel.loc[d].reindex(s.index).dropna()
        s = s.reindex(r.index).dropna()
        if len(s) < n_deciles * 2:
            continue
        try:
            deciles = pd.qcut(s, n_deciles, labels=False, duplicates="drop") + 1
        except ValueError:
            continue
        for i in range(1, n_deciles + 1):
            mask = deciles == i
            if mask.any():
                bucket_rets[i].append(float(r.loc[mask].mean()))
    means = {i: float(np.mean(v)) if v else float("nan") for i, v in bucket_rets.items()}
    spread = means.get(n_deciles, 0.0) - means.get(1, 0.0)
    # Monotonicity: correlation of decile index with mean return
    xs = np.array([i for i in means if means[i] == means[i]])
    ys = np.array([means[i] for i in xs])
    mono = float(np.corrcoef(xs, ys)[0, 1]) if len(xs) > 2 else 0.0
    return {"decile_means": means, "long_short": float(spread), "monotonicity": mono}


def signal_turnover(signal_panel: pd.DataFrame, top_k: int = 40) -> float:
    dates = list(signal_panel.index)
    if len(dates) < 2:
        return 0.0
    turnovers = []
    prev = set()
    for d in dates:
        top = set(signal_panel.loc[d].nlargest(top_k).index)
        if prev:
            turnovers.append(1 - len(top & prev) / max(len(top | prev), 1))
        prev = top
    return float(np.mean(turnovers)) if turnovers else 0.0


def bootstrap_ci(ics: pd.Series, n_boot: int = 1000, alpha: float = 0.05) -> Tuple[float, float]:
    if ics.empty:
        return 0.0, 0.0
    rng = np.random.default_rng(42)
    samples = []
    vals = ics.values
    for _ in range(n_boot):
        idx = rng.integers(0, len(vals), len(vals))
        samples.append(vals[idx].mean())
    lo = float(np.quantile(samples, alpha / 2))
    hi = float(np.quantile(samples, 1 - alpha / 2))
    return lo, hi


def deflated_sharpe(sharpe: float, n_obs: int, n_trials: int = 1, skew: float = 0.0, kurt: float = 3.0) -> float:
    """
    Bailey & López de Prado approximate deflated Sharpe.
    Returns probability that observed Sharpe is not due to chance (simplified).
    """
    if n_obs < 2 or sharpe != sharpe:
        return 0.0
    # Expected max Sharpe under null approx
    e_max = np.sqrt(2 * np.log(max(n_trials, 1))) * (1 - 1 / (4 * np.log(max(n_trials, 2))))
    se = np.sqrt((1 + 0.5 * sharpe ** 2 - skew * sharpe + ((kurt - 3) / 4) * sharpe ** 2) / (n_obs - 1))
    if se <= 0:
        return 0.0
    from scipy.stats import norm
    return float(norm.cdf((sharpe - e_max) / se))


def sharpe_from_returns(rets: pd.Series, periods_per_year: int = 252, rf: float = 0.0) -> float:
    if rets.empty or rets.std() == 0:
        return 0.0
    excess = rets - rf / periods_per_year
    return float(excess.mean() / excess.std() * np.sqrt(periods_per_year))


def evaluate_signal(
    name: str,
    signal_panel: pd.DataFrame,
    return_panel: pd.DataFrame,
    prices: Optional[pd.DataFrame] = None,
    baseline_panels: Optional[Dict[str, pd.DataFrame]] = None,
    n_trials: int = 5,
    periods_per_year: Optional[float] = None,
) -> Dict:
    """
    periods_per_year: rebalances per year for annualizing per-period returns.
    Defaults to 252 / signal_horizon_days (52 for a 5-day horizon), not 252,
    because each return covers a whole holding period.
    """
    if periods_per_year is None:
        try:
            from config.loader import load_strategy_config
            periods_per_year = 252.0 / int(load_strategy_config().get("signal_horizon_days", 5))
        except Exception:
            periods_per_year = 52.0
    ics = ic_series(signal_panel, return_panel)
    summary = ic_summary(ics)
    lo, hi = bootstrap_ci(ics)
    summary["bootstrap_ci_95"] = [lo, hi]
    summary["turnover_top40"] = signal_turnover(signal_panel)
    summary["deciles"] = decile_spreads(signal_panel, return_panel)
    if prices is not None:
        summary["ic_decay"] = {str(k): v for k, v in ic_decay(signal_panel, prices).items()}

    # Pseudo strategy: equal-weight top quintile minus the equal-weight universe,
    # so the Sharpe measures selection skill rather than market beta.
    strat_rets = []
    for d in signal_panel.index.intersection(return_panel.index):
        r_all = return_panel.loc[d].dropna()
        s = signal_panel.loc[d].reindex(r_all.index).dropna()
        if len(s) < 10:
            continue
        top = s.nlargest(max(5, len(s) // 5)).index
        strat_rets.append(float(r_all.loc[top].mean() - r_all.loc[s.index].mean()))
    strat = pd.Series(strat_rets)
    sh = sharpe_from_returns(strat, periods_per_year=periods_per_year)
    summary["periods_per_year"] = periods_per_year
    summary["top_quintile_excess_ann"] = float(strat.mean() * periods_per_year) if len(strat) else 0.0
    summary["strategy_sharpe"] = sh
    summary["deflated_sharpe_prob"] = deflated_sharpe(sh, len(strat), n_trials=n_trials)

    baselines = {}
    if baseline_panels:
        for bname, bpanel in baseline_panels.items():
            bics = ic_series(bpanel, return_panel)
            baselines[bname] = ic_summary(bics)
    summary["baselines"] = baselines
    summary["signal"] = name
    return summary


def passes_research_gate(report: Dict, min_ic: float = 0.02, min_t: float = 2.0) -> Tuple[bool, List[str]]:
    reasons = []
    ok = True
    if report.get("mean", 0) < min_ic:
        ok = False
        reasons.append(f"IC mean {report.get('mean'):.4f} < {min_ic}")
    if report.get("t_stat", 0) < min_t:
        ok = False
        reasons.append(f"IC t-stat {report.get('t_stat'):.2f} < {min_t}")
    mono = report.get("deciles", {}).get("monotonicity", 0)
    if mono is not None and mono < 0:
        ok = False
        reasons.append(f"decile monotonicity {mono:.2f} < 0")
    if report.get("deflated_sharpe_prob", 0) <= 0:
        ok = False
        reasons.append("deflated Sharpe prob <= 0")
    # config/go_live.yaml requires beating momentum and reversal. A missing
    # baseline is a failure, not a pass.
    for base in ("momentum_12_1", "reversal_5d"):
        stats = report.get("baselines", {}).get(base)
        if not stats:
            ok = False
            reasons.append(f"baseline {base} not evaluated")
        elif report.get("mean", 0) <= stats.get("mean", -1):
            ok = False
            reasons.append(f"does not beat {base} IC ({stats.get('mean'):.4f})")
    return ok, reasons


def write_report(report: Dict, out_dir: Path) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    name = report.get("signal", "signal")
    json_path = out_dir / f"eval_{name}.json"
    with open(json_path, "w") as f:
        json.dump(report, f, indent=2, default=str)
    md_path = out_dir / f"eval_{name}.md"
    lines = [
        f"# Evaluation: {name}",
        "",
        f"- IC mean: {report.get('mean'):.4f}",
        f"- IC std: {report.get('std'):.4f}",
        f"- t-stat: {report.get('t_stat'):.2f}",
        f"- n: {report.get('n')}",
        f"- hit rate: {report.get('hit_rate'):.2%}",
        f"- bootstrap 95% CI: {report.get('bootstrap_ci_95')}",
        f"- strategy Sharpe: {report.get('strategy_sharpe'):.2f}",
        f"- deflated Sharpe P: {report.get('deflated_sharpe_prob'):.3f}",
        f"- turnover top40: {report.get('turnover_top40'):.2%}",
        f"- long-short decile: {report.get('deciles', {}).get('long_short')}",
        "",
        "## Baselines",
    ]
    for b, stats in report.get("baselines", {}).items():
        lines.append(f"- {b}: IC={stats.get('mean'):.4f} t={stats.get('t_stat'):.2f}")
    md_path.write_text("\n".join(lines))
    logger.info("Wrote %s and %s", json_path, md_path)


def main():
    parser = argparse.ArgumentParser(description="Evaluate signal panel")
    parser.add_argument("--signal-panel", required=True, help="Parquet: date x ticker signal scores")
    parser.add_argument("--return-panel", required=True, help="Parquet: date x ticker forward returns")
    parser.add_argument("--name", default="candidate")
    parser.add_argument(
        "--baseline-panel", action="append", default=[], metavar="NAME=PATH",
        help="Baseline signal panel (repeatable), e.g. momentum_12_1=mom.parquet",
    )
    parser.add_argument("--out", default=None)
    args = parser.parse_args()

    signal_panel = pd.read_parquet(args.signal_panel)
    return_panel = pd.read_parquet(args.return_panel)
    baselines = {}
    for spec in args.baseline_panel:
        name, _, path = spec.partition("=")
        baselines[name] = pd.read_parquet(path)
    report = evaluate_signal(args.name, signal_panel, return_panel, baseline_panels=baselines)
    ok, reasons = passes_research_gate(report)
    report["research_gate_pass"] = ok
    report["research_gate_reasons"] = reasons
    out = Path(args.out) if args.out else Path("state/experiments")
    write_report(report, out)
    print(json.dumps({"pass": ok, "reasons": reasons, "mean_ic": report["mean"]}, indent=2))


if __name__ == "__main__":
    main()
