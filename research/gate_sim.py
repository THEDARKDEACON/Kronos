"""
Live-IC gate simulation: how often the config/go_live.yaml rules stop or confirm
the strategy under different checking schedules (before paper trading starts).

  python -m research.gate_sim            # writes $KRONOS_STATE_DIR/experiments/gate_sim/report.md
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))

from config.paths import EXPERIMENTS_DIR  # noqa: E402

OUT = EXPERIMENTS_DIR / "gate_sim"
BT_MEAN, BT_STD = 0.029, 0.145
SCHEDULES = {
    "weekly (current)": None,
    "quarterly (13/26/39/52/...)": list(range(13, 105, 13)),
    "semiannual (26/52/78/104)": [26, 52, 78, 104],
}
TRUE_IC = {"backtest 0.029": 0.029, "half 0.015": 0.015, "zero": 0.0}


def simulate(mu: float, checks: Optional[List[int]], n_paths: int = 20000, horizon: int = 104,
             seed: int = 0) -> Dict[int, tuple]:
    """P(stopped by week w), P(confirmed by week w) under the stage-10 sequential rules."""
    rng = np.random.default_rng(seed)
    ics = rng.normal(mu, BT_STD, size=(n_paths, horizon))
    csum = np.cumsum(ics, axis=1)
    csq = np.cumsum(ics ** 2, axis=1)
    stop_at = np.full(n_paths, np.inf)
    conf_at = np.full(n_paths, np.inf)
    weeks = checks if checks is not None else list(range(13, horizon + 1))
    for n in weeks:
        m = csum[:, n - 1] / n
        var = (csq[:, n - 1] - n * m ** 2) / (n - 1)
        t = m / np.sqrt(np.maximum(var, 1e-12) / n)
        alive = np.isinf(stop_at) & np.isinf(conf_at)
        stop = (m < BT_MEAN - 2 * BT_STD / np.sqrt(n)) | ((n >= 26) & (m <= 0))
        conf = (n >= 52) & ~stop & (t >= 2)
        stop_at[alive & stop] = n
        conf_at[alive & ~stop & conf] = n
    return {w: (float(np.mean(stop_at <= w)), float(np.mean(conf_at <= w))) for w in (26, 52, 78, 104)}


def main():
    res = {s: {k: simulate(mu, checks) for k, mu in TRUE_IC.items()} for s, checks in SCHEDULES.items()}
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "report.json").write_text(json.dumps(res, indent=2))
    md = ["# Live-IC gate: checking schedules (20,000 paths each)", "",
          f"Weekly IC ~ Normal(mu, {BT_STD}); stage-10 rules (stop if mean < {BT_MEAN} − 2·SE from week 13; "
          "also stop if mean ≤ 0 from week 26; confirm if t ≥ 2 from week 52).", "",
          "| Schedule | True IC | Stopped by 26 / 52 / 104 | Confirmed by 52 / 104 |", "|---|---|---|---|"]
    for s, by_mu in res.items():
        for k, r in by_mu.items():
            md.append(f"| {s} | {k} | {r[26][0]:.0%} / {r[52][0]:.0%} / {r[104][0]:.0%} | {r[52][1]:.0%} / {r[104][1]:.0%} |")
    (OUT / "report.md").write_text("\n".join(md) + "\n")
    print("\n".join(md))


if __name__ == "__main__":
    main()
