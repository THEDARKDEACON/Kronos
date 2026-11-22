#!/usr/bin/env python3
"""Evaluate research / paper gates from config/go_live.yaml against a report JSON."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))


def load_gates():
    try:
        import yaml
        return yaml.safe_load((ROOT / "config" / "go_live.yaml").read_text())
    except Exception as exc:
        print(f"Failed to load go_live.yaml: {exc}", file=sys.stderr)
        sys.exit(2)


def check_research(report: dict, gates: dict) -> tuple[bool, list]:
    g = gates.get("research_gate", {})
    reasons = []
    ok = True
    if report.get("mean", 0) < g.get("min_rank_ic", 0.02):
        ok = False
        reasons.append("rank IC below threshold")
    if report.get("t_stat", 0) < g.get("min_ic_t_stat", 2.0):
        ok = False
        reasons.append("IC t-stat below threshold")
    if g.get("require_positive_decile_monotonicity") and report.get("deciles", {}).get("monotonicity", 0) < 0:
        ok = False
        reasons.append("decile monotonicity negative")
    if report.get("deflated_sharpe_prob", 0) <= g.get("min_deflated_sharpe_prob", 0.0):
        ok = False
        reasons.append("deflated Sharpe not positive")
    return ok, reasons


def check_paper(report: dict, gates: dict) -> tuple[bool, list]:
    g = gates.get("paper_gate", {})
    reasons = []
    ok = True
    if report.get("n_months", 0) < g.get("min_months", 3):
        ok = False
        reasons.append("insufficient paper months")
    if report.get("net_sharpe", 0) < g.get("min_net_sharpe", 0.5):
        ok = False
        reasons.append("net Sharpe below threshold")
    if abs(report.get("max_drawdown", 0)) > g.get("max_drawdown", 0.10):
        ok = False
        reasons.append("max drawdown exceeds limit")
    if report.get("tracking_error_bps", 0) > g.get("max_tracking_error_bps", 25):
        ok = False
        reasons.append("tracking error too high")
    return ok, reasons


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--report", required=True, help="JSON report path")
    parser.add_argument("--gate", choices=["research", "paper"], default="research")
    args = parser.parse_args()
    report = json.loads(Path(args.report).read_text())
    gates = load_gates()
    if args.gate == "research":
        ok, reasons = check_research(report, gates)
    else:
        ok, reasons = check_paper(report, gates)
    print(json.dumps({"pass": ok, "reasons": reasons}, indent=2))
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
