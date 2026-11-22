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
    # Net Sharpe is reported but not gated: the paper test is judged on live IC
    # (see --gate live-ic) because risk overlays can keep the book in cash.
    if abs(report.get("max_drawdown", 0)) > g.get("max_drawdown", 0.10):
        ok = False
        reasons.append("max drawdown exceeds limit")
    if report.get("tracking_error_bps", 0) > g.get("max_tracking_error_bps", 25):
        ok = False
        reasons.append("tracking error too high")
    return ok, reasons


def check_live_ic(gates: dict, context: str = "production") -> dict:
    from research.ic_tracker import load_ic_summary
    from research.live_ic import evaluate_live_ic

    return evaluate_live_ic(load_ic_summary(context=context), gates.get("live_ic", {}))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--report", help="JSON report path (research / paper gates)")
    parser.add_argument("--gate", choices=["research", "paper", "live-ic"], default="research")
    parser.add_argument("--context", default="production", help="IC store context for live-ic")
    args = parser.parse_args()
    gates = load_gates()
    if args.gate == "live-ic":
        # Exit: 0 continue/confirmed, 1 stop, 3 still collecting
        result = check_live_ic(gates, args.context)
        print(json.dumps(result, indent=2))
        sys.exit({"stop": 1, "collecting": 3}.get(result["status"], 0))
    if not args.report:
        parser.error("--report is required for the research and paper gates")
    report = json.loads(Path(args.report).read_text())
    if args.gate == "research":
        ok, reasons = check_research(report, gates)
    else:
        ok, reasons = check_paper(report, gates)
    print(json.dumps({"pass": ok, "reasons": reasons}, indent=2))
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
