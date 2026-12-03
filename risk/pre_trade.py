"""Pre-trade risk gate — blocks execution on violations."""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Tuple

from config.paths import STATE_DIR
from kronos_logging import get_logger

logger = get_logger("pre_trade")

KILL_SWITCH_FILE = STATE_DIR / "KILL_SWITCH"


@dataclass
class PreTradeLimits:
    max_order_notional: float = 100_000.0
    max_single_name_weight: float = 0.05
    max_daily_turnover: float = 0.50
    min_buying_power: float = 0.0
    require_market_open: bool = True


@dataclass
class PreTradeResult:
    ok: bool
    reasons: List[str] = field(default_factory=list)


def kill_switch_active(path: Optional[Path] = None) -> bool:
    p = path or KILL_SWITCH_FILE
    return p.exists()


def is_market_open_ny() -> bool:
    try:
        import pandas_market_calendars as mcal
        import pandas as pd
        nyse = mcal.get_calendar("NYSE")
        now = pd.Timestamp.now(tz="America/New_York")
        schedule = nyse.schedule(start_date=now.date(), end_date=now.date())
        if schedule.empty:
            return False
        open_t = schedule.iloc[0]["market_open"]
        close_t = schedule.iloc[0]["market_close"]
        return bool(open_t <= now <= close_t)
    except Exception as exc:
        logger.warning("Market calendar check failed: %s — allowing", exc)
        return True


def check_pre_trade(
    target_weights: Dict[str, float],
    current_weights: Optional[Dict[str, float]] = None,
    equity: float = 0.0,
    buying_power: float = 0.0,
    prices: Optional[Dict[str, float]] = None,
    limits: Optional[PreTradeLimits] = None,
) -> PreTradeResult:
    limits = limits or PreTradeLimits()
    reasons: List[str] = []

    if kill_switch_active():
        reasons.append(f"Kill switch active: {KILL_SWITCH_FILE}")

    if limits.require_market_open and not is_market_open_ny():
        reasons.append("US equity market is closed")

    current_weights = current_weights or {}
    for sym, w in target_weights.items():
        # Only block a name pushed above the cap; trimming an oversized (drifted)
        # position is risk-reducing even if it stays above the cap.
        if abs(w) > limits.max_single_name_weight + 1e-6 and abs(w) > abs(current_weights.get(sym, 0.0)) + 1e-9:
            reasons.append(f"{sym} weight {w:.4f} > max {limits.max_single_name_weight}")

    all_syms = set(target_weights) | set(current_weights)
    turnover = sum(abs(target_weights.get(s, 0.0) - current_weights.get(s, 0.0)) for s in all_syms)
    # Only exposure-adding turnover is limited; reductions are always allowed so
    # the gate can never block de-risking. Use limit_turnover() to stay inside it.
    _, adding = _split_turnover(target_weights, current_weights)
    if adding > limits.max_daily_turnover + 1e-6:
        reasons.append(
            f"Exposure-adding turnover {adding:.2%} > max {limits.max_daily_turnover:.2%}"
        )

    if equity > 0 and buying_power < limits.min_buying_power:
        reasons.append(f"Buying power {buying_power:.0f} < min {limits.min_buying_power:.0f}")

    if equity > 0:
        for sym, w in target_weights.items():
            delta = w - current_weights.get(sym, 0.0)
            notional = abs(delta) * equity
            if notional > limits.max_order_notional:
                reasons.append(f"{sym} order notional {notional:.0f} > max {limits.max_order_notional:.0f}")

    ok = len(reasons) == 0
    if not ok:
        logger.warning("Pre-trade gate FAILED: %s", reasons)
    else:
        logger.info("Pre-trade gate OK (turnover=%.2f%%)", turnover * 100)
    return PreTradeResult(ok=ok, reasons=reasons)


def _split_turnover(
    target: Dict[str, float], current: Dict[str, float]
) -> Tuple[float, float]:
    """Return (reducing, adding) turnover. A sign flip closes |c| and opens |t|."""
    reducing = adding = 0.0
    for s in set(target) | set(current):
        t, c = target.get(s, 0.0), current.get(s, 0.0)
        if t * c < 0:
            reducing += abs(c)
            adding += abs(t)
        elif abs(t) <= abs(c):
            reducing += abs(c) - abs(t)
        else:
            adding += abs(t) - abs(c)
    return reducing, adding


def limit_turnover(
    target: Dict[str, float],
    current: Dict[str, float],
    max_adding_turnover: float,
) -> Tuple[Dict[str, float], float]:
    """
    Move from current toward target within the exposure-adding turnover limit.

    Reductions (trims, exits, the closing leg of a flip) are executed in full.
    Increases are scaled by one common fraction so their total fits the limit;
    the rest happens on later rebalances. Returns (weights, fraction_of_adds).
    """
    _, adding = _split_turnover(target, current)
    if adding <= max_adding_turnover + 1e-9:
        return dict(target), 1.0
    frac = max(0.0, max_adding_turnover) / adding
    out: Dict[str, float] = {}
    for s in set(target) | set(current):
        t, c = target.get(s, 0.0), current.get(s, 0.0)
        if t * c < 0:
            w = frac * t
        elif abs(t) <= abs(c):
            w = t
        else:
            w = c + frac * (t - c)
        if abs(w) > 1e-9:
            out[s] = w
    return out, frac


def drawdown_gross_multiplier(
    current_equity: float,
    peak_equity: float,
    ladder: Optional[list] = None,
) -> Tuple[float, bool]:
    """Return (gross_multiplier, require_manual_reset)."""
    if peak_equity <= 0:
        return 1.0, False
    dd = (peak_equity - current_equity) / peak_equity
    if ladder is None:
        try:
            from config.loader import load_strategy_config
            ladder = load_strategy_config().get("drawdown_ladder", [])
        except Exception:
            ladder = [
                {"threshold": 0.10, "gross_multiplier": 0.5},
                {"threshold": 0.15, "gross_multiplier": 0.0, "require_manual_reset": True},
            ]
    mult, reset = 1.0, False
    for step in sorted(ladder, key=lambda x: x["threshold"]):
        if dd >= float(step["threshold"]):
            mult = float(step["gross_multiplier"])
            reset = bool(step.get("require_manual_reset", False))
    return mult, reset
