"""Phase 7 — pre-trade gate, drawdown ladder, sell-before-buy ordering."""

from __future__ import annotations

from pathlib import Path

import pytest

from risk.pre_trade import (
    PreTradeLimits,
    check_pre_trade,
    drawdown_gross_multiplier,
    kill_switch_active,
)
from execution.broker_connector import Order, OrderSide, OrderType


def test_kill_switch_blocks(tmp_path, monkeypatch):
    ks = tmp_path / "KILL_SWITCH"
    ks.write_text("1")
    monkeypatch.setattr("risk.pre_trade.KILL_SWITCH_FILE", ks)
    assert kill_switch_active(ks)
    res = check_pre_trade({"AAPL": 0.05}, limits=PreTradeLimits(require_market_open=False))
    assert res.ok is False
    assert any("Kill switch" in r for r in res.reasons)


def test_name_cap_and_turnover_gate():
    res = check_pre_trade(
        {"AAPL": 0.20},
        current_weights={},
        equity=100_000,
        limits=PreTradeLimits(max_single_name_weight=0.05, require_market_open=False),
    )
    assert res.ok is False
    assert any("weight" in r for r in res.reasons)

    res2 = check_pre_trade(
        {"AAPL": 0.05, "MSFT": 0.05},
        current_weights={},
        equity=100_000,
        limits=PreTradeLimits(max_daily_turnover=0.05, require_market_open=False),
    )
    assert res2.ok is False


def test_drawdown_ladder():
    mult, reset = drawdown_gross_multiplier(90, 100, [
        {"threshold": 0.10, "gross_multiplier": 0.5},
        {"threshold": 0.15, "gross_multiplier": 0.0, "require_manual_reset": True},
    ])
    assert mult == 0.5
    assert reset is False

    mult2, reset2 = drawdown_gross_multiplier(84, 100, [
        {"threshold": 0.10, "gross_multiplier": 0.5},
        {"threshold": 0.15, "gross_multiplier": 0.0, "require_manual_reset": True},
    ])
    assert mult2 == 0.0
    assert reset2 is True


def test_sells_before_buys_sort_key():
    trades = [
        Order("AAA", OrderSide.BUY, 10, OrderType.MARKET),
        Order("BBB", OrderSide.SELL, 10, OrderType.MARKET),
        Order("CCC", OrderSide.BUY, 5, OrderType.LIMIT),
    ]
    trades.sort(key=lambda o: (0 if o.side == OrderSide.SELL else 1, o.symbol))
    assert trades[0].side == OrderSide.SELL
    assert trades[0].symbol == "BBB"
