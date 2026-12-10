"""Regressions from paper week 1 (2026-12-03..10): sub-penny limits, stale runs, stale bars."""
import importlib
import sys
from pathlib import Path

import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from execution.broker_connector import OrderSide, round_limit_price
from pipeline.core import _fresh_share


@pytest.mark.parametrize("raw,side,want", [
    (103.74538133239747, OrderSide.BUY, 103.75),
    (302.763465, OrderSide.SELL, 302.76),
    (54.323392500000004, OrderSide.BUY, 54.33),
    (100.0, OrderSide.BUY, 100.0),
    (0.512345, OrderSide.SELL, 0.5123),
])
def test_limit_price_on_tick(raw, side, want):
    got = round_limit_price(raw, side)
    assert got == pytest.approx(want, abs=1e-9)
    tick = 0.01 if got >= 1 else 0.0001
    assert abs(round(got / tick) * tick - got) < 1e-9
    assert (got >= raw) if side == OrderSide.BUY else (got <= raw)


def _bars(last):
    return pd.DataFrame({"timestamps": pd.date_range(end=last, periods=5, freq="B"), "close": 1.0})


def test_fresh_share_flags_week_old_cache():
    now = pd.Timestamp("2026-12-10 10:15", tz="America/New_York")  # Thursday
    stale = {f"T{i}": _bars("2026-12-03") for i in range(9)} | {"X": _bars("2026-12-09")}
    share, expected = _fresh_share(stale, now=now)
    assert expected == pd.Timestamp("2026-12-09")
    assert share == pytest.approx(0.1)
    fresh = {f"T{i}": _bars("2026-12-09") for i in range(10)}
    assert _fresh_share(fresh, now=now)[0] == 1.0


def test_stale_run_does_not_adopt_or_trade(monkeypatch):
    rp = importlib.import_module("scripts.run_production")
    rp._mark_run_start()
    assert rp._run_too_old() is None
    started, ny = rp._RUN_STARTED
    monkeypatch.setattr(rp, "_RUN_STARTED", (started - 43 * 3600, ny))
    assert "min since start" in rp._run_too_old()
    monkeypatch.setattr(rp, "_RUN_STARTED", (started, "2026-12-08"))
    assert "started on 2026-12-08" in rp._run_too_old()

    called = []
    monkeypatch.setattr(rp, "_select_target", lambda r: called.append(1))
    monkeypatch.setattr(rp, "append_audit", lambda *a, **k: None)
    monkeypatch.setattr(rp, "_send_alert", lambda *a, **k: None)
    monkeypatch.setattr(rp, "get_tracker", lambda: None)
    assert rp._execute_portfolio(object(), "paper", "r", None) is None
    assert called == []


def test_yfinance_single_ticker_multiindex(monkeypatch):
    import numpy as np
    from data.vendors import yfinance_provider as yp
    idx = pd.bdate_range("2026-12-01", periods=3)
    fields = ["Open", "High", "Low", "Close", "Volume"]
    multi = pd.DataFrame(np.ones((3, 5)), index=idx,
                         columns=pd.MultiIndex.from_product([["AAPL"], fields]))
    monkeypatch.setattr(yp.yf, "download", lambda *a, **k: multi)
    out = yp.YFinanceProvider().fetch_ohlcv(["AAPL"], idx[0], idx[-1])
    assert len(out["AAPL"]) == 3
    monkeypatch.setattr(yp.yf, "download", lambda *a, **k: pd.DataFrame())
    assert yp.YFinanceProvider().fetch_ohlcv(["AAPL"], idx[0], idx[-1]) == {}


def test_short_to_long_closes_short_only():
    """2026-12-10: Alpaca rejected BUY 62.49 DOW against a 43-share short."""
    from unittest.mock import MagicMock
    from execution.broker_connector import ExecutionEngine, Position
    broker = MagicMock()
    broker.get_account_info.return_value = {"equity": 100000.0}
    broker.get_positions.return_value = {
        "DOW": Position("DOW", -43.0, 25.0, 25.0, 0.0, 0.0),
        "AAPL": Position("AAPL", 10.0, 200.0, 200.0, 0.0, 0.0),
    }
    broker.place_order.return_value = (True, "o")
    broker.get_order_status.return_value = {"status": "filled"}
    ExecutionEngine(broker, transaction_cost_bps=5.0).rebalance_portfolio(
        {"DOW": 0.005, "AAPL": 0.03}
    )
    orders = {c[0][0].symbol: c[0][0] for c in broker.place_order.call_args_list}
    assert orders["DOW"].side == OrderSide.BUY and orders["DOW"].quantity == 43.0
    assert orders["AAPL"].side == OrderSide.BUY and orders["AAPL"].quantity == pytest.approx(5.0, abs=0.01)
