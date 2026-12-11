"""
Pre-paper safety tests (go_live.yaml: kill switch and drawdown ladder must be tested).

They drive scripts.run_production._execute_portfolio with a fake broker and a
fake execution engine, so nothing reaches Alpaca.
"""

import json

import pandas as pd
import pytest

import scripts.run_production as prod
from execution.broker_connector import Position


class FakeBroker:
    def __init__(self, equity, positions):
        self.equity, self.positions = equity, positions

    def connect(self):
        return True

    def get_account_info(self):
        return {"equity": self.equity, "buying_power": self.equity}

    def get_positions(self):
        return self.positions


class FakeEngine:
    calls = []

    def __init__(self, broker):
        pass

    def rebalance_portfolio(self, target_weights):
        FakeEngine.calls.append(dict(target_weights))
        return {"success": True, "fills": []}


def _pos(sym, value, price=100.0):
    return Position(symbol=sym, quantity=value / price, avg_entry_price=price, current_price=price,
                    unrealized_pnl=0.0, realized_pnl=0.0)


@pytest.fixture
def env(monkeypatch, tmp_path):
    FakeEngine.calls = []
    created = []
    monkeypatch.setenv("REQUIRE_MARKET_OPEN", "0")
    monkeypatch.setattr(prod, "DRAWDOWN_STATE", tmp_path / "drawdown_peak.json")
    monkeypatch.setattr(prod, "STANDING_TARGET", tmp_path / "standing_target.json")
    monkeypatch.setattr(prod, "load_halt_state", lambda: {"halted": False})
    monkeypatch.setattr(prod, "get_tracker", lambda: None)
    monkeypatch.setattr(prod, "append_audit", lambda *a, **k: None)
    monkeypatch.setattr(prod, "_send_alert", lambda msg: None)
    monkeypatch.setattr(prod, "ExecutionEngine", FakeEngine)

    def setup(equity, peak, positions, standing, adopted=False, complete=True):
        broker = FakeBroker(equity, positions)
        monkeypatch.setattr(prod, "create_broker", lambda *a, **k: (created.append(1), broker)[1])
        monkeypatch.setattr(prod, "_select_target", lambda result: (dict(standing), adopted, complete))
        # Benchmark pinned at 1.0, so the relative ladder sees the same drawdown as the absolute one
        monkeypatch.setattr(prod, "_benchmark_price", lambda sym: 1.0)
        (tmp_path / "drawdown_peak.json").write_text(json.dumps({"current": equity, "peak": peak,
                                                                 "rel_current": equity, "rel_peak": peak}))
        return created

    return setup


def _result():
    return type("R", (), {"portfolio": pd.DataFrame({"Weight": [0.5, 0.5]}, index=["AAA", "BBB"]),
                          "should_halt": False, "halt_reason": ""})()


def test_kill_switch_blocks_before_any_broker_call(env, monkeypatch):
    import risk.pre_trade as pt
    created = env(100_000, 100_000, {"AAA": _pos("AAA", 50_000)}, {"AAA": 0.5})
    pt.KILL_SWITCH_FILE.parent.mkdir(parents=True, exist_ok=True)
    pt.KILL_SWITCH_FILE.write_text("halt")
    try:
        assert prod._execute_portfolio(_result(), "paper", "run", None) is None
    finally:
        pt.KILL_SWITCH_FILE.unlink()
    assert created == [] and FakeEngine.calls == []


def test_drawdown_beyond_15pct_sells_everything(env):
    held = {"AAA": _pos("AAA", 50_000), "BBB": _pos("BBB", 50_000)}
    env(100_000, 119_000, held, {"AAA": 0.5, "BBB": 0.5})          # ~16% below peak
    report = prod._execute_portfolio(_result(), "paper", "run", None)
    assert FakeEngine.calls == [{}]                                  # empty target = sell all
    assert report["trade_reason"] == "drawdown flatten"


def test_drawdown_10pct_halves_exposure(env):
    held = {"AAA": _pos("AAA", 50_000), "BBB": _pos("BBB", 50_000)}
    env(100_000, 112_500, held, {"AAA": 0.5, "BBB": 0.5})           # ~11% below peak
    prod._execute_portfolio(_result(), "paper", "run", None)
    assert len(FakeEngine.calls) == 1
    assert FakeEngine.calls[0] == pytest.approx({"AAA": 0.25, "BBB": 0.25})


def test_no_drawdown_at_target_does_not_trade(env):
    held = {"AAA": _pos("AAA", 50_000), "BBB": _pos("BBB", 50_000)}
    env(100_000, 100_000, held, {"AAA": 0.5, "BBB": 0.5})
    assert prod._execute_portfolio(_result(), "paper", "run", None) is None
    assert FakeEngine.calls == []


def _bench(monkeypatch, price):
    monkeypatch.setattr(prod, "_benchmark_price", lambda sym: price)
    monkeypatch.setattr(prod, "_drawdown_basis", lambda: ("relative", "SPY"))


def test_relative_ladder_ignores_market_wide_selloff(env, monkeypatch, tmp_path):
    held = {"AAA": _pos("AAA", 40_000), "BBB": _pos("BBB", 40_000)}
    env(80_000, 100_000, held, {"AAA": 0.5, "BBB": 0.5})              # book -20%...
    _bench(monkeypatch, 400.0)                                         # ...and SPY 500 -> 400 (-20%)
    (tmp_path / "drawdown_peak.json").write_text(json.dumps({"peak": 100_000, "rel_peak": 100_000 / 500}))
    assert prod._execute_portfolio(_result(), "paper", "run", None) is None   # at target, no cut
    assert FakeEngine.calls == []
    st = json.loads((tmp_path / "drawdown_peak.json").read_text())
    assert st["basis"] == "relative" and st["rel_peak"] == pytest.approx(200.0)


def test_relative_ladder_flattens_on_underperformance(env, monkeypatch, tmp_path):
    held = {"AAA": _pos("AAA", 50_000), "BBB": _pos("BBB", 50_000)}
    env(100_000, 100_000, held, {"AAA": 0.5, "BBB": 0.5})             # book flat...
    _bench(monkeypatch, 590.0)                                         # ...while SPY 500 -> 590 (-15.3% relative)
    (tmp_path / "drawdown_peak.json").write_text(json.dumps({"peak": 100_000, "rel_peak": 100_000 / 500}))
    report = prod._execute_portfolio(_result(), "paper", "run", None)
    assert FakeEngine.calls == [{}] and report["trade_reason"] == "drawdown flatten"


def test_relative_ladder_falls_back_to_absolute(env, monkeypatch, tmp_path):
    held = {"AAA": _pos("AAA", 50_000), "BBB": _pos("BBB", 50_000)}
    env(100_000, 119_000, held, {"AAA": 0.5, "BBB": 0.5})
    _bench(monkeypatch, None)
    prod._execute_portfolio(_result(), "paper", "run", None)
    assert FakeEngine.calls == [{}]
    assert json.loads((tmp_path / "drawdown_peak.json").read_text())["basis"] == "absolute"
