"""Tests for backtest production parity (halt, long_only)."""

from unittest.mock import MagicMock, patch

import numpy as np
import pandas as pd
import pytest

from pipeline.core import PipelineResult
from simulator.backtest import WalkForwardBacktest, _ohlcv_prefetch_end_date


def _minimal_ohlcv(tickers, n=400):
    dates = pd.date_range("2023-01-01", periods=n, freq="D")
    out = {}
    for i, t in enumerate(tickers):
        base = 100 + i * 10
        out[t] = pd.DataFrame({
            "open": np.linspace(base, base + 20, n),
            "high": np.linspace(base + 5, base + 25, n),
            "low": np.linspace(base - 5, base + 15, n),
            "close": np.linspace(base + 2, base + 22, n),
            "volume": np.full(n, 1e6),
            "amount": np.zeros(n),
            "timestamps": dates,
        })
    return out


def test_ohlcv_prefetch_end_date_caps_at_horizon():
    cap = _ohlcv_prefetch_end_date("2020-06-01")
    assert pd.Timestamp(cap) <= pd.Timestamp("2020-07-15")


def test_backtest_halt_holds_prior_weights(monkeypatch):
    tickers = ["AAPL", "MSFT"]
    ohlcv = _minimal_ohlcv(tickers)

    portfolio = pd.DataFrame({
        "Weight": [0.6, 0.4],
        "Sector": ["Tech", "Tech"],
        "Position": ["LONG", "LONG"],
        "Predicted_Return": [0.01, 0.02],
    }, index=tickers)

    def fake_run_pipeline(**kwargs):
        return PipelineResult(
            portfolio=portfolio,
            signals=pd.DataFrame(),
            kronos_signals=pd.DataFrame(),
            fundamentals_df=pd.DataFrame(),
            ohlcv_dict=kwargs.get("ohlcv_override", {}),
            safe_tickers=tickers,
            should_halt=True,
            halt_reason="VIX > 40",
        )

    monkeypatch.setattr("simulator.backtest.run_pipeline", fake_run_pipeline)
    monkeypatch.setattr(
        "simulator.backtest.get_universe",
        lambda as_of_date=None: pd.DataFrame({"Ticker": tickers, "Sector": ["Tech"] * 2}),
    )
    monkeypatch.setattr(
        "simulator.backtest.get_fundamentals",
        lambda universe, as_of_date=None: pd.DataFrame(
            {"Sector": ["Tech"] * 2, "PE_Ratio": [20.0] * 2, "Debt_To_Equity": [30.0] * 2},
            index=tickers,
        ),
    )
    monkeypatch.setattr("simulator.backtest.get_historical_ohlcv", lambda *a, **k: ohlcv)
    monkeypatch.setattr("data.corporate_actions.adjust_universe_prices", lambda d, s, e: d)

    sim = WalkForwardBacktest(
        start_date="2024-01-01",
        end_date="2024-02-01",
        universe_limit=2,
        strict_pit=False,
        use_ensemble=False,
    )
    sim.ohlcv_dict = ohlcv
    sim.seed_tickers = tickers
    sim.previous_weights = pd.Series({"AAPL": 0.5, "MSFT": 0.5})

    sim.step("2024-01-01")

    assert sim.equity_curve[-1]["should_halt"] is True
    assert sim.equity_curve[-1]["halt_reason"] == "VIX > 40"
    assert sim.equity_curve[-1]["turnover_cost"] == 0.0
    assert sim.previous_weights.equals(pd.Series({"AAPL": 0.5, "MSFT": 0.5}))


def test_backtest_passes_long_only(monkeypatch):
    tickers = ["AAPL"]
    ohlcv = _minimal_ohlcv(tickers)
    captured = []

    portfolio = pd.DataFrame({
        "Weight": [1.0],
        "Sector": ["Tech"],
        "Position": ["LONG"],
        "Predicted_Return": [0.01],
    }, index=tickers)

    def fake_run_pipeline(**kwargs):
        captured.append(kwargs)
        return PipelineResult(
            portfolio=portfolio,
            signals=pd.DataFrame(),
            kronos_signals=pd.DataFrame(),
            fundamentals_df=pd.DataFrame(),
            ohlcv_dict=ohlcv,
            safe_tickers=tickers,
        )

    monkeypatch.setattr("simulator.backtest.run_pipeline", fake_run_pipeline)
    monkeypatch.setattr(
        "simulator.backtest.get_universe",
        lambda as_of_date=None: pd.DataFrame({"Ticker": tickers, "Sector": ["Tech"]}),
    )
    monkeypatch.setattr(
        "simulator.backtest.get_fundamentals",
        lambda universe, as_of_date=None: pd.DataFrame(
            {"Sector": ["Tech"], "PE_Ratio": [20.0], "Debt_To_Equity": [30.0]},
            index=tickers,
        ),
    )
    monkeypatch.setattr("simulator.backtest.get_historical_ohlcv", lambda *a, **k: ohlcv)

    sim = WalkForwardBacktest(
        start_date="2024-01-01",
        end_date="2024-02-01",
        universe_limit=1,
        strict_pit=False,
        use_ensemble=False,
        long_only=True,
    )
    sim.ohlcv_dict = ohlcv
    sim.seed_tickers = tickers
    sim.step("2024-01-01")

    assert captured[0]["long_only"] is True
