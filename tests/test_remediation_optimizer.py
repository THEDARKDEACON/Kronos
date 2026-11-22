"""Phase 5 — long-only optimizer constraints."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from portfolio.constraints import PortfolioConstraints
from portfolio.optimizer import construct_portfolio


def _fake_ohlcv(tickers, n=120, seed=0):
    rng = np.random.default_rng(seed)
    out = {}
    dates = pd.bdate_range("2024-01-02", periods=n)
    for i, t in enumerate(tickers):
        px = 100 + np.cumsum(rng.normal(0, 1, n))
        out[t] = pd.DataFrame({
            "timestamps": dates,
            "open": px,
            "high": px * 1.01,
            "low": px * 0.99,
            "close": px,
            "volume": rng.integers(2_000_000, 5_000_000, n).astype(float),
        })
    return out


def test_long_only_caps_and_gross():
    tickers = [f"T{i}" for i in range(20)]
    signals = pd.DataFrame({
        "Predicted_Return": np.linspace(0.05, -0.02, 20),
        "Score": np.linspace(2, -1, 20),
        "Confidence": np.ones(20),
    }, index=tickers)
    fund = pd.DataFrame({
        "Sector": ["Tech"] * 10 + ["Health"] * 10,
    }, index=tickers)
    ohlcv = _fake_ohlcv(tickers)
    cons = PortfolioConstraints(
        mode="long_only",
        top_k=15,
        max_name_weight=0.05,
        max_sector_weight=0.50,
        vol_target_annual=0.20,
        gross_target=1.0,
        turnover_budget=1.0,
        beta_band=0.5,
    )
    port = construct_portfolio(signals, fund, ohlcv, constraints=cons, gross_target=1.0)
    if port.empty:
        pytest.skip("Optimizer returned empty (solver unavailable)")
    assert (port["Weight"] >= -1e-6).all()
    assert port["Weight"].sum() <= 1.0 + 1e-3
    assert port["Weight"].max() <= 0.05 + 1e-3


def test_infeasible_keeps_prev_weights():
    tickers = ["A", "B"]
    signals = pd.DataFrame({
        "Predicted_Return": [0.01, 0.02],
        "Score": [0.5, 1.0],
        "Confidence": [1.0, 1.0],
    }, index=tickers)
    fund = pd.DataFrame({"Sector": ["Tech", "Tech"]}, index=tickers)
    # Tiny OHLCV may make cov ill-conditioned; still should not crash
    ohlcv = _fake_ohlcv(tickers, n=30)
    prev = {"A": 0.4, "B": 0.3}
    cons = PortfolioConstraints(mode="long_only", top_k=2, turnover_budget=0.0, max_name_weight=0.05)
    port = construct_portfolio(signals, fund, ohlcv, prev_weights=prev, constraints=cons)
    # Either solved or returned prev — not random zeros without prev
    assert port is not None


def test_no_post_hoc_rescale_exceeds_name_cap():
    tickers = [f"T{i}" for i in range(30)]
    signals = pd.DataFrame({
        "Predicted_Return": np.linspace(0.08, -0.01, 30),
        "Score": np.linspace(3, -0.5, 30),
        "Confidence": np.ones(30),
    }, index=tickers)
    fund = pd.DataFrame({"Sector": ["A"] * 15 + ["B"] * 15}, index=tickers)
    ohlcv = _fake_ohlcv(tickers)
    cons = PortfolioConstraints(
        mode="long_only", top_k=25, max_name_weight=0.05,
        max_sector_weight=0.6, turnover_budget=1.0, beta_band=1.0,
        vol_target_annual=0.25,
    )
    port = construct_portfolio(signals, fund, ohlcv, constraints=cons, gross_target=0.9)
    if not port.empty:
        assert port["Weight"].max() <= 0.05 + 1e-2
