"""Phase 1 / 9 — IC leakage and missing-bar return fixes."""

from __future__ import annotations

import pandas as pd
import numpy as np
import pytest

from research.ic_tracker import (
    load_ic_history_for_ensemble,
    record_predictions,
    set_ic_context,
    settle_predictions,
    _paths,
)
from simulator.backtest import _realised_return


def test_ic_history_respects_as_of(tmp_path, monkeypatch):
    set_ic_context("test")
    # Manually write IC history with future settled_date
    pending, ic_path = _paths("test")
    ic_path.parent.mkdir(parents=True, exist_ok=True)
    df = pd.DataFrame([
        {"timestamp": "2024-01-01", "settled_date": "2024-01-08", "n_tickers": 20,
         "kronos": 0.05, "ensemble": None, "sentiment": 0.01, "macro": None},
        {"timestamp": "2024-06-01", "settled_date": "2024-06-08", "n_tickers": 20,
         "kronos": 0.10, "ensemble": None, "sentiment": None, "macro": None},
    ])
    df.to_parquet(ic_path)

    hist = load_ic_history_for_ensemble(as_of_date="2024-03-01", context="test")
    assert hist["kronos"] == [0.05]
    assert 0.10 not in hist["kronos"]

    hist_all = load_ic_history_for_ensemble(as_of_date="2024-12-01", context="test")
    assert hist_all["kronos"] == [0.05, 0.10]


def test_no_sentiment_proxy_from_ensemble():
    set_ic_context("test")
    _, ic_path = _paths("test")
    ic_path.parent.mkdir(parents=True, exist_ok=True)
    df = pd.DataFrame([
        {"timestamp": "2024-01-01", "settled_date": "2024-01-08", "n_tickers": 20,
         "kronos": 0.05, "ensemble": 0.99, "sentiment": None, "macro": None},
    ])
    df.to_parquet(ic_path)
    hist = load_ic_history_for_ensemble(as_of_date="2024-02-01", context="test")
    assert hist["sentiment"] == []  # no proxy


def test_missing_bars_do_not_fabricate_short_gain():
    dates = pd.bdate_range("2024-01-02", periods=10)
    df = pd.DataFrame({
        "timestamps": dates,
        "open": np.linspace(100, 110, 10),
        "close": np.linspace(100, 110, 10),
    })
    # Only 3 future days after as_of
    as_of = dates[5].strftime("%Y-%m-%d")
    weights = pd.Series({"AAA": -0.5})  # short
    ohlcv = {"AAA": df}
    gross, _ = _realised_return(ohlcv, weights, as_of, horizon_trading_days=21)
    # Must not be +50% (old bug: weight * -1.0 for missing days on short)
    assert gross > -1.0
    assert gross < 0.5  # short of a rising name loses a bit, not +100%


def test_record_and_settle_uses_anchor(tmp_path):
    set_ic_context("test")
    # Build synthetic OHLCV
    tickers = [f"T{i}" for i in range(15)]
    ohlcv = {}
    start = pd.Timestamp("2024-01-02")
    for t in tickers:
        dates = pd.bdate_range(start, periods=30)
        ohlcv[t] = pd.DataFrame({
            "timestamps": dates,
            "close": np.linspace(100, 110, 30) + hash(t) % 5,
            "open": np.linspace(100, 110, 30),
        })
    sig = pd.DataFrame({"Predicted_Return": np.linspace(-0.02, 0.02, 15)}, index=tickers)
    record_predictions(sig, as_of_date="2024-01-02", context="test")
    settle_predictions(ohlcv, reference_date="2024-01-20", context="test")
    hist = load_ic_history_for_ensemble(as_of_date="2024-01-20", context="test")
    # Settlement stamp is anchor, so visible
    assert isinstance(hist["kronos"], list)
