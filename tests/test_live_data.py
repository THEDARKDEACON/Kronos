"""Tests for dashboard live data loaders."""

import json
from pathlib import Path

import pandas as pd
import pytest

from dashboard.live_data import (
    _equity_delta_pct,
    compute_drift,
    load_equity_history,
    load_live_news,
    load_target_portfolio,
    BrokerState,
)


def test_load_target_portfolio_prefers_latest(tmp_path, monkeypatch):
    cache = tmp_path / "cache"
    cache.mkdir()
    monkeypatch.setattr("dashboard.live_data.CACHE_DIR", cache)

    older = pd.DataFrame({"Weight": [0.1]}, index=["AAPL"])
    older.to_parquet(cache / "positions_20250101_120000.parquet")

    latest = pd.DataFrame({"Weight": [0.2]}, index=["MSFT"])
    latest.to_parquet(cache / "latest_positions.parquet")

    df = load_target_portfolio()
    assert df is not None
    assert "MSFT" in df.index
    assert df.loc["MSFT", "Weight"] == 0.2


def test_compute_drift():
    target = pd.DataFrame({"Weight": [0.10, -0.05]}, index=["AAPL", "MSFT"])
    broker = BrokerState(
        account={"equity": 100000},
        positions=pd.DataFrame({
            "Weight": [0.08, -0.03],
        }, index=["AAPL", "MSFT"]),
        timestamp=pd.Timestamp.now(),
    )
    drift = compute_drift(target, broker)
    assert drift is not None
    assert drift.loc[drift["Ticker"] == "AAPL", "Drift"].iloc[0] == pytest.approx(-0.02)


def test_load_equity_history_from_cache(tmp_path, monkeypatch):
    cache = tmp_path / "cache"
    cache.mkdir()
    monkeypatch.setattr("dashboard.live_data.CACHE_DIR", cache)
    monkeypatch.setattr("dashboard.live_data.EQUITY_HISTORY_PATH", cache / "equity_history.json")
    monkeypatch.delenv("ALPACA_API_KEY", raising=False)

    with open(cache / "equity_history.json", "w") as f:
        json.dump(
            {
                "series": [
                    {"date": "2025-01-01", "value": 100000, "source": "cache"},
                    {"date": "2025-01-02", "value": 101000, "source": "cache"},
                ]
            },
            f,
        )

    rows = load_equity_history(days=30)
    assert len(rows) == 2
    assert rows[-1]["value"] == 101000
    assert rows[-1]["drawdown"] == 0.0


def test_equity_delta_pct():
    series = [
        {"date": "a", "value": 100},
        {"date": "b", "value": 105},
    ]
    assert _equity_delta_pct(series) == pytest.approx(0.05)


def test_load_live_news_from_cache(tmp_path, monkeypatch):
    cache = tmp_path / "cache"
    cache.mkdir()
    monkeypatch.setattr("dashboard.live_data.CACHE_DIR", cache)

    with open(cache / "latest_news.json", "w") as f:
        json.dump(
            {
                "updated_at": "2025-01-01T00:00:00Z",
                "articles": [
                    {"ticker": "AAPL", "title": "Apple rises", "score": 0.4},
                ],
            },
            f,
        )

    rows = load_live_news()
    assert len(rows) == 1
    assert rows[0]["ticker"] == "AAPL"
