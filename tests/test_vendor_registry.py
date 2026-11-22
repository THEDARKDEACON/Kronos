"""Tests for vendor data provider routing."""

import os
from unittest.mock import MagicMock, patch

import pandas as pd
import pytest

from data.vendors.registry import (
    get_active_vendor,
    get_data_provider,
    reset_provider_cache,
    resolve_vendor_config,
)
from data.vendors.yfinance_provider import YFinanceProvider


@pytest.fixture(autouse=True)
def _clear_provider_cache():
    reset_provider_cache()
    yield
    reset_provider_cache()


def test_resolve_yfinance_default(monkeypatch):
    monkeypatch.delenv("DATA_VENDOR", raising=False)
    monkeypatch.delenv("NASDAQ_DATA_LINK_API_KEY", raising=False)
    monkeypatch.delenv("POLYGON_API_KEY", raising=False)
    assert resolve_vendor_config() == ("yfinance", "yfinance")


def test_resolve_auto_with_polygon(monkeypatch):
    monkeypatch.setenv("DATA_VENDOR", "auto")
    monkeypatch.setenv("POLYGON_API_KEY", "test-polygon")
    monkeypatch.delenv("NASDAQ_DATA_LINK_API_KEY", raising=False)
    assert resolve_vendor_config() == ("polygon", "yfinance")


def test_resolve_auto_with_sharadar(monkeypatch):
    monkeypatch.setenv("DATA_VENDOR", "auto")
    monkeypatch.setenv("NASDAQ_DATA_LINK_API_KEY", "test-sharadar")
    monkeypatch.delenv("POLYGON_API_KEY", raising=False)
    assert resolve_vendor_config() == ("sharadar", "sharadar")


def test_get_data_provider_yfinance(monkeypatch):
    monkeypatch.setenv("DATA_VENDOR", "yfinance")
    provider = get_data_provider()
    assert isinstance(provider, YFinanceProvider)
    assert get_active_vendor() == "yfinance"


def test_yfinance_fetch_ohlcv_shape(monkeypatch):
    dates = pd.date_range("2024-01-01", periods=5, freq="D")
    mock_df = pd.DataFrame(
        {
            "Open": [100, 101, 102, 103, 104],
            "High": [101, 102, 103, 104, 105],
            "Low": [99, 100, 101, 102, 103],
            "Close": [100.5, 101.5, 102.5, 103.5, 104.5],
            "Volume": [1e6] * 5,
        },
        index=dates,
    )

    with patch("data.vendors.yfinance_provider.yf.download", return_value=mock_df):
        provider = YFinanceProvider()
        out = provider.fetch_ohlcv(
            ["AAPL"],
            pd.Timestamp("2024-01-01"),
            pd.Timestamp("2024-01-05"),
        )

    assert "AAPL" in out
    df = out["AAPL"]
    assert {"open", "high", "low", "close", "volume", "timestamps", "amount"}.issubset(df.columns)
    assert len(df) == 5


def test_composite_falls_back_missing_ohlcv(monkeypatch):
    monkeypatch.setenv("DATA_VENDOR", "polygon")
    monkeypatch.setenv("POLYGON_API_KEY", "test-polygon")

    primary = MagicMock()
    primary.fetch_ohlcv.return_value = {}
    fallback_df = pd.DataFrame(
        {
            "open": [1.0],
            "high": [1.0],
            "low": [1.0],
            "close": [1.0],
            "volume": [100.0],
            "timestamps": [pd.Timestamp("2024-01-01")],
            "amount": [100.0],
        }
    )

    with patch("data.vendors.registry.PolygonProvider", return_value=primary), \
         patch.object(YFinanceProvider, "fetch_ohlcv", return_value={"AAPL": fallback_df}):
        reset_provider_cache()
        provider = get_data_provider()
        out = provider.fetch_ohlcv(
            ["AAPL"],
            pd.Timestamp("2024-01-01"),
            pd.Timestamp("2024-01-01"),
        )

    assert "AAPL" in out
    primary.fetch_ohlcv.assert_called_once()
