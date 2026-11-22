"""Vendor selection and composite routing."""

from __future__ import annotations

import os
from functools import lru_cache
from typing import Dict, List, Optional, Tuple

import pandas as pd

from data.vendors.base import MarketDataProvider
from data.vendors.polygon_provider import PolygonProvider
from data.vendors.sharadar_provider import SharadarProvider
from data.vendors.yfinance_provider import YFinanceProvider


class CompositeProvider(MarketDataProvider):
    """Route OHLCV and fundamentals to different backends with yfinance fallback."""

    name = "composite"

    def __init__(
        self,
        ohlcv_provider: MarketDataProvider,
        fundamentals_provider: MarketDataProvider,
        fallback: YFinanceProvider,
    ):
        self.ohlcv_provider = ohlcv_provider
        self.fundamentals_provider = fundamentals_provider
        self.fallback = fallback

    def fetch_ohlcv(
        self,
        tickers: List[str],
        start_date: pd.Timestamp,
        end_date: pd.Timestamp,
    ) -> Dict[str, pd.DataFrame]:
        primary = self.ohlcv_provider.fetch_ohlcv(tickers, start_date, end_date)
        missing = [t for t in tickers if t not in primary or primary[t].empty]
        if missing:
            print(f"   [Vendor] OHLCV fallback for {len(missing)} tickers via yfinance")
            fb = self.fallback.fetch_ohlcv(missing, start_date, end_date)
            primary.update(fb)
        return primary

    def fetch_fundamentals(
        self,
        universe_df: pd.DataFrame,
        as_of_date: pd.Timestamp,
    ) -> pd.DataFrame:
        try:
            return self.fundamentals_provider.fetch_fundamentals(universe_df, as_of_date)
        except NotImplementedError:
            return self.fallback.fetch_fundamentals(universe_df, as_of_date)


def _has_sharadar_key() -> bool:
    return bool(os.getenv("NASDAQ_DATA_LINK_API_KEY") or os.getenv("SHARADAR_API_KEY"))


def _has_polygon_key() -> bool:
    return bool(os.getenv("POLYGON_API_KEY"))


def resolve_vendor_config() -> Tuple[str, str]:
    """
    Return (ohlcv_vendor, fundamentals_vendor) from DATA_VENDOR env.

    DATA_VENDOR: yfinance | sharadar | polygon | auto (default: auto)
    """
    vendor = os.getenv("DATA_VENDOR", "auto").lower().strip()

    if vendor == "yfinance":
        return "yfinance", "yfinance"
    if vendor == "sharadar":
        return "sharadar", "sharadar"
    if vendor == "polygon":
        # Polygon OHLCV + best available fundamentals
        fund = "sharadar" if _has_sharadar_key() else "yfinance"
        return "polygon", fund
    if vendor == "auto":
        ohlcv = "polygon" if _has_polygon_key() else ("sharadar" if _has_sharadar_key() else "yfinance")
        fund = "sharadar" if _has_sharadar_key() else "yfinance"
        return ohlcv, fund

    raise ValueError(
        f"Unknown DATA_VENDOR={vendor!r}. Use yfinance, sharadar, polygon, or auto."
    )


def get_active_vendor() -> str:
    """Human-readable description of active vendor routing."""
    ohlcv_v, fund_v = resolve_vendor_config()
    if ohlcv_v == fund_v:
        return ohlcv_v
    return f"ohlcv={ohlcv_v}, fundamentals={fund_v}"


def _build_provider(name: str) -> MarketDataProvider:
    if name == "yfinance":
        return YFinanceProvider()
    if name == "sharadar":
        return SharadarProvider()
    if name == "polygon":
        return PolygonProvider()
    raise ValueError(f"Unknown provider: {name}")


@lru_cache(maxsize=1)
def get_data_provider() -> MarketDataProvider:
    ohlcv_name, fund_name = resolve_vendor_config()
    fallback = YFinanceProvider()

    if ohlcv_name == fund_name:
        return _build_provider(ohlcv_name)

    return CompositeProvider(
        ohlcv_provider=_build_provider(ohlcv_name),
        fundamentals_provider=_build_provider(fund_name),
        fallback=fallback,
    )


def reset_provider_cache() -> None:
    """Clear cached provider (for tests)."""
    get_data_provider.cache_clear()
