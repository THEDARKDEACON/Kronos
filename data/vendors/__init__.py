"""Market data vendor adapters for OHLCV and fundamentals."""

from data.vendors.registry import get_active_vendor, get_data_provider

__all__ = ["get_data_provider", "get_active_vendor"]
