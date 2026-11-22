"""Polygon.io daily OHLCV provider."""

from __future__ import annotations

import os
import time
from typing import Dict, List, Optional

import pandas as pd
import requests

from data.vendors.base import MarketDataProvider

POLYGON_API = "https://api.polygon.io/v2/aggs/ticker"


class PolygonProvider(MarketDataProvider):
    """Daily adjusted aggregates from Polygon.io."""

    name = "polygon"

    def __init__(self, api_key: Optional[str] = None):
        self.api_key = api_key or os.getenv("POLYGON_API_KEY")
        if not self.api_key:
            raise ValueError("Polygon requires POLYGON_API_KEY")

    def fetch_ohlcv(
        self,
        tickers: List[str],
        start_date: pd.Timestamp,
        end_date: pd.Timestamp,
    ) -> Dict[str, pd.DataFrame]:
        ohlcv_dict: Dict[str, pd.DataFrame] = {}
        start_ms = int(start_date.timestamp() * 1000)
        end_ms = int(end_date.timestamp() * 1000)

        for ticker in tickers:
            try:
                url = (
                    f"{POLYGON_API}/{ticker}/range/1/day/{start_ms}/{end_ms}"
                    f"?adjusted=true&sort=asc&limit=50000&apiKey={self.api_key}"
                )
                resp = requests.get(url, timeout=30)
                if resp.status_code == 429:
                    time.sleep(2)
                    resp = requests.get(url, timeout=30)
                resp.raise_for_status()
                results = resp.json().get("results", [])
                if not results:
                    continue

                df = pd.DataFrame(results)
                df = df.rename(
                    columns={
                        "o": "open",
                        "h": "high",
                        "l": "low",
                        "c": "close",
                        "v": "volume",
                        "t": "ts_ms",
                    }
                )
                df["timestamps"] = pd.to_datetime(df["ts_ms"], unit="ms")
                df = df[df["timestamps"] <= end_date]
                df["amount"] = df["close"] * df["volume"]
                ohlcv_dict[ticker] = df[
                    ["open", "high", "low", "close", "volume", "timestamps", "amount"]
                ].reset_index(drop=True)
            except Exception as exc:
                print(f"   [Polygon] {ticker}: {exc}")
        return ohlcv_dict

    def fetch_fundamentals(
        self,
        universe_df: pd.DataFrame,
        as_of_date: pd.Timestamp,
    ) -> pd.DataFrame:
        raise NotImplementedError(
            "Polygon provider supplies OHLCV only; use Sharadar or yfinance for fundamentals"
        )
