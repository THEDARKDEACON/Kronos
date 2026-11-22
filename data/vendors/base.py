"""Abstract market data provider interface."""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Dict, List, Optional

import pandas as pd


class MarketDataProvider(ABC):
    """Vendor adapter for point-in-time OHLCV and fundamentals."""

    name: str = "base"

    @abstractmethod
    def fetch_ohlcv(
        self,
        tickers: List[str],
        start_date: pd.Timestamp,
        end_date: pd.Timestamp,
    ) -> Dict[str, pd.DataFrame]:
        """Return per-ticker OHLCV with columns open/high/low/close/volume/timestamps/amount."""

    @abstractmethod
    def fetch_fundamentals(
        self,
        universe_df: pd.DataFrame,
        as_of_date: pd.Timestamp,
    ) -> pd.DataFrame:
        """Return DataFrame indexed by Ticker with PE_Ratio, Debt_To_Equity, Sector."""
