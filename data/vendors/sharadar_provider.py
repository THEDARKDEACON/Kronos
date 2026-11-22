"""Sharadar fundamentals and EOD prices via Nasdaq Data Link."""

from __future__ import annotations

import os
import time
from typing import Dict, List, Optional

import pandas as pd
import requests

from data.vendors.base import MarketDataProvider

NASDAQ_API = "https://data.nasdaq.com/api/v3/datatables/SHARADAR"


class SharadarProvider(MarketDataProvider):
    """
    Sharadar tables on Nasdaq Data Link.

    - SF1: fundamentals with ``datekey`` (PIT availability date)
    - SEP: split-adjusted EOD prices
  """

    name = "sharadar"

    def __init__(self, api_key: Optional[str] = None):
        self.api_key = (
            api_key
            or os.getenv("NASDAQ_DATA_LINK_API_KEY")
            or os.getenv("SHARADAR_API_KEY")
        )
        if not self.api_key:
            raise ValueError(
                "Sharadar requires NASDAQ_DATA_LINK_API_KEY or SHARADAR_API_KEY"
            )

    def _get(self, table: str, params: dict, max_retries: int = 3) -> dict:
        url = f"{NASDAQ_API}/{table}.json"
        params = {**params, "api_key": self.api_key}
        for attempt in range(max_retries):
            resp = requests.get(url, params=params, timeout=30)
            if resp.status_code == 429 and attempt < max_retries - 1:
                time.sleep(2 ** (attempt + 1))
                continue
            resp.raise_for_status()
            return resp.json()
        raise RuntimeError(f"Sharadar request failed after {max_retries} attempts")

    def fetch_ohlcv(
        self,
        tickers: List[str],
        start_date: pd.Timestamp,
        end_date: pd.Timestamp,
    ) -> Dict[str, pd.DataFrame]:
        ohlcv_dict: Dict[str, pd.DataFrame] = {}
        for ticker in tickers:
            try:
                payload = self._get(
                    "SEP",
                    {
                        "ticker": ticker,
                        "date.gte": start_date.strftime("%Y-%m-%d"),
                        "date.lte": end_date.strftime("%Y-%m-%d"),
                        "qopts.columns": "ticker,date,open,high,low,close,volume",
                        "per_page": 10000,
                    },
                )
                rows = payload.get("datatable", {}).get("data", [])
                if not rows:
                    continue

                df = pd.DataFrame(
                    rows,
                    columns=["ticker", "timestamps", "open", "high", "low", "close", "volume"],
                )
                df["timestamps"] = pd.to_datetime(df["timestamps"])
                df["amount"] = df["close"] * df["volume"]
                ohlcv_dict[ticker] = df.sort_values("timestamps").reset_index(drop=True)
            except Exception as exc:
                print(f"   [Sharadar SEP] {ticker}: {exc}")
        return ohlcv_dict

    def fetch_fundamentals(
        self,
        universe_df: pd.DataFrame,
        as_of_date: pd.Timestamp,
    ) -> pd.DataFrame:
        as_of_str = as_of_date.strftime("%Y-%m-%d")
        rows = []

        for _, row in universe_df.iterrows():
            ticker = row["Ticker"]
            sector = row.get("Sector", "Unknown")
            try:
                payload = self._get(
                    "SF1",
                    {
                        "ticker": ticker,
                        "dimension": "MRQ",
                        "datekey.lte": as_of_str,
                        "qopts.columns": "ticker,datekey,pe,de,equity,netinccmn",
                        "per_page": 1,
                        "order": "desc",
                    },
                )
                data = payload.get("datatable", {}).get("data", [])
                if not data:
                    rows.append(
                        {
                            "Ticker": ticker,
                            "Sector": sector,
                            "PE_Ratio": None,
                            "Debt_To_Equity": None,
                            "DateKey": None,
                        }
                    )
                    continue

                _, datekey, pe, de, _equity, _eps = data[0]
                rows.append(
                    {
                        "Ticker": ticker,
                        "Sector": sector,
                        "PE_Ratio": float(pe) if pe is not None else None,
                        "Debt_To_Equity": float(de) if de is not None else None,
                        "DateKey": datekey,
                    }
                )
            except Exception as exc:
                print(f"   [Sharadar SF1] {ticker}: {exc}")
                rows.append(
                    {
                        "Ticker": ticker,
                        "Sector": sector,
                        "PE_Ratio": None,
                        "Debt_To_Equity": None,
                        "DateKey": None,
                    }
                )

        if not rows:
            return pd.DataFrame(columns=["Sector", "PE_Ratio", "Debt_To_Equity"])

        return pd.DataFrame(rows).set_index("Ticker")
