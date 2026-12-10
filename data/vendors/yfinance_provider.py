"""Yahoo Finance fallback provider (default, no API key required)."""

from __future__ import annotations

import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import Dict, List

import pandas as pd
import yfinance as yf

from data.vendors.base import MarketDataProvider


def _fetch_pit_fundamental_row(
    ticker: str, sector: str, as_of_date: pd.Timestamp, max_retries: int = 3
) -> dict:
    allowed_date = as_of_date - pd.Timedelta(days=90)
    result = {"Ticker": ticker, "Sector": sector, "PE_Ratio": None, "Debt_To_Equity": None}
    for attempt in range(max_retries):
        try:
            stock = yf.Ticker(ticker)
            if as_of_date.date() == pd.Timestamp.now().date():
                info = stock.info
                result["PE_Ratio"] = info.get("trailingPE")
                result["Debt_To_Equity"] = info.get("debtToEquity")
                return result

            bs = stock.quarterly_balance_sheet
            inc = stock.quarterly_income_stmt
            if bs.empty or inc.empty:
                return result

            valid_cols = [
                col for col in bs.columns
                if isinstance(col, pd.Timestamp) and col <= allowed_date
            ]
            if not valid_cols:
                return result

            target_qtr = max(valid_cols)
            try:
                total_debt = bs.loc["Total Debt", target_qtr] if "Total Debt" in bs.index else 0
                equity = (
                    bs.loc["Stockholders Equity", target_qtr]
                    if "Stockholders Equity" in bs.index
                    else None
                )
                if equity and equity > 0:
                    result["Debt_To_Equity"] = (total_debt / equity) * 100
            except KeyError:
                pass
            try:
                eps = inc.loc["Basic EPS", target_qtr] if "Basic EPS" in inc.index else None
                if eps and eps > 0:
                    hist_price = stock.history(
                        start=as_of_date, end=as_of_date + pd.Timedelta(days=3)
                    )
                    if not hist_price.empty:
                        result["PE_Ratio"] = hist_price.iloc[0]["Close"] / (eps * 4)
            except KeyError:
                pass
            return result
        except Exception:
            if attempt < max_retries - 1:
                time.sleep(2 ** attempt)
    return result


class YFinanceProvider(MarketDataProvider):
    name = "yfinance"

    def fetch_ohlcv(
        self,
        tickers: List[str],
        start_date: pd.Timestamp,
        end_date: pd.Timestamp,
    ) -> Dict[str, pd.DataFrame]:
        if not tickers:
            return {}

        data = yf.download(
            tickers,
            start=start_date.strftime("%Y-%m-%d"),
            end=(end_date + pd.Timedelta(days=1)).strftime("%Y-%m-%d"),
            group_by="ticker",
            progress=False,
            auto_adjust=True,
        )

        ohlcv_dict: Dict[str, pd.DataFrame] = {}
        for ticker in tickers:
            # group_by="ticker" gives (ticker, field) columns, for one ticker too in
            # yfinance >= 0.2.48; a failed download can come back empty or flat.
            if hasattr(data.columns, "levels"):
                if ticker in data.columns.get_level_values(0):
                    df = data[ticker]
                elif ticker in data.columns.get_level_values(-1):
                    df = data.xs(ticker, axis=1, level=-1)
                else:
                    continue
            elif len(tickers) == 1:
                df = data
            else:
                continue
            df = df.dropna(how="all")

            if len(df) == 0:
                continue

            df = df.rename(
                columns={
                    "Open": "open",
                    "High": "high",
                    "Low": "low",
                    "Close": "close",
                    "Volume": "volume",
                }
            )
            if not {"open", "high", "low", "close", "volume"} <= set(df.columns):
                continue
            df = df[["open", "high", "low", "close", "volume"]].dropna().copy()
            df = df[df.index <= end_date]
            df["timestamps"] = df.index
            df["amount"] = df["close"] * df["volume"]
            ohlcv_dict[ticker] = df.reset_index(drop=True)

        return ohlcv_dict

    def fetch_fundamentals(
        self,
        universe_df: pd.DataFrame,
        as_of_date: pd.Timestamp,
    ) -> pd.DataFrame:
        rows = []
        with ThreadPoolExecutor(max_workers=8) as executor:
            futures = [
                executor.submit(
                    _fetch_pit_fundamental_row, row["Ticker"], row["Sector"], as_of_date
                )
                for _, row in universe_df.iterrows()
            ]
            for future in as_completed(futures):
                rows.append(future.result())

        if not rows:
            return pd.DataFrame(columns=["Sector", "PE_Ratio", "Debt_To_Equity"])

        return pd.DataFrame(rows).set_index("Ticker")
