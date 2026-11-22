import pandas as pd
import requests
import os
from typing import List, Dict, Optional
from datetime import datetime

from data.vendors.registry import get_active_vendor, get_data_provider

try:
    from config.paths import get_data_cache_dir
    CACHE_DIR = str(get_data_cache_dir())
except Exception:
    CACHE_DIR = os.getenv("KRONOS_LEGACY_CACHE", "data/cache")


def _load_pit_universe_snapshot(target_date) -> Optional[pd.DataFrame]:
    """
    Load the latest on-or-before PIT universe snapshot for target_date.

    build_pit_universe.py writes annual files (YYYY-01-01). Monthly walk-forward
    steps resolve to the most recent snapshot not after the as-of date.
    """
    exact = os.path.join(CACHE_DIR, f"sp500_universe_{target_date}.parquet")
    if os.path.exists(exact):
        print(f"Loading S&P 500 universe from cache for {target_date}...")
        return pd.read_parquet(exact)

    candidates = []
    for fname in os.listdir(CACHE_DIR):
        if not fname.startswith("sp500_universe_") or not fname.endswith(".parquet"):
            continue
        date_str = fname[len("sp500_universe_") : -len(".parquet")]
        try:
            snap_date = pd.Timestamp(date_str).date()
        except (ValueError, TypeError):
            continue
        if snap_date <= target_date:
            candidates.append((snap_date, os.path.join(CACHE_DIR, fname)))

    if not candidates:
        return None

    snap_date, path = max(candidates, key=lambda x: x[0])
    if snap_date != target_date:
        print(
            f"Loading PIT universe snapshot {snap_date} for as-of {target_date} "
            f"(nearest on-or-before annual snapshot)..."
        )
    else:
        print(f"Loading S&P 500 universe from cache for {target_date}...")
    return pd.read_parquet(path)


def get_universe(as_of_date: Optional[str] = None) -> pd.DataFrame:
    """Fetch S&P 500 constituents from Wikipedia with daily caching.

    Enforces strict Point-In-Time (PIT) validation if as_of_date is provided.
    Uses the nearest on-or-before cached snapshot when an exact-date file is missing
    (e.g. monthly rebalance dates use annual `build_pit_universe` snapshots).
    """
    import io
    from datetime import date as _date

    os.makedirs(CACHE_DIR, exist_ok=True)
    
    target_date = pd.Timestamp(as_of_date).date() if as_of_date else _date.today()

    if as_of_date:
        pit_df = _load_pit_universe_snapshot(target_date)
        if pit_df is not None:
            return pit_df
        raise ValueError(
            f"DataProvenanceError: Strict PIT enforcement failed. "
            f"No universe snapshot on or before {target_date}. "
            f"Run: python scripts/build_pit_universe.py --start-year <year>"
        )

    cache_file = os.path.join(CACHE_DIR, f"sp500_universe_{target_date}.parquet")
    if os.path.exists(cache_file):
        print(f"Loading S&P 500 universe from cache for {target_date}...")
        return pd.read_parquet(cache_file)
    url = "https://en.wikipedia.org/wiki/List_of_S%26P_500_companies"
    try:
        resp = requests.get(
            url,
            headers={'User-Agent': 'KronosQuant/1.0 (research)'},
            timeout=15,
        )
        resp.raise_for_status()
        tables = pd.read_html(io.StringIO(resp.text))
        df = tables[0][['Symbol', 'GICS Sector']].rename(
            columns={'Symbol': 'Ticker', 'GICS Sector': 'Sector'}
        )
        df['Ticker'] = df['Ticker'].str.replace('.', '-', regex=False)
        df.to_parquet(cache_file)
        print(f"Universe cached: {len(df)} tickers")
        return df
    except Exception as exc:
        # Graceful fallback: use the most recently cached universe file
        candidates = sorted(
            [f for f in os.listdir(CACHE_DIR) if f.startswith('sp500_universe_')]
        )
        if candidates:
            fallback = os.path.join(CACHE_DIR, candidates[-1])
            print(f"[WARNING] Wikipedia scrape failed ({exc}). Using cached universe: {candidates[-1]}")
            return pd.read_parquet(fallback)
        raise RuntimeError(
            f"Cannot fetch S&P 500 universe and no cache available: {exc}"
        ) from exc

def get_fundamentals(universe_df: pd.DataFrame, as_of_date: Optional[str] = None) -> pd.DataFrame:
    target_ts = pd.Timestamp(as_of_date) if as_of_date else pd.Timestamp.now()
    vendor = get_active_vendor()
    cache_file = os.path.join(
        CACHE_DIR, f"fundamentals_{target_ts.date()}_{vendor.replace('=', '_').replace(',', '')}.parquet"
    )

    if os.path.exists(cache_file):
        df = pd.read_parquet(cache_file)
        if len(df) > 0:
            print(f"Loading Fundamentals from local Parquet Cache for [{target_ts.date()}] ({vendor})...")
            return df
        print(
            f"[WARNING] Empty fundamentals cache for [{target_ts.date()}] — refetching "
            f"({cache_file})"
        )

    print(f"API Fetching PiT fundamentals as of [{target_ts.date()}] via {vendor}...")
    provider = get_data_provider()
    df = provider.fetch_fundamentals(universe_df, target_ts)

    if len(df) > 0:
        df.to_parquet(cache_file)
    return df

def get_historical_ohlcv(tickers: List[str], as_of_date: Optional[str] = None, lookback_days: int = 400, incremental: bool = True) -> Dict[str, pd.DataFrame]:
    """
    Fetch historical OHLCV data with intelligent caching and incremental updates.
    
    Args:
        tickers: List of ticker symbols
        as_of_date: Target end date for data
        lookback_days: Historical days to fetch
        incremental: If True, only fetch missing data since last cache
    """
    if not tickers:
        print("Warning: Ticker list is empty. Skipping OHLCV fetch.")
        return {}
        
    target_ts = pd.Timestamp(as_of_date) if as_of_date else pd.Timestamp.now()
    vendor = get_active_vendor().replace("=", "_").replace(",", "")
    # M-11: include ticker count, lookback, and vendor in key
    cache_file = os.path.join(
        CACHE_DIR, f"ohlcv_{target_ts.date()}_{len(tickers)}t_{lookback_days}d_{vendor}.parquet"
    )
    
    # Try to load from cache first
    if os.path.exists(cache_file):
        print(f"Loading OHLCV Matrix from local Parquet Cache for [{target_ts.date()}]...")
        master_df = pd.read_parquet(cache_file)
        ohlcv_dict = {ticker: group.drop(columns=['Ticker']).reset_index(drop=True) 
                     for ticker, group in master_df.groupby('Ticker')}
        
        # Check if we have all requested tickers
        missing_tickers = [t for t in tickers if t not in ohlcv_dict]
        if not missing_tickers:
            print(f"   [Cache Hit] All {len(tickers)} tickers loaded from cache")
            return ohlcv_dict
        else:
            print(f"   [Partial Cache] {len(tickers) - len(missing_tickers)}/{len(tickers)} from cache, fetching {len(missing_tickers)} missing...")
            tickers = missing_tickers  # Only fetch missing
    else:
        ohlcv_dict = {}
    
    # Calculate required date range
    if incremental and ohlcv_dict:
        # Find the earliest date in existing data to determine what we need
        existing_dates = [df['timestamps'].max() for df in ohlcv_dict.values() if 'timestamps' in df.columns and len(df) > 0]
        if existing_dates:
            last_cached_date = min(existing_dates)  # Conservative: use earliest max date
            start_ts = last_cached_date - pd.Timedelta(days=5)  # Small overlap for safety
            print(f"   [Incremental] Fetching from {start_ts.date()} to {target_ts.date()}...")
        else:
            start_ts = target_ts - pd.Timedelta(days=lookback_days + 150)
    else:
        start_ts = target_ts - pd.Timedelta(days=lookback_days + 150)
        print(f"API Downloading chronologically safe OHLCV ending [{target_ts.date()}] via {get_active_vendor()}...")

    provider = get_data_provider()
    fetched = provider.fetch_ohlcv(tickers, start_ts, target_ts)

    new_frames = []

    for ticker in tickers:
        if ticker not in fetched or fetched[ticker].empty:
            continue

        reset_df = fetched[ticker].copy()
        
        # Merge with existing data if incremental
        if incremental and ticker in ohlcv_dict:
            existing_df = ohlcv_dict[ticker]
            combined_df = pd.concat([existing_df, reset_df], ignore_index=True)
            combined_df = combined_df.drop_duplicates(subset=['timestamps'], keep='last')
            combined_df = combined_df.sort_values('timestamps').reset_index(drop=True)
            ohlcv_dict[ticker] = combined_df
            print(f"   [Merged] {ticker}: {len(existing_df)} + {len(reset_df)} = {len(combined_df)} rows")
        else:
            ohlcv_dict[ticker] = reset_df
        
        # Prepare for cache
        cache_df = ohlcv_dict[ticker].copy()
        cache_df['Ticker'] = ticker
        new_frames.append(cache_df)
        
    # Update cache with merged data
    if new_frames:
        if os.path.exists(cache_file) and incremental:
            # Load existing and merge
            existing_master = pd.read_parquet(cache_file)
            new_master = pd.concat(new_frames)
            combined_master = pd.concat([existing_master, new_master])
            combined_master = combined_master.drop_duplicates(subset=['Ticker', 'timestamps'], keep='last')
            combined_master.to_parquet(cache_file)
        else:
            pd.concat(new_frames).to_parquet(cache_file)
        print(f"   [Cache Updated] Saved {len(ohlcv_dict)} tickers to {cache_file}")
        
    return ohlcv_dict
