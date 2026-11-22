#!/usr/bin/env python3
"""
Build / resume the signal panel under state/signals/panel/{signal}/{date}.parquet

Signals: kronos, finbert (live append), macro
Idempotent: skips dates that already exist.
"""

from __future__ import annotations

import argparse
import hashlib
import os
import subprocess
import sys
from datetime import datetime
from pathlib import Path
from typing import List, Optional

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from config.paths import SIGNALS_PANEL_DIR, ensure_state_dirs
from kronos_logging import get_logger

logger = get_logger("build_signal_panel")


def _git_sha() -> str:
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "--short", "HEAD"], cwd=ROOT, text=True
        ).strip()
    except Exception:
        return "unknown"


def _monthly_dates(start: str, end: str) -> List[str]:
    cur = pd.Timestamp(start).replace(day=1)
    stop = pd.Timestamp(end)
    dates = []
    while cur <= stop:
        dates.append(cur.strftime("%Y-%m-%d"))
        cur = cur + pd.offsets.MonthBegin(1)
    return dates


def _weekly_dates(start: str, end: str) -> List[str]:
    cur = pd.Timestamp(start)
    # Align to Monday
    cur = cur - pd.offsets.Day(cur.weekday())
    stop = pd.Timestamp(end)
    dates = []
    while cur <= stop:
        dates.append(cur.strftime("%Y-%m-%d"))
        cur = cur + pd.offsets.Week(1)
    return dates


def panel_path(signal: str, date: str) -> Path:
    p = SIGNALS_PANEL_DIR / signal / f"{date}.parquet"
    p.parent.mkdir(parents=True, exist_ok=True)
    return p


def build_kronos_day(
    as_of_date: str,
    universe_limit: Optional[int],
    model_size: str,
) -> Optional[pd.DataFrame]:
    from data.ingestion import get_universe, get_historical_ohlcv
    from strategy.kronos_alpha import get_kronos_generator
    from config.loader import load_strategy_config

    cfg = load_strategy_config()
    lookback = int(cfg.get("lookback_days", 400))

    try:
        universe = get_universe(as_of_date=as_of_date)
    except ValueError:
        logger.warning("No PIT universe for %s — skip", as_of_date)
        return None

    # Full PIT membership. No fundamentals screen: yfinance fundamentals are
    # today's values, so screening historical dates on them is look-ahead.
    tickers = sorted({t.replace(".", "-") for t in universe["Ticker"]})
    if universe_limit and universe_limit < len(tickers):
        # Seeded random sample, not the first N (snapshots are alphabetical, so
        # head(N) would be all A-names).
        seed = int(hashlib.sha256(as_of_date.encode()).hexdigest()[:8], 16)
        tickers = sorted(
            pd.Series(tickers).sample(n=universe_limit, random_state=seed % (2**32)).tolist()
        )

    ohlcv = get_historical_ohlcv(tickers, as_of_date=as_of_date, lookback_days=lookback)
    # PIT cut
    as_of_ts = pd.Timestamp(as_of_date)
    ohlcv = {
        t: df[df["timestamps"] <= as_of_ts].reset_index(drop=True)
        for t, df in ohlcv.items()
        if "timestamps" in df.columns and len(df[df["timestamps"] <= as_of_ts]) >= 50
    }
    if not ohlcv:
        return None

    gen = get_kronos_generator(model_size=model_size)
    signals = gen.generate_signals(ohlcv, lookback=lookback, as_of_date=as_of_date)
    if signals.empty:
        return None

    out = signals.reset_index()
    out["as_of_date"] = as_of_date
    out["horizon"] = cfg.get("signal_horizon_days", 5)
    out["model_id"] = f"Kronos-{model_size}"
    out["sample_count"] = cfg.get("sample_count", 10)
    out["git_sha"] = _git_sha()
    try:
        from data.vendors.registry import get_active_vendor
        out["vendor"] = get_active_vendor()
    except Exception:
        out["vendor"] = "yfinance"
    return out


def build_macro_day(as_of_date: str) -> pd.DataFrame:
    from signals.macro_regime import MacroRegimeDetector
    from risk.macro_overlay import MacroRiskOverlay

    det = MacroRegimeDetector()
    state = det.get_current_regime(as_of_date=as_of_date)
    indicators = det.fetch_macro_data(as_of_date=pd.Timestamp(as_of_date).to_pydatetime())
    overlay = MacroRiskOverlay()
    targets = overlay.targets_from_regime(
        state.primary_regime.value,
        state.confidence,
        state.secondary_regime.value if state.secondary_regime else None,
    )
    row = {
        "as_of_date": as_of_date,
        "primary_regime": state.primary_regime.value,
        "secondary_regime": state.secondary_regime.value if state.secondary_regime else None,
        "confidence": state.confidence,
        "gross_target": targets.gross_target,
        "beta_target": targets.beta_target,
        **{f"ind_{k}": v for k, v in indicators.items()},
        "git_sha": _git_sha(),
    }
    return pd.DataFrame([row])


def build_finbert_day(as_of_date: str, tickers: List[str]) -> pd.DataFrame:
    from signals.finbert_sentiment import NewsSentimentFetcher
    fetcher = NewsSentimentFetcher()
    df = fetcher.get_universe_sentiment(tickers, lookback_days=7, as_of_date=as_of_date)
    if df.empty:
        return df
    out = df.reset_index()
    out["as_of_date"] = as_of_date
    out["git_sha"] = _git_sha()
    return out


def main():
    parser = argparse.ArgumentParser(description="Build Kronos signal panel")
    parser.add_argument("--start", required=True)
    parser.add_argument("--end", default=None)
    parser.add_argument("--freq", choices=["monthly", "weekly"], default="monthly")
    parser.add_argument("--signals", default="kronos,macro", help="Comma list: kronos,macro,finbert")
    parser.add_argument("--universe", type=int, default=None,
                        help="Random sample size per date (default: full PIT universe)")
    parser.add_argument("--model-size", default=None)
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()

    ensure_state_dirs()
    end = args.end or datetime.now().strftime("%Y-%m-%d")
    dates = _weekly_dates(args.start, end) if args.freq == "weekly" else _monthly_dates(args.start, end)
    signals = [s.strip() for s in args.signals.split(",") if s.strip()]
    model_size = args.model_size or os.getenv("MODEL_SIZE", "small")

    logger.info("Building panel %s → %s (%d dates) signals=%s", args.start, end, len(dates), signals)

    for d in dates:
        if "kronos" in signals:
            path = panel_path("kronos", d)
            if path.exists() and not args.force:
                logger.info("Skip kronos %s (exists)", d)
            else:
                try:
                    df = build_kronos_day(d, args.universe, model_size)
                    if df is not None and not df.empty:
                        df.to_parquet(path, index=False)
                        logger.info("Wrote %s (%d rows)", path, len(df))
                except Exception as exc:
                    logger.error("Kronos %s failed: %s", d, exc)

        if "macro" in signals:
            path = panel_path("macro", d)
            if path.exists() and not args.force:
                logger.info("Skip macro %s", d)
            else:
                try:
                    df = build_macro_day(d)
                    df.to_parquet(path, index=False)
                    logger.info("Wrote %s", path)
                except Exception as exc:
                    logger.error("Macro %s failed: %s", d, exc)

        if "finbert" in signals:
            path = panel_path("finbert", d)
            if path.exists() and not args.force:
                logger.info("Skip finbert %s", d)
            else:
                # Use kronos panel tickers if available
                kpath = panel_path("kronos", d)
                tickers = []
                if kpath.exists():
                    kdf = pd.read_parquet(kpath)
                    col = "Ticker" if "Ticker" in kdf.columns else kdf.columns[0]
                    tickers = kdf[col].tolist()[:40]
                if not tickers:
                    logger.warning("No tickers for finbert %s", d)
                    continue
                try:
                    df = build_finbert_day(d, tickers)
                    if not df.empty:
                        df.to_parquet(path, index=False)
                        logger.info("Wrote %s (%d rows)", path, len(df))
                except Exception as exc:
                    logger.error("FinBERT %s failed: %s", d, exc)

    logger.info("Done.")


if __name__ == "__main__":
    main()
