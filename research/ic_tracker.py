"""
IC Tracker — Information Coefficient persistence and settlement.

Stores are namespaced by run context under state/ic/{context}/ so production,
backtest, and tests never share predictions or IC history.

Settlement uses the evaluation anchor date (not wall-clock now) and only rows
with settled_date <= as_of_date are returned for ensemble weighting.
"""

from __future__ import annotations

import os
from datetime import timedelta
from pathlib import Path
from typing import Dict, Optional

import numpy as np
import pandas as pd

from config.paths import ensure_state_dirs, ic_context_dir
from kronos_logging import get_logger

logger = get_logger("ic_tracker")

# Default settlement lag ≈ signal horizon in calendar days (~5 trading days)
DEFAULT_SETTLEMENT_LAG_DAYS = 7

_ACTIVE_CONTEXT: str = os.getenv("KRONOS_IC_CONTEXT", "production")


def set_ic_context(context: str) -> None:
    """Set the active IC store namespace for subsequent calls."""
    global _ACTIVE_CONTEXT
    _ACTIVE_CONTEXT = context
    ensure_state_dirs()
    ic_context_dir(context)
    logger.debug("IC context set to %s", context)


def get_ic_context() -> str:
    return _ACTIVE_CONTEXT


def _paths(context: Optional[str] = None) -> tuple[Path, Path]:
    ctx = context or _ACTIVE_CONTEXT
    base = ic_context_dir(ctx)
    return base / "pending_predictions.parquet", base / "ic_history.parquet"


def _settlement_lag_days() -> int:
    try:
        from config.loader import load_strategy_config
        horizon = int(load_strategy_config().get("signal_horizon_days", 5))
        # Approximate calendar days for N business days
        return max(horizon + 2, DEFAULT_SETTLEMENT_LAG_DAYS)
    except Exception:
        return DEFAULT_SETTLEMENT_LAG_DAYS


def _horizon_bday() -> int:
    try:
        from config.loader import load_strategy_config
        return int(load_strategy_config().get("signal_horizon_days", 5))
    except Exception:
        return 5


# ---------------------------------------------------------------------------
# Recording
# ---------------------------------------------------------------------------

def record_predictions(
    kronos_signals: pd.DataFrame,
    ensemble_signals: Optional[pd.DataFrame] = None,
    sentiment_signals: Optional[pd.DataFrame] = None,
    as_of_date: Optional[str] = None,
    context: Optional[str] = None,
) -> None:
    """
    Persist predicted returns after a pipeline run so they can be settled later.

    Tracks kronos, ensemble, and optional sentiment predictions separately.
    """
    date_str = as_of_date or pd.Timestamp.now().strftime("%Y-%m-%d")
    pending_path, _ = _paths(context)

    rows = []
    for ticker in kronos_signals.index:
        row = {
            "as_of_date": date_str,
            "ticker": ticker,
            "kronos_pred": float(kronos_signals.loc[ticker, "Predicted_Return"]),
            "ensemble_pred": None,
            "sentiment_pred": None,
            "settled": False,
            "realized_horizon": None,
            "ic_kronos": None,
            "ic_ensemble": None,
            "ic_sentiment": None,
            "settled_date": None,
        }
        if ensemble_signals is not None and ticker in ensemble_signals.index:
            col = (
                "Predicted_Return"
                if "Predicted_Return" in ensemble_signals.columns
                else "Raw_Predicted_Return"
            )
            if col in ensemble_signals.columns:
                row["ensemble_pred"] = float(ensemble_signals.loc[ticker, col])
        if sentiment_signals is not None and ticker in sentiment_signals.index:
            scol = (
                "Sentiment_Score"
                if "Sentiment_Score" in sentiment_signals.columns
                else "Predicted_Return"
            )
            if scol in sentiment_signals.columns:
                val = sentiment_signals.loc[ticker, scol]
                if pd.notna(val):
                    row["sentiment_pred"] = float(val)
        rows.append(row)

    new_df = pd.DataFrame(rows)

    if pending_path.exists():
        existing = pd.read_parquet(pending_path)
        existing = existing[existing["as_of_date"] != date_str]
        combined = pd.concat([existing, new_df], ignore_index=True)
    else:
        combined = new_df

    pending_path.parent.mkdir(parents=True, exist_ok=True)
    combined.to_parquet(pending_path)
    logger.info("Recorded %d predictions for %s (context=%s)", len(rows), date_str, context or _ACTIVE_CONTEXT)


# ---------------------------------------------------------------------------
# Settlement
# ---------------------------------------------------------------------------

def settle_predictions(
    ohlcv_dict: Dict[str, pd.DataFrame],
    reference_date: Optional[str] = None,
    context: Optional[str] = None,
) -> None:
    """
    Settle pending predictions whose as_of_date is ≥ settlement lag before anchor.

    Uses reference_date (backtest as_of) as settlement stamp — never wall-clock now —
    so walk-forward never sees future IC.
    """
    pending_path, ic_path = _paths(context)
    if not pending_path.exists():
        return

    pending = pd.read_parquet(pending_path)
    anchor = pd.Timestamp(reference_date) if reference_date else pd.Timestamp.now().normalize()
    lag = _settlement_lag_days()
    horizon = _horizon_bday()
    cutoff = (anchor - timedelta(days=lag)).strftime("%Y-%m-%d")
    to_settle = pending[(pending["as_of_date"] <= cutoff) & (~pending["settled"])]

    if to_settle.empty:
        logger.debug("No predictions ready to settle (cutoff=%s)", cutoff)
        return

    ic_rows = []
    settle_stamp = anchor.strftime("%Y-%m-%d")

    for date_str, group in to_settle.groupby("as_of_date"):
        realized: Dict[str, float] = {}

        for ticker in group["ticker"]:
            if ticker not in ohlcv_dict:
                continue
            df = ohlcv_dict[ticker]
            if "timestamps" not in df.columns or "close" not in df.columns:
                continue
            df = df.sort_values("timestamps").reset_index(drop=True)

            try:
                as_of_ts = pd.Timestamp(date_str)
                target_ts = as_of_ts + pd.offsets.BDay(horizon)

                start_mask = df["timestamps"] >= as_of_ts
                end_mask = df["timestamps"] >= target_ts

                if start_mask.any() and end_mask.any():
                    idx_start = df[start_mask].index[0]
                    idx_end = df[end_mask].index[0]
                    price_start = df.loc[idx_start, "close"]
                    price_end = df.loc[idx_end, "close"]
                    if price_start > 0:
                        realized[ticker] = (price_end - price_start) / price_start
            except (IndexError, KeyError):
                continue

        if len(realized) < 10:
            logger.info("%s: only %d realized returns — skipping settlement", date_str, len(realized))
            continue

        realized_s = pd.Series(realized)
        kronos_s = group.set_index("ticker")["kronos_pred"].reindex(realized_s.index).dropna()
        aligned_r = realized_s.reindex(kronos_s.index).dropna()
        kronos_s = kronos_s.reindex(aligned_r.index)
        ic_kronos = _rank_ic(kronos_s, aligned_r)

        ic_ensemble = None
        if "ensemble_pred" in group.columns:
            ens_s = group.set_index("ticker")["ensemble_pred"].dropna().reindex(realized_s.index).dropna()
            if len(ens_s) >= 10:
                r_ens = realized_s.reindex(ens_s.index).dropna()
                ens_s = ens_s.reindex(r_ens.index)
                ic_ensemble = _rank_ic(ens_s, r_ens)

        ic_sentiment = None
        if "sentiment_pred" in group.columns:
            sent_s = group.set_index("ticker")["sentiment_pred"].dropna().reindex(realized_s.index).dropna()
            if len(sent_s) >= 10:
                r_sent = realized_s.reindex(sent_s.index).dropna()
                sent_s = sent_s.reindex(r_sent.index)
                ic_sentiment = _rank_ic(sent_s, r_sent)

        ic_rows.append(
            {
                "timestamp": date_str,
                "settled_date": settle_stamp,
                "n_tickers": len(realized),
                "kronos": ic_kronos,
                "ensemble": ic_ensemble,
                "sentiment": ic_sentiment,
                "macro": None,  # filled by macro timing IC separately
            }
        )

        mask = (pending["as_of_date"] == date_str) & (~pending["settled"])
        pending.loc[mask, "settled"] = True
        pending.loc[mask, "settled_date"] = settle_stamp
        pending.loc[mask, "ic_kronos"] = ic_kronos
        pending.loc[mask, "ic_ensemble"] = ic_ensemble
        pending.loc[mask, "ic_sentiment"] = ic_sentiment

        logger.info(
            "Settled %s: IC(Kronos)=%.4f%s%s",
            date_str,
            ic_kronos,
            f", IC(Ensemble)={ic_ensemble:.4f}" if ic_ensemble is not None else "",
            f", IC(Sentiment)={ic_sentiment:.4f}" if ic_sentiment is not None else "",
        )

    if ic_rows:
        new_ic_df = pd.DataFrame(ic_rows)
        if ic_path.exists():
            existing_ic = pd.read_parquet(ic_path)
            existing_ic = existing_ic[~existing_ic["timestamp"].isin(new_ic_df["timestamp"])]
            combined_ic = pd.concat([existing_ic, new_ic_df], ignore_index=True)
        else:
            combined_ic = new_ic_df

        ic_path.parent.mkdir(parents=True, exist_ok=True)
        combined_ic.to_parquet(ic_path)
        logger.info("Appended %d IC rows to %s", len(ic_rows), ic_path)

    pending.to_parquet(pending_path)


def record_macro_timing_ic(
    as_of_date: str,
    timing_ic: float,
    context: Optional[str] = None,
) -> None:
    """Append / update macro timing IC for a date (overlay exposure vs next SPY)."""
    _, ic_path = _paths(context)
    row = {
        "timestamp": as_of_date,
        "settled_date": as_of_date,
        "n_tickers": 1,
        "kronos": None,
        "ensemble": None,
        "sentiment": None,
        "macro": float(timing_ic),
    }
    new_df = pd.DataFrame([row])
    if ic_path.exists():
        existing = pd.read_parquet(ic_path)
        # Merge macro into existing row for same timestamp if present
        if "timestamp" in existing.columns and as_of_date in existing["timestamp"].values:
            mask = existing["timestamp"] == as_of_date
            existing.loc[mask, "macro"] = float(timing_ic)
            existing.loc[mask, "settled_date"] = as_of_date
            existing.to_parquet(ic_path)
            return
        combined = pd.concat([existing, new_df], ignore_index=True)
    else:
        combined = new_df
    ic_path.parent.mkdir(parents=True, exist_ok=True)
    combined.to_parquet(ic_path)


def _rank_ic(signals: pd.Series, returns: pd.Series) -> float:
    from scipy.stats import spearmanr
    if len(signals) < 5:
        return float("nan")
    corr, _ = spearmanr(signals.values, returns.values)
    return float(corr) if not np.isnan(corr) else 0.0


# ---------------------------------------------------------------------------
# Loaders
# ---------------------------------------------------------------------------

def load_ic_summary(
    context: Optional[str] = None,
    as_of_date: Optional[str] = None,
) -> Optional[pd.DataFrame]:
    """Return ic_history for context, optionally filtered settled_date <= as_of_date."""
    _, ic_path = _paths(context)
    if not ic_path.exists():
        return None
    df = pd.read_parquet(ic_path)
    if as_of_date and "settled_date" in df.columns:
        df = df[df["settled_date"] <= as_of_date]
    return df if not df.empty else None


def load_ic_history_for_ensemble(
    as_of_date: Optional[str] = None,
    context: Optional[str] = None,
) -> Dict[str, list]:
    """
    Load settled IC series for adaptive ensemble weighting.

    Only includes rows with settled_date <= as_of_date (no look-ahead).
    Per-model keys: kronos, sentiment, macro. No ensemble-as-sentiment proxy.
    """
    history: Dict[str, list] = {"kronos": [], "sentiment": [], "macro": []}
    df = load_ic_summary(context=context, as_of_date=as_of_date)
    if df is None or df.empty:
        return history

    if "kronos" in df.columns:
        history["kronos"] = [float(x) for x in df["kronos"].dropna().tolist()]
    if "sentiment" in df.columns:
        history["sentiment"] = [float(x) for x in df["sentiment"].dropna().tolist()]
    if "macro" in df.columns:
        history["macro"] = [float(x) for x in df["macro"].dropna().tolist()]
    return history
