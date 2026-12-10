"""Shared Kronos trading pipeline — used by main.py and production runner."""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from typing import Dict, List, Optional

import pandas as pd

from data.ingestion import get_fundamentals, get_historical_ohlcv, get_universe
from kronos_logging import get_logger

logger = get_logger("pipeline")

try:
    from research.ic_tracker import (
        load_ic_history_for_ensemble,
        record_predictions,
        set_ic_context,
        settle_predictions,
    )
    IC_TRACKER_AVAILABLE = True
except ImportError:
    IC_TRACKER_AVAILABLE = False

from portfolio.optimizer import construct_portfolio
from portfolio.constraints import PortfolioConstraints
from strategy.fundamental import get_safe_universe
from strategy.kronos_alpha import get_kronos_generator

try:
    from signals.ensemble import AdaptiveEnsemble
    from signals.finbert_sentiment import NewsSentimentFetcher
    from signals.macro_regime import MacroRegimeDetector
    from risk.regime_detector import UnifiedRegimeDetector
    from risk.macro_overlay import MacroRiskOverlay

    ENSEMBLE_AVAILABLE = True
except ImportError:
    ENSEMBLE_AVAILABLE = False


BLEND_MIN_OHLCV_COVERAGE = 0.90


@dataclass
class PipelineResult:
    portfolio: pd.DataFrame
    signals: pd.DataFrame
    kronos_signals: pd.DataFrame
    fundamentals_df: pd.DataFrame
    ohlcv_dict: Dict[str, pd.DataFrame]
    safe_tickers: List[str]
    should_halt: bool = False
    halt_reason: str = ""
    risk_adjustments: Dict = field(default_factory=dict)
    macro_regime: Optional[str] = None
    ensemble_weights: Optional[Dict[str, float]] = None
    run_id: Optional[str] = None
    gross_target: float = 1.0
    beta_target: float = 1.0
    train_cutoff_label: Optional[str] = None


def _fresh_share(ohlcv_dict: Dict[str, pd.DataFrame], now=None) -> tuple[float, pd.Timestamp]:
    """Share of tickers whose last bar is on or after the previous NYSE session."""
    import pandas_market_calendars as mcal
    today = pd.Timestamp(now or pd.Timestamp.now(tz="America/New_York")).tz_localize(None).normalize()
    sessions = mcal.get_calendar("NYSE").valid_days(today - pd.Timedelta(days=10), today - pd.Timedelta(days=1))
    expected = pd.Timestamp(sessions[-1]).tz_localize(None).normalize()
    fresh = 0
    for df in ohlcv_dict.values():
        if df is None or not len(df) or "timestamps" not in df.columns:
            continue
        last = pd.Timestamp(df["timestamps"].max())
        if last.tzinfo is not None:
            last = last.tz_localize(None)
        fresh += last.normalize() >= expected
    return fresh / max(len(ohlcv_dict), 1), expected


def _ohlcv_to_returns(
    ohlcv_dict: Dict[str, pd.DataFrame],
    as_of_date: Optional[str] = None,
) -> pd.DataFrame:
    series = {}
    cutoff = pd.Timestamp(as_of_date) if as_of_date else None
    for ticker, df in ohlcv_dict.items():
        if "timestamps" not in df.columns or "close" not in df.columns:
            continue
        hist = df.sort_values("timestamps")
        if cutoff is not None:
            hist = hist[hist["timestamps"] <= cutoff]
        if len(hist) < 22:
            continue
        close = hist.set_index("timestamps")["close"]
        series[ticker] = close.pct_change().dropna()
    if not series:
        return pd.DataFrame()
    return pd.DataFrame(series).ffill().dropna()


def _load_cfg():
    try:
        from config.loader import load_strategy_config
        return load_strategy_config()
    except Exception:
        return {}


def _fundamentals_filter_enabled(as_of_date: Optional[str]) -> bool:
    """Only apply PE/Debt filter when PIT fundamentals vendor is active or live."""
    try:
        from data.vendors.registry import get_active_vendor
        vendor = get_active_vendor()
        if "sharadar" in vendor.lower():
            return True
    except Exception:
        pass
    # Live (no as_of) can use yfinance trailing fundamentals
    return as_of_date is None


def run_pipeline(
    *,
    as_of_date: Optional[str] = None,
    use_ensemble: bool = True,
    use_kelly: bool = True,
    universe_limit: Optional[int] = None,
    lookback_days: int = 400,
    model_size: Optional[str] = None,
    verbose: bool = True,
    ohlcv_override: Optional[Dict[str, pd.DataFrame]] = None,
    allow_universe_fallback: bool = False,
    prev_weights: Optional[Dict[str, float]] = None,
    long_only: bool = False,
    run_id: Optional[str] = None,
    track_steps: bool = True,
    defer_tracker_finish: bool = False,
    state_context: Optional[str] = None,
    skip_corporate_actions: bool = True,
) -> PipelineResult:
    """
    Run the full signal → portfolio pipeline.

    long_only: if True, force portfolio mode long_only (default from config is already long_only).
    state_context: IC store namespace (production | backtest/<id> | test).
    skip_corporate_actions: default True — yfinance auto_adjust already adjusts prices.
    """
    cfg = _load_cfg()
    model_size = model_size or cfg.get("model_size") or os.getenv("MODEL_SIZE", "small")
    signal_mode = os.getenv("SIGNAL_MODE", cfg.get("signal", {}).get("mode", "kronos")).lower()
    blend_mode = signal_mode == "kronos_momentum_blend"
    if blend_mode and use_ensemble:
        # The frozen blend was evaluated without FinBERT; keep the traded signal
        # identical to what was tested.
        logger.info("signal.mode=kronos_momentum_blend: FinBERT ensemble disabled")
        use_ensemble = False
    lookback_days = int(cfg.get("lookback_days", lookback_days))
    horizon_days = int(cfg.get("signal_horizon_days", 5))
    sample_count = None
    if blend_mode:
        from signals.blend import FROZEN_SPEC, frozen_overrides
        for key, (configured, frozen) in frozen_overrides(cfg, model_size).items():
            logger.warning(
                "Frozen blend spec: ignoring %s=%r, using %r (as evaluated)", key, configured, frozen
            )
        model_size = FROZEN_SPEC["model_size"]
        lookback_days = FROZEN_SPEC["lookback_days"]
        horizon_days = FROZEN_SPEC["horizon_days"]
        sample_count = FROZEN_SPEC["sample_count"]

    if state_context and IC_TRACKER_AVAILABLE:
        set_ic_context(state_context)
    elif IC_TRACKER_AVAILABLE and not state_context:
        set_ic_context("production" if as_of_date is None else f"backtest/{run_id or 'adhoc'}")

    train_cutoff = cfg.get("kronos_train_cutoff", "2024-06-01")
    train_cutoff_label = None
    if as_of_date and as_of_date < train_cutoff:
        train_cutoff_label = "in-sample for foundation model"

    tracker = None
    if track_steps:
        from dashboard.pipeline_tracker import get_tracker, start_pipeline_run
        from dashboard.state import build_run_id, create_run_manifest, save_run_manifest

        run_id = run_id or build_run_id()
        if get_tracker() is None:
            manifest = create_run_manifest(run_id=run_id, as_of_date=as_of_date)
            save_run_manifest(manifest)
            tracker = start_pipeline_run(run_id)
        else:
            tracker = get_tracker()
    else:
        run_id = run_id or None

    def _vendor_detail() -> str:
        try:
            from data.vendors.registry import get_active_vendor
            return get_active_vendor()
        except Exception:
            return "yfinance"

    if tracker:
        tracker.start_step("data_ingestion", _vendor_detail())

    if verbose:
        logger.info("=== Kronos Pipeline ===")

    try:
        universe = get_universe(as_of_date=as_of_date)
    except ValueError as exc:
        if allow_universe_fallback:
            logger.warning("PIT universe missing for %s; using current constituents.", as_of_date)
            universe = get_universe()
        else:
            raise exc
    if verbose:
        logger.info("1. Universe: %d tickers", len(universe))

    if blend_mode:
        # Evaluated on the full PIT universe with no fundamentals screen. Sectors
        # (for the optimizer's sector caps) come from the universe snapshot, so no
        # per-ticker fundamentals calls are needed.
        fundamentals_df = (
            universe.set_index("Ticker")[["Sector"]]
            if "Sector" in universe.columns
            else pd.DataFrame(index=universe["Ticker"])
        )
        safe_tickers = universe["Ticker"].tolist()
    else:
        fundamentals_df = get_fundamentals(universe, as_of_date=as_of_date)
        if _fundamentals_filter_enabled(as_of_date):
            safe_tickers = get_safe_universe(fundamentals_df, drop_bottom_pct=0.25)
        else:
            safe_tickers = (
                fundamentals_df.index.tolist()
                if not fundamentals_df.empty
                else universe["Ticker"].tolist()
            )
            if verbose:
                logger.info("2. Fundamentals filter skipped (no PIT vendor) — %d tickers", len(safe_tickers))

    if universe_limit:
        safe_tickers = safe_tickers[:universe_limit]
    if verbose and _fundamentals_filter_enabled(as_of_date) and not blend_mode:
        logger.info("2. Safe universe: %d tickers", len(safe_tickers))

    if ohlcv_override is not None:
        available = set(ohlcv_override.keys())
        safe_tickers = [t for t in safe_tickers if t in available]
        if not safe_tickers:
            safe_tickers = sorted(available)[:universe_limit] if universe_limit else sorted(available)
            logger.warning("Fundamental filter had no OHLCV overlap; using %d injected tickers.", len(safe_tickers))
        ohlcv_dict = {t: ohlcv_override[t] for t in safe_tickers}
        if verbose:
            logger.info("3. OHLCV (injected): %d tickers", len(ohlcv_dict))
    else:
        ohlcv_dict = get_historical_ohlcv(
            safe_tickers, as_of_date=as_of_date, lookback_days=lookback_days
        )
        if verbose:
            logger.info("3. OHLCV loaded: %d tickers", len(ohlcv_dict))
    if not ohlcv_dict:
        raise RuntimeError("No OHLCV data fetched — cannot run pipeline")
    if blend_mode and ohlcv_override is None:
        coverage = len(ohlcv_dict) / max(len(safe_tickers), 1)
        if coverage < BLEND_MIN_OHLCV_COVERAGE:
            # A failing vendor must not silently shrink the traded universe.
            raise RuntimeError(
                f"OHLCV coverage {coverage:.0%} ({len(ohlcv_dict)}/{len(safe_tickers)}) "
                f"< {BLEND_MIN_OHLCV_COVERAGE:.0%}; check DATA_VENDOR and API keys"
            )
        if as_of_date is None:
            # A vendor outage leaves the rolling cache days old: Kronos would forecast
            # from stale bars and the IC tracker would file them under today's date.
            fresh, expected = _fresh_share(ohlcv_dict)
            if fresh < BLEND_MIN_OHLCV_COVERAGE:
                raise RuntimeError(
                    f"OHLCV freshness {fresh:.0%} of tickers have a bar on or after "
                    f"{expected.date()} (< {BLEND_MIN_OHLCV_COVERAGE:.0%}); data vendor outage?"
                )

    if tracker:
        tracker.complete_step("data_ingestion", f"{len(ohlcv_dict)} tickers · {_vendor_detail()}")
        tracker.start_step("signal_generation", f"Kronos-{model_size}")

    # Corporate actions: skip by default (auto_adjust=True). Enable for unadjusted vendors.
    if not skip_corporate_actions:
        try:
            from data.corporate_actions import adjust_universe_prices
            from datetime import datetime, timedelta
            target_ts = pd.Timestamp(as_of_date).to_pydatetime() if as_of_date else datetime.now()
            start_ts = target_ts - timedelta(days=lookback_days)
            ohlcv_dict = adjust_universe_prices(ohlcv_dict, start_ts, target_ts)
        except Exception as e:
            logger.warning("Corporate actions failed: %s", e)

    if IC_TRACKER_AVAILABLE:
        try:
            settle_predictions(ohlcv_dict, reference_date=as_of_date)
        except Exception as exc:
            logger.warning("IC settlement skipped: %s", exc)

    generator = get_kronos_generator(model_size=model_size, max_context=512)
    if blend_mode:
        generator.temperature = FROZEN_SPEC["temperature"]
        generator.top_p = FROZEN_SPEC["top_p"]
    kronos_signals = generator.generate_signals(
        ohlcv_dict,
        lookback=lookback_days,
        as_of_date=as_of_date,
        pred_len=horizon_days if blend_mode else None,
        sample_count=sample_count,
    )
    if kronos_signals.empty:
        raise RuntimeError("Kronos produced no signals")
    if verbose:
        logger.info("4. Kronos signals: %d tickers", len(kronos_signals))

    final_signals = kronos_signals.copy()
    if "Predicted_Return" not in final_signals.columns and "Score" in final_signals.columns:
        final_signals["Predicted_Return"] = final_signals["Score"] * 0.01
    macro_regime = None
    ensemble_weights: Optional[Dict[str, float]] = None
    gross_target = 1.0
    beta_target = float(cfg.get("portfolio", {}).get("beta_target", 1.0))
    sentiment_df = None

    if use_ensemble and ENSEMBLE_AVAILABLE:
        if verbose:
            logger.info("5. Ensemble (Kronos + FinBERT filter/alpha; macro overlay)...")
        sentiment_fetcher = NewsSentimentFetcher()
        # Budget-aware: score top names by Kronos only
        top_for_news = kronos_signals.sort_values("Predicted_Return", ascending=False).head(40).index.tolist()
        sentiment_df = sentiment_fetcher.get_universe_sentiment(
            top_for_news, lookback_days=7, as_of_date=as_of_date
        )
        macro_detector = MacroRegimeDetector()
        regime_state = macro_detector.get_current_regime(as_of_date=as_of_date)
        macro_regime = regime_state.primary_regime.value
        if verbose:
            logger.info("   Macro regime: %s", macro_regime)

        overlay = MacroRiskOverlay()
        targets = overlay.targets_from_regime(
            macro_regime,
            regime_state.confidence,
            regime_state.secondary_regime.value if regime_state.secondary_regime else None,
        )
        gross_target = targets.gross_target
        beta_target = targets.beta_target

        ensemble = AdaptiveEnsemble.from_config() if hasattr(AdaptiveEnsemble, "from_config") else AdaptiveEnsemble()
        if IC_TRACKER_AVAILABLE:
            ensemble.adapt_weights(load_ic_history_for_ensemble(as_of_date=as_of_date))
        else:
            ensemble.adapt_weights()
        ensemble_weights = {k: float(v) for k, v in ensemble.current_weights.items()}
        if verbose:
            logger.info("   Ensemble weights: %s", ensemble_weights)

        ensemble_df = ensemble.combine_signals(kronos_signals, sentiment_df)
        final_signals = ensemble_df.copy()
        if "Predicted_Return" not in final_signals.columns:
            final_signals["Predicted_Return"] = final_signals.get(
                "Raw_Predicted_Return", final_signals.get("Score", 0)
            )
        try:
            from dashboard.state import save_latest_news
            save_latest_news(sentiment_fetcher.dashboard_articles(max_articles=30))
        except Exception as exc:
            logger.debug("News dashboard cache skipped: %s", exc)
    else:
        # Macro overlay applies whether or not the run is verbose.
        if verbose:
            logger.info("5. Skipping ensemble (Kronos-only)")
        ensemble_weights = {"kronos": 1.0, "sentiment": 0.0}
        if ENSEMBLE_AVAILABLE:
            overlay = MacroRiskOverlay()
            targets = overlay.get_targets(as_of_date=as_of_date)
            gross_target = targets.gross_target
            beta_target = targets.beta_target
            macro_regime = targets.primary_regime

    if blend_mode:
        from signals.blend import kronos_momentum_blend
        final_signals = kronos_momentum_blend(
            kronos_signals,
            ohlcv_dict,
            as_of_date=as_of_date,
            horizon_days=horizon_days,
        )
        if final_signals.empty:
            raise RuntimeError("Kronos+momentum blend produced no signals")
        ensemble_weights = {
            "kronos": FROZEN_SPEC["kronos_weight"],
            "momentum_12_1": FROZEN_SPEC["momentum_weight"],
        }
        if verbose:
            logger.info("5b. Kronos+momentum blend: %d tickers", len(final_signals))

    if tracker:
        detail = "Kronos+momentum blend" if blend_mode else "Kronos α"
        if use_ensemble and ENSEMBLE_AVAILABLE:
            detail += " + FinBERT + macro overlay"
        tracker.complete_step("signal_generation", detail)
        tracker.start_step("portfolio_optim", "CVXPY")

    should_halt = False
    halt_reason = ""
    risk_adjustments: Dict = {}
    exposure_multiplier = 1.0

    if ENSEMBLE_AVAILABLE:
        try:
            regime_detector = UnifiedRegimeDetector()
            as_of_dt = pd.Timestamp(as_of_date).to_pydatetime() if as_of_date else None
            returns_df = _ohlcv_to_returns(ohlcv_dict, as_of_date=as_of_date)
            regime_metrics = regime_detector.analyze_current_regime(
                returns_df=returns_df if not returns_df.empty else None,
                as_of_date=as_of_dt,
            )
            risk_adjustments = regime_detector.get_risk_adjustment_factors(regime_metrics)
            exposure_multiplier = float(risk_adjustments.get("exposure_multiplier", 1.0))
            should_halt, halt_reason = regime_detector.should_halt_trading(regime_metrics)
            if verbose:
                logger.info("6. Risk regime: exposure=%.2f", exposure_multiplier)
            if should_halt:
                logger.warning("Trading halt: %s", halt_reason)
        except Exception as exc:
            logger.warning("Risk assessment unavailable: %s", exc)

    port_mode = "long_only"
    if long_only:
        port_mode = "long_only"
    else:
        port_mode = cfg.get("portfolio", {}).get("mode", "long_only")

    if blend_mode:
        # Frozen blend: the tested equal-weight book, fully invested (stage 12). The macro
        # overlay's gross target and the regime exposure multiplier are reported, not applied;
        # regime halts, the drawdown ladder and the turnover limiter still apply at execution.
        from signals.blend import frozen_book
        portfolio = frozen_book(final_signals, fundamentals_df)
        applied_gross = float(portfolio["Weight"].sum())
        if verbose:
            logger.info("7. Frozen book: %d names equal weight, gross %.2f", len(portfolio), applied_gross)
    else:
        cons = PortfolioConstraints.from_config({"mode": port_mode, "gross_target": gross_target})
        if verbose:
            logger.info("7. Portfolio optimization (mode=%s, kelly_cap=%.2f)...", port_mode, cons.kelly_fraction_cap)
        portfolio = construct_portfolio(
            signals_df=final_signals,
            fundamentals_df=fundamentals_df,
            ohlcv_dict=ohlcv_dict,
            prev_weights=prev_weights,
            constraints=cons,
            exposure_multiplier=exposure_multiplier,
            gross_target=gross_target,
            beta_target=beta_target,
            use_kelly_criterion=use_kelly,
            kelly_fraction=cons.kelly_fraction_cap,
        )
        applied_gross = gross_target * exposure_multiplier
    if portfolio.empty:
        raise RuntimeError("Portfolio optimization returned empty result")

    if tracker:
        tracker.complete_step("portfolio_optim", f"{len(portfolio)} positions")

    result = PipelineResult(
        portfolio=portfolio,
        signals=final_signals,
        kronos_signals=kronos_signals,
        fundamentals_df=fundamentals_df,
        ohlcv_dict=ohlcv_dict,
        safe_tickers=safe_tickers,
        should_halt=should_halt,
        halt_reason=halt_reason,
        risk_adjustments=risk_adjustments,
        macro_regime=macro_regime,
        ensemble_weights=ensemble_weights,
        run_id=run_id,
        gross_target=applied_gross,
        beta_target=beta_target,
        train_cutoff_label=train_cutoff_label,
    )

    if IC_TRACKER_AVAILABLE:
        try:
            record_predictions(
                kronos_signals,
                final_signals if (use_ensemble or blend_mode) else None,
                sentiment_signals=sentiment_df,
                as_of_date=as_of_date,
            )
        except Exception as exc:
            logger.warning("IC recording skipped: %s", exc)

    if track_steps and not defer_tracker_finish:
        from dashboard.pipeline_tracker import end_pipeline_run
        end_pipeline_run(success=True)

    return result


def portfolio_to_weights(portfolio: pd.DataFrame) -> Dict[str, float]:
    if portfolio.empty:
        return {}
    return portfolio["Weight"].to_dict()


def apply_long_only_portfolio(portfolio: pd.DataFrame) -> pd.DataFrame:
    """
    Deprecated renormalization hack — kept for tests/compat.
    Prefer PortfolioConstraints(mode='long_only') in construct_portfolio.
    """
    if portfolio.empty or "Weight" not in portfolio.columns:
        return portfolio
    out = portfolio[portfolio["Weight"] > 0.001].copy()
    if out.empty:
        return out
    gross = out["Weight"].sum()
    if gross > 0:
        out["Weight"] = out["Weight"] / gross
    if "Position" in out.columns:
        out["Position"] = "LONG"
    return out
