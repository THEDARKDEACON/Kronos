"""
Kronos production runner — scheduled pipeline with optional broker execution.

Modes (KRONOS_MODE env):
  dry   — run pipeline, save state, no orders (default)
  paper — Alpaca paper account
  live  — Alpaca live account

Scheduling uses America/New_York (APScheduler) and skips non-trading days.
"""

from __future__ import annotations

import json
import logging
import os
import sys
import time
from datetime import datetime
from pathlib import Path

from dotenv import load_dotenv

load_dotenv()

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

try:
    from config.paths import CACHE_DIR as _CACHE, ensure_state_dirs, STATE_DIR
    ensure_state_dirs()
    CACHE_DIR = _CACHE
except Exception:
    STATE_DIR = ROOT / "state"
    CACHE_DIR = STATE_DIR / "cache"
    CACHE_DIR.mkdir(parents=True, exist_ok=True)

LOG_DIR = ROOT / "logs"
LOG_DIR.mkdir(parents=True, exist_ok=True)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
    handlers=[
        logging.FileHandler(LOG_DIR / "production.log"),
        logging.StreamHandler(),
    ],
)
logger = logging.getLogger("kronos.production")

from pipeline.core import portfolio_to_weights, run_pipeline
from execution.broker_connector import ExecutionEngine, create_broker
from dashboard.state import (
    append_audit,
    build_run_id,
    create_run_manifest,
    finalize_run_manifest,
    load_halt_state,
    save_ensemble_weights,
    save_run_manifest,
    save_snapshot,
)
from dashboard.pipeline_tracker import get_tracker
from research.ic_tracker import set_ic_context
from risk.pre_trade import (
    PreTradeLimits,
    check_pre_trade,
    drawdown_gross_multiplier,
    kill_switch_active,
    limit_turnover,
)

LATEST_POSITIONS = CACHE_DIR / "latest_positions.parquet"
STANDING_TARGET = CACHE_DIR / "standing_target.json"
# Drawdown-ladder peak. Its own file: equity_history.json belongs to the dashboard
# (Alpaca portfolio-history series) and the two formats used to overwrite each other.
DRAWDOWN_STATE = CACHE_DIR / "drawdown_peak.json"


def _broker_weights(broker) -> dict:
    """Current weights from the broker's actual positions."""
    account = broker.get_account_info()
    equity = float(account.get("equity", 0) or 0)
    if equity <= 0:
        return {}
    return {
        sym: (pos.quantity * pos.current_price) / equity
        for sym, pos in broker.get_positions().items()
        if pos.current_price
    }


def _load_prev_weights(mode: str = "dry") -> dict | None:
    """
    Previous weights for the optimizer's turnover penalty.

    paper/live: the broker's actual holdings, so a blocked or partial rebalance
    never leaves the optimizer anchored to a book it does not hold.
    dry: the last saved target (a simulated fill).
    """
    if mode in ("paper", "live"):
        try:
            broker = create_broker("alpaca", paper=(mode != "live"))
            if broker.connect():
                return _broker_weights(broker) or None
            logger.warning("Broker connect failed; falling back to saved positions")
        except Exception as exc:
            logger.warning("Could not read broker positions (%s); using saved positions", exc)
    if not LATEST_POSITIONS.exists():
        return None
    try:
        import pandas as pd
        df = pd.read_parquet(LATEST_POSITIONS)
        if df.empty or "Weight" not in df.columns:
            return None
        weights = df["Weight"].to_dict()
        return weights if weights else None
    except Exception as exc:
        logger.warning("Could not load prev_weights from cache: %s", exc)
        return None


def _env_bool(name: str, default: bool = False) -> bool:
    val = os.getenv(name)
    if val is None:
        return default
    return val.lower() in ("1", "true", "yes")


def _send_alert(message: str) -> None:
    webhook = os.getenv("SLACK_WEBHOOK_URL")
    if webhook:
        import requests
        try:
            requests.post(webhook, json={"text": f"Kronos Alert: {message}"}, timeout=10)
        except Exception as exc:
            logger.error("Failed to send Slack alert: %s", exc)
    logger.warning("ALERT: %s", message)


def _append_trades(execution_report) -> None:
    if not execution_report or not execution_report.get("fills"):
        return
    import pandas as pd
    fills_df = pd.DataFrame(execution_report["fills"])
    trades_path = CACHE_DIR / "trades.parquet"
    if trades_path.exists():
        existing = pd.read_parquet(trades_path)
        fills_df = pd.concat([existing, fills_df], ignore_index=True)
    fills_df.to_parquet(trades_path)


def _load_drawdown_state() -> dict:
    if not DRAWDOWN_STATE.exists():
        return {}
    try:
        return json.loads(DRAWDOWN_STATE.read_text())
    except Exception:
        return {}


def _load_equity_peak() -> tuple[float, float]:
    data = _load_drawdown_state()
    return float(data.get("current", 0) or 0), float(data.get("peak", 0) or 0)


def _save_equity(current: float, peak: float, **extra) -> None:
    DRAWDOWN_STATE.parent.mkdir(parents=True, exist_ok=True)
    DRAWDOWN_STATE.write_text(json.dumps({"current": current, "peak": peak, **extra,
                                          "ts": datetime.now().isoformat()}))


def _drawdown_basis() -> tuple[str, str]:
    try:
        from config.loader import load_strategy_config
        cfg = load_strategy_config()
        return str(cfg.get("drawdown_basis", "absolute")).lower(), str(cfg.get("drawdown_benchmark", "SPY"))
    except Exception:
        return "absolute", "SPY"


def _benchmark_price(symbol: str) -> float | None:
    """Latest benchmark price (intraday during the session); None if unavailable."""
    try:
        import yfinance as yf
        df = yf.download(symbol, period="5d", progress=False, auto_adjust=True)
        close = df["Close"]
        close = close.iloc[:, 0] if hasattr(close, "columns") else close
        price = float(close.dropna().iloc[-1])
        return price if price > 0 else None
    except Exception as exc:
        logger.warning("Benchmark %s price unavailable: %s", symbol, exc)
        return None


def _ladder_drawdown(equity: float) -> tuple[float, float, float, str]:
    """
    (value, peak, multiplier, basis) for the drawdown ladder; updates drawdown_peak.json.

    relative basis (stage-13 follow-up, 2026-12-11): value = equity / benchmark price, so
    the ladder reacts to the strategy losing against SPY, not to market-wide selloffs that
    a beta-1 long-only book shares (an absolute ladder sold the book at the April 2025
    bottom; research/rule_cost.py). Falls back to absolute if the benchmark is unavailable.
    """
    state = _load_drawdown_state()
    abs_peak = max(float(state.get("peak", 0) or 0), equity)
    basis, bench = _drawdown_basis()
    px = _benchmark_price(bench) if basis == "relative" else None
    if basis == "relative" and px:
        rel = equity / px
        rel_peak = max(float(state.get("rel_peak", 0) or 0), rel)
        mult, _ = drawdown_gross_multiplier(rel, rel_peak)
        _save_equity(equity, abs_peak, rel_current=rel, rel_peak=rel_peak, benchmark=bench,
                     benchmark_price=px, basis="relative")
        return rel, rel_peak, mult, "relative"
    if basis == "relative":
        _send_alert(f"Drawdown ladder: {bench} price unavailable; using the absolute ladder this run")
    mult, _ = drawdown_gross_multiplier(equity, abs_peak)
    extra = {k: state[k] for k in ("rel_current", "rel_peak", "benchmark") if k in state}
    _save_equity(equity, abs_peak, basis="absolute", **extra)
    return equity, abs_peak, mult, "absolute"


def _check_alpha_monitor() -> None:
    """Apply the pre-registered live-IC rules (config/go_live.yaml live_ic); alert on STOP."""
    try:
        import yaml
        from research.ic_tracker import load_ic_summary
        from research.live_ic import STOP, evaluate_live_ic

        gates = yaml.safe_load((ROOT / "config" / "go_live.yaml").read_text()) or {}
        result = evaluate_live_ic(load_ic_summary(context="production"), gates.get("live_ic", {}))
        mean = result["mean_ic"]
        logger.info(
            "Live IC (%s): status=%s weeks=%d mean=%s t=%s",
            result["column"], result["status"], result["n_weeks"],
            f"{mean:+.4f}" if mean is not None else "n/a",
            f"{result['t_stat']:.2f}" if result["t_stat"] is not None else "n/a",
        )
        if result["status"] == STOP:
            _send_alert(f"Live IC gate STOP: {'; '.join(result['reasons'])}")
            append_audit("live_ic_stop", result, actor="production")
    except Exception as exc:
        logger.warning("Live IC monitor skipped: %s", exc)


def _is_trading_day() -> bool:
    try:
        import pandas_market_calendars as mcal
        import pandas as pd
        nyse = mcal.get_calendar("NYSE")
        today = pd.Timestamp.now(tz="America/New_York").date()
        schedule = nyse.schedule(start_date=today, end_date=today)
        return not schedule.empty
    except Exception as exc:
        logger.warning("Calendar check failed (%s) — assuming trading day", exc)
        return True


def _is_rebalance_day(freq: str, today=None) -> bool:
    """
    True on the first NYSE trading day of the period (daily/weekly/monthly).

    Weekly and monthly schedules move forward past holidays and weekends instead
    of skipping the period (e.g. Memorial Day Monday -> Tuesday; Jan 1 -> Jan 2).
    """
    import pandas as pd
    import pandas_market_calendars as mcal

    today = pd.Timestamp(today or pd.Timestamp.now(tz="America/New_York").date())
    if freq == "monthly":
        start = today.replace(day=1)
    elif freq == "weekly":
        start = today - pd.Timedelta(days=today.weekday())
    else:
        start = today
    sessions = mcal.get_calendar("NYSE").schedule(start_date=start, end_date=today)
    if sessions.empty:
        return False
    return pd.Timestamp(sessions.index[0]).date() == today.date()


def _scheduled_run(freq: str) -> None:
    try:
        if not _is_rebalance_day(freq):
            logger.info("Not the first trading day of this %s period — skipping", freq)
            return
    except Exception as exc:
        logger.warning("Rebalance-day check failed (%s) — skipping run", exc)
        _send_alert(f"Rebalance-day check failed, run skipped: {exc}")
        return
    try:
        run_once()
    except Exception:
        # Already logged and alerted in run_once; keep the scheduler alive.
        pass


def _save_state(result, execution_report=None, *, run_id: str) -> None:
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    result.portfolio.to_parquet(CACHE_DIR / f"positions_{timestamp}.parquet")
    result.signals.to_parquet(CACHE_DIR / f"signals_{timestamp}.parquet")
    result.portfolio.to_parquet(CACHE_DIR / "latest_positions.parquet")
    result.signals.to_parquet(CACHE_DIR / "latest_signals.parquet")

    if result.ensemble_weights:
        save_ensemble_weights(result.ensemble_weights, run_id=run_id)

    provenance = {
        "data_vendor": None,
        "as_of_date": None,
        "universe_size": len(result.safe_tickers),
        "gross_target": getattr(result, "gross_target", None),
        "beta_target": getattr(result, "beta_target", None),
    }
    try:
        from data.vendors.registry import get_active_vendor
        provenance["data_vendor"] = get_active_vendor()
    except Exception:
        provenance["data_vendor"] = "yfinance"

    save_snapshot(
        run_id=run_id,
        portfolio=result.portfolio,
        signals=result.signals,
        macro_regime=result.macro_regime,
        should_halt=result.should_halt,
        halt_reason=result.halt_reason,
        risk_adjustments=result.risk_adjustments,
        execution_report=execution_report,
        ensemble_weights=result.ensemble_weights,
        provenance=provenance,
    )

    if execution_report:
        _append_trades(execution_report)

    logger.info("Saved state at %s (run_id=%s)", timestamp, run_id)


def _is_target_refresh_week(today, anchor: str, every_weeks: int) -> bool:
    """True when today's week is anchor + k * every_weeks weeks (weeks start Monday)."""
    import pandas as pd
    today = pd.Timestamp(today).normalize()
    monday = today - pd.Timedelta(days=today.weekday())
    a = pd.Timestamp(anchor).normalize()
    a = a - pd.Timedelta(days=a.weekday())
    return ((monday - a).days // 7) % every_weeks == 0


def _refresh_policy() -> tuple[int, str] | None:
    """(every_weeks, anchor) when the frozen blend is active with a multi-week refresh."""
    try:
        from config.loader import load_strategy_config
        cfg = load_strategy_config()
        mode = os.getenv("SIGNAL_MODE", cfg.get("signal", {}).get("mode", "kronos")).lower()
        if mode != "kronos_momentum_blend":
            return None
        from signals.blend import FROZEN_SPEC
        every = int(FROZEN_SPEC.get("target_refresh_weeks", 1))
        return (every, FROZEN_SPEC["refresh_anchor"]) if every > 1 else None
    except Exception as exc:
        logger.warning("Refresh policy unavailable (%s); refreshing every run", exc)
        return None


def _same_week(a, b) -> bool:
    import pandas as pd
    a, b = pd.Timestamp(a).normalize(), pd.Timestamp(b).normalize()
    return (a - pd.Timedelta(days=a.weekday())) == (b - pd.Timedelta(days=b.weekday()))


def _select_target(result, today=None) -> tuple[dict, bool, bool]:
    """
    Target for this run as (weights, adopted_now, complete).

    Without a refresh policy every run adopts the pipeline's target. With one,
    the new target is adopted on the first run of a refresh week (or when the
    standing target is missing or stale); other runs keep the standing target.
    `complete` says whether the portfolio already reached the standing target.
    """
    import pandas as pd
    new_target = portfolio_to_weights(result.portfolio)
    policy = _refresh_policy()
    if policy is None:
        return new_target, True, False
    every, anchor = policy
    today = pd.Timestamp(today or pd.Timestamp.now(tz="America/New_York").date())
    standing = None
    if STANDING_TARGET.exists():
        try:
            standing = json.loads(STANDING_TARGET.read_text())
        except Exception as exc:
            logger.warning("Unreadable standing target (%s); refreshing", exc)
    stale = standing is None or (today - pd.Timestamp(standing["set_on"])).days > every * 7 + 3
    refresh_due = _is_target_refresh_week(today, anchor, every) and not (
        standing is not None and _same_week(standing["set_on"], today)
    )
    if refresh_due or stale:
        STANDING_TARGET.parent.mkdir(parents=True, exist_ok=True)
        STANDING_TARGET.write_text(json.dumps({"set_on": str(today.date()), "weights": new_target, "complete": False}))
        append_audit("target_refresh", {"n": len(new_target), "stale": bool(stale)}, actor="production")
        logger.info("Target refreshed (%d names; every %d weeks)", len(new_target), every)
        return new_target, True, False
    logger.info("Off-cycle run: standing target set %s", standing["set_on"])
    weights = {k: float(v) for k, v in standing["weights"].items()}
    return weights, False, bool(standing.get("complete", False))


def _mark_target_complete(done: bool) -> None:
    if not STANDING_TARGET.exists():
        return
    try:
        st = json.loads(STANDING_TARGET.read_text())
        st["complete"] = bool(done)
        STANDING_TARGET.write_text(json.dumps(st))
    except Exception as exc:
        logger.warning("Could not update standing target: %s", exc)


DERISK_TOLERANCE = 0.02  # trade off-cycle when gross exposure exceeds target by > 2% of equity


MAX_RUN_SECONDS = 3600
_RUN_STARTED: tuple[float, str] | None = None  # (wall-clock time, New York date) at run start


def _mark_run_start() -> None:
    global _RUN_STARTED
    import pandas as pd
    _RUN_STARTED = (time.time(), str(pd.Timestamp.now(tz="America/New_York").date()))


def _run_too_old() -> str | None:
    """
    Why this run must not trade, or None. Wall-clock time counts a laptop suspend
    (systemd's TimeoutStartSec does not), so signals computed before a sleep are never
    traded on a later day or in a later session.
    """
    if _RUN_STARTED is None:
        return None
    import pandas as pd
    started, ny_date = _RUN_STARTED
    elapsed = time.time() - started
    limit = float(os.getenv("MAX_RUN_SECONDS", MAX_RUN_SECONDS))
    today = str(pd.Timestamp.now(tz="America/New_York").date())
    if today != ny_date:
        return f"stale run: started on {ny_date}, now {today} (New York)"
    if elapsed > limit:
        return f"stale run: {elapsed / 60:.0f} min since start > {limit / 60:.0f} min"
    return None


def _should_trade(adopted: bool, complete: bool, mult: float,
                  current: dict, target: dict) -> tuple[bool, str]:
    """
    Off-cycle runs trade only to finish a move, flatten, or cut excess exposure,
    so daily runs never churn positions back to target weights as prices drift.
    """
    if adopted:
        return True, "target adopted"
    if not complete:
        return True, "finishing move toward standing target"
    gross_now = sum(abs(v) for v in current.values())
    if mult <= 0 and gross_now > 0:
        return True, "drawdown flatten"
    if gross_now > sum(abs(v) for v in target.values()) + DERISK_TOLERANCE:
        return True, "de-risk: exposure above target"
    return False, "holding (off-cycle, at target)"


def _execute_portfolio(result, mode: str, run_id: str, prev_weights: dict | None):
    tracker = get_tracker()
    mode_label = "Alpaca paper" if mode == "paper" else ("Alpaca live" if mode == "live" else "dry")

    if tracker:
        tracker.start_step("execution", mode_label)

    # Before target selection: a stale run neither adopts its target nor trades
    late = _run_too_old()
    if late:
        logger.warning("Execution skipped: %s", late)
        _send_alert(f"Execution skipped: {late}")
        append_audit("stale_run_blocked", {"reason": late}, actor="production")
        if tracker:
            tracker.skip_step("execution", late)
        return None

    # Chosen before the dry/halt exits so the refresh schedule advances in every mode
    target_weights, adopted, complete = _select_target(result)

    if mode == "dry":
        logger.info("Dry run — skipping broker execution")
        if tracker:
            tracker.skip_step("execution", "dry run — no orders")
        return None

    if kill_switch_active():
        logger.warning("Execution skipped: kill switch")
        _send_alert("Execution skipped: kill switch")
        if tracker:
            tracker.skip_step("execution", "kill switch")
        return None

    manual_halt = load_halt_state().get("halted", False)
    if manual_halt:
        logger.warning("Execution skipped: manual trading halt active")
        _send_alert("Execution skipped: manual trading halt")
        if tracker:
            tracker.skip_step("execution", "manual halt")
        return None

    if result.should_halt:
        logger.warning("Execution skipped: %s", result.halt_reason)
        _send_alert(f"Execution skipped: {result.halt_reason}")
        if tracker:
            tracker.skip_step("execution", result.halt_reason)
        return None

    broker = create_broker("alpaca", paper=(mode != "live"))
    if not broker.connect():
        _send_alert("Broker connection failed")
        if tracker:
            tracker.fail_step("execution", "broker connect failed")
        return None

    account = broker.get_account_info()
    equity = float(account.get("equity", 0) or 0)
    buying_power = float(account.get("buying_power", 0) or 0)

    # Drawdown ladder
    mult = 1.0
    if equity > 0:
        value, peak, mult, basis = _ladder_drawdown(equity)
        if mult <= 0:
            # Flatten (sells only). Stays flat on later runs until the peak in
            # drawdown_peak.json is reset by hand (rel_peak on the relative basis).
            _send_alert(
                f"Drawdown ladder ({basis}): flattening book, manual reset required "
                f"(value={value:.4g} peak={peak:.4g}; reset the peak in {DRAWDOWN_STATE})"
            )
            append_audit("drawdown_flatten", {"equity": equity, "value": value, "peak": peak, "basis": basis},
                         actor="production")
            target_weights = {}
        elif mult < 1.0:
            logger.warning("Drawdown ladder: scaling targets by %.2f", mult)
            target_weights = {k: v * mult for k, v in target_weights.items()}

    current_weights = _broker_weights(broker)
    trade, why = _should_trade(adopted, complete, mult, current_weights, target_weights)
    if not trade:
        logger.info("No trades: %s", why)
        if tracker:
            tracker.skip_step("execution", why)
        return None
    logger.info("Trading: %s", why)
    limits = PreTradeLimits(require_market_open=_env_bool("REQUIRE_MARKET_OPEN", True))

    # Reductions go through in full; exposure-adding trades are scaled to fit the
    # turnover limit, so a build from cash spreads over several rebalances.
    target_weights, add_frac = limit_turnover(
        target_weights, current_weights, limits.max_daily_turnover
    )
    if add_frac < 1.0:
        logger.warning(
            "Turnover limit: executing %.0f%% of exposure-adding trades this run", add_frac * 100
        )
        append_audit("turnover_limited", {"add_fraction": add_frac}, actor="production")

    gate = check_pre_trade(
        target_weights,
        current_weights=current_weights,
        equity=equity,
        buying_power=buying_power,
        limits=limits,
    )
    if not gate.ok:
        _send_alert(f"Pre-trade gate blocked: {gate.reasons}")
        if tracker:
            tracker.fail_step("execution", "; ".join(gate.reasons))
        return {"success": False, "error": gate.reasons, "blocked_by_pre_trade": True}

    engine = ExecutionEngine(broker)
    report = engine.rebalance_portfolio(target_weights)
    report["turnover_add_fraction"] = add_frac
    report["trade_reason"] = why
    # The standing target is reached once a run executes it without turnover scaling
    _mark_target_complete(bool(report.get("success")) and add_frac >= 1.0)
    if not report.get("success"):
        _send_alert(f"Execution failed: {report.get('error', report)}")
        if tracker:
            tracker.fail_step("execution", str(report.get("error", report)))
    elif tracker:
        fills = len(report.get("fills", []))
        tracker.complete_step("execution", f"{mode_label} — {fills} fills")
        te = report.get("tracking_error_bps")
        if te is not None and te > 25:
            _send_alert(f"Tracking error {te:.1f} bps > 25 bps")
    return report


def _check_universe_mode(mode: str) -> None:
    """The S&P 1500 book is a dry-run shadow until stage 11 decides (research/PREREGISTRATION.md)."""
    universe = os.getenv("KRONOS_UNIVERSE", "sp500").lower()
    if universe != "sp500" and mode != "dry":
        raise SystemExit(
            f"KRONOS_UNIVERSE={universe} may only run with KRONOS_MODE=dry (stage 11 shadow book); got {mode!r}"
        )


def run_once() -> None:
    _mark_run_start()
    _check_universe_mode(os.getenv("KRONOS_MODE", "dry").lower())
    if not _is_trading_day() and not _env_bool("FORCE_RUN", False):
        logger.info("Non-trading day — skipping")
        return

    mode = os.getenv("KRONOS_MODE", "dry").lower()
    use_ensemble = _env_bool("USE_ENSEMBLE", default=True)
    use_kelly = _env_bool("USE_KELLY", default=True)
    long_only = _env_bool("LONG_ONLY", default=True)
    universe_limit = os.getenv("UNIVERSE_LIMIT")
    universe_limit = int(universe_limit) if universe_limit else None
    prev_weights = _load_prev_weights(mode)
    run_id = build_run_id()

    set_ic_context("production")
    manifest = create_run_manifest(run_id=run_id)
    save_run_manifest(manifest)
    append_audit("pipeline_start", {"mode": mode}, actor="production")

    logger.info(
        "Starting pipeline run %s (mode=%s, long_only=%s, prev_positions=%d)",
        run_id, mode, long_only, len(prev_weights) if prev_weights else 0,
    )

    try:
        result = run_pipeline(
            use_ensemble=use_ensemble,
            use_kelly=use_kelly,
            universe_limit=universe_limit,
            prev_weights=prev_weights,
            long_only=long_only,
            verbose=False,
            run_id=run_id,
            track_steps=True,
            defer_tracker_finish=True,
            state_context="production",
        )
        logger.info(
            "Pipeline complete: %d positions, gross=%.2f%%",
            len(result.portfolio),
            result.portfolio["Weight"].abs().sum() * 100,
        )

        execution_report = _execute_portfolio(result, mode, run_id, prev_weights)
        _save_state(result, execution_report, run_id=run_id)
        _check_alpha_monitor()
        from dashboard.pipeline_tracker import end_pipeline_run
        end_pipeline_run(success=True)
        finalize_run_manifest(run_id, success=True)
        append_audit("pipeline_complete", {"positions": len(result.portfolio)}, actor="production")

        if result.should_halt:
            _send_alert(f"Trading halt: {result.halt_reason}")

    except Exception as exc:
        logger.error("Pipeline failed: %s", exc, exc_info=True)
        finalize_run_manifest(run_id, success=False, error=str(exc))
        append_audit("pipeline_failed", {"error": str(exc)}, actor="production")
        from dashboard.pipeline_tracker import end_pipeline_run, get_tracker as gt
        t = gt()
        if t and t.current_step:
            t.fail_step(t.current_step, str(exc))
        end_pipeline_run(success=False)
        _send_alert(f"Pipeline failed: {exc}")
        raise


def main() -> None:
    import argparse

    parser = argparse.ArgumentParser(description="Kronos production runner")
    parser.add_argument("--once", action="store_true", help="Run once and exit")
    args = parser.parse_args()

    if args.once:
        run_once()
        return

    try:
        from config.loader import load_strategy_config
        reb = load_strategy_config().get("rebalance", {})
        freq = os.getenv("REBALANCE_FREQUENCY", reb.get("frequency", "weekly")).lower()
        run_time = os.getenv("REBALANCE_TIME", reb.get("time_et", "15:45"))
        tz_name = reb.get("timezone", "America/New_York")
    except Exception:
        freq = os.getenv("REBALANCE_FREQUENCY", "weekly").lower()
        run_time = os.getenv("REBALANCE_TIME", "15:45")
        tz_name = "America/New_York"

    try:
        from config.loader import load_strategy_config
        cfg = load_strategy_config()
        mode = os.getenv("SIGNAL_MODE", cfg.get("signal", {}).get("mode", "kronos")).lower()
        if mode == "kronos_momentum_blend":
            from signals.blend import FROZEN_SPEC
            if freq != FROZEN_SPEC["rebalance_frequency"]:
                logger.warning(
                    "Frozen blend spec: ignoring rebalance frequency %r, using %r (as evaluated)",
                    freq, FROZEN_SPEC["rebalance_frequency"],
                )
                freq = FROZEN_SPEC["rebalance_frequency"]
    except Exception as exc:
        logger.warning("Could not check frozen blend schedule: %s", exc)

    try:
        from apscheduler.schedulers.blocking import BlockingScheduler
        from apscheduler.triggers.cron import CronTrigger
        from zoneinfo import ZoneInfo

        tz = ZoneInfo(tz_name)

        scheduler = BlockingScheduler(timezone=tz)
        hour, minute = run_time.split(":")[:2]
        hour, minute = int(hour), int(minute)

        if freq not in ("daily", "weekly", "monthly"):
            freq = "weekly"
        # Fire every weekday; _scheduled_run trades only on the first NYSE
        # session of the period, so holidays shift the run instead of skipping it.
        trigger = CronTrigger(day_of_week="mon-fri", hour=hour, minute=minute, timezone=tz)
        scheduler.add_job(
            _scheduled_run, trigger, args=[freq], id="kronos_rebalance", replace_existing=True
        )
        logger.info("APScheduler started: %s at %s %s", freq, run_time, tz_name)
        # No implicit run at startup: a container restart must not trade off-schedule.
        if _env_bool("RUN_ON_START", False):
            logger.warning("RUN_ON_START set — running once now")
            _scheduled_run("daily")
        scheduler.start()
    except ImportError:
        # Fallback to schedule library (host local time — warn)
        import schedule
        logger.warning(
            "APScheduler unavailable — using schedule lib (host local time, not America/New_York). "
            "Install APScheduler + tzdata."
        )
        for day in ("monday", "tuesday", "wednesday", "thursday", "friday"):
            getattr(schedule.every(), day).at(run_time).do(_scheduled_run, freq)
        while True:
            schedule.run_pending()
            time.sleep(60)


if __name__ == "__main__":
    main()
