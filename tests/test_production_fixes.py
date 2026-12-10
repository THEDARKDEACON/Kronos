"""Tests for turnover limiting, rebalance scheduling and the frozen blend."""

import numpy as np
import pandas as pd
import pytest

from risk.pre_trade import PreTradeLimits, _split_turnover, check_pre_trade, limit_turnover


@pytest.fixture(autouse=True)
def _synthetic_bars_are_fresh(monkeypatch):
    """Synthetic OHLCV here ends in 2025; the live freshness check has its own tests."""
    import pipeline.core as core
    monkeypatch.setattr(core, "_fresh_share", lambda d, now=None: (1.0, pd.Timestamp("2025-01-01")))


# --- Turnover limiting -------------------------------------------------------

def _turnover(a, b):
    return sum(abs(a.get(s, 0.0) - b.get(s, 0.0)) for s in set(a) | set(b))


def test_build_from_cash_is_scaled_not_blocked():
    target = {f"T{i}": 0.025 for i in range(40)}  # 100% gross
    out, frac = limit_turnover(target, {}, 0.5)
    assert frac == pytest.approx(0.5)
    assert sum(out.values()) == pytest.approx(0.5)
    limits = PreTradeLimits(require_market_open=False)
    assert check_pre_trade(out, current_weights={}, equity=10_000, limits=limits).ok


def test_full_liquidation_always_allowed():
    current = {f"T{i}": 0.025 for i in range(40)}
    out, frac = limit_turnover({}, current, 0.5)
    assert out == {}
    assert frac == 1.0
    limits = PreTradeLimits(require_market_open=False)
    res = check_pre_trade(out, current_weights=current, equity=10_000, limits=limits)
    assert res.ok, res.reasons


def test_reductions_executed_in_full_adds_scaled():
    current = {"A": 0.05, "B": 0.05}
    target = {"A": 0.0, "B": 0.02, "C": 0.05, "D": 0.05}
    out, frac = limit_turnover(target, current, 0.05)
    assert out.get("A", 0.0) == 0.0          # exit done
    assert out["B"] == pytest.approx(0.02)   # trim done
    assert frac == pytest.approx(0.5)
    assert out["C"] == pytest.approx(0.025) and out["D"] == pytest.approx(0.025)
    _, adding = _split_turnover(out, current)
    assert adding == pytest.approx(0.05)


def test_sign_flip_counts_close_as_reduction():
    reducing, adding = _split_turnover({"A": -0.02}, {"A": 0.03})
    assert reducing == pytest.approx(0.03)
    assert adding == pytest.approx(0.02)


def test_within_limit_returns_target_unchanged():
    target = {"A": 0.04, "B": 0.03}
    current = {"A": 0.03, "B": 0.03}
    out, frac = limit_turnover(target, current, 0.5)
    assert out == target and frac == 1.0


# --- Rebalance scheduling ----------------------------------------------------

@pytest.fixture
def prod():
    pytest.importorskip("pandas_market_calendars")
    import scripts.run_production as prod
    return prod


@pytest.mark.parametrize(
    "freq, day, expected",
    [
        ("weekly", "2026-05-25", False),   # Memorial Day (Monday holiday)
        ("weekly", "2026-05-26", True),    # first session that week
        ("weekly", "2026-05-27", False),
        ("weekly", "2026-06-01", True),    # ordinary Monday
        ("monthly", "2026-01-01", False),  # New Year's Day
        ("monthly", "2026-01-02", True),   # first session of January
        ("monthly", "2026-08-03", True),   # Aug 1-2 2026 is a weekend
        ("monthly", "2026-08-04", False),
        ("daily", "2026-11-26", False),    # Thanksgiving
        ("daily", "2026-11-27", True),
    ],
)
def test_is_rebalance_day(prod, freq, day, expected):
    assert prod._is_rebalance_day(freq, pd.Timestamp(day)) is expected


def test_scheduled_run_survives_pipeline_error(prod, monkeypatch):
    monkeypatch.setattr(prod, "_is_rebalance_day", lambda freq: True)

    def boom():
        raise RuntimeError("pipeline failed")

    monkeypatch.setattr(prod, "run_once", boom)
    prod._scheduled_run("weekly")  # must not raise, or the scheduler dies


# --- Frozen blend ------------------------------------------------------------

def _ohlcv(n_names=30, n_days=300, seed=0):
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range("2025-01-01", periods=n_days)
    out = {}
    for i in range(n_names):
        drift = (i - n_names / 2) * 2e-4
        close = 100 * np.exp(np.cumsum(drift + 0.01 * rng.standard_normal(n_days)))
        out[f"T{i:02d}"] = pd.DataFrame({"timestamps": dates, "close": close})
    return out


def test_blend_matches_evaluated_spec():
    from signals.baselines import momentum_12_1
    from signals.blend import kronos_momentum_blend

    ohlcv = _ohlcv()
    rng = np.random.default_rng(1)
    names = sorted(ohlcv)
    kronos = pd.DataFrame(
        {"Score": rng.standard_normal(len(names)), "Predicted_Return": rng.standard_normal(len(names)) * 0.01},
        index=names,
    )
    out = kronos_momentum_blend(kronos, ohlcv)

    # Same construction as state/experiments/kronos_oos/blend.py
    mom = momentum_12_1(ohlcv)
    expected = kronos["Score"].rank(pct=True) + mom.rank(pct=True)
    assert out["Score"].rank().equals(expected.reindex(out.index).rank())

    # Expected return follows the blend ordering and is small (IC-scaled).
    assert np.sign(out["Predicted_Return"]).equals(np.sign(out["Blend_Z"]))
    assert out["Predicted_Return"].abs().max() < 0.05


def test_blend_drops_names_without_momentum_history():
    from signals.blend import kronos_momentum_blend

    ohlcv = _ohlcv()
    ohlcv["NEW"] = ohlcv["T00"].tail(100).copy()  # IPO: < 1 year of history
    names = sorted(ohlcv)
    kronos = pd.DataFrame({"Score": np.arange(len(names), dtype=float), "Predicted_Return": 0.0}, index=names)
    out = kronos_momentum_blend(kronos, ohlcv)
    assert "NEW" not in out.index
    assert len(out) == len(names) - 1


# --- Pipeline wiring ---------------------------------------------------------

def test_pipeline_blend_mode_wiring(monkeypatch):
    """Blend mode: no fundamentals screen, no FinBERT, optimizer gets blend scores."""
    from unittest.mock import MagicMock, patch

    from pipeline.core import run_pipeline

    monkeypatch.setenv("SIGNAL_MODE", "kronos_momentum_blend")
    ohlcv = _ohlcv(n_names=30, n_days=300)
    names = sorted(ohlcv)
    universe = pd.DataFrame({"Ticker": names, "Sector": "Tech"})
    fundamentals = pd.DataFrame({"Sector": "Tech"}, index=names[:10])  # screen would cut to 10
    kronos = pd.DataFrame(
        {"Score": np.linspace(1, -1, len(names)), "Predicted_Return": np.linspace(0.02, -0.02, len(names))},
        index=names,
    )
    gen = MagicMock()
    gen.generate_signals.return_value = kronos
    captured = {}

    def fake_construct(**kwargs):
        captured.update(kwargs)
        return pd.DataFrame({"Weight": [0.5, 0.5]}, index=names[:2])

    news = MagicMock()
    with patch("pipeline.core.get_universe", return_value=universe), \
         patch("pipeline.core.get_fundamentals", return_value=fundamentals) as fetch_fund, \
         patch("pipeline.core.get_safe_universe") as screen, \
         patch("pipeline.core.get_historical_ohlcv", return_value=ohlcv), \
         patch("pipeline.core.get_kronos_generator", return_value=gen), \
         patch("pipeline.core.construct_portfolio", side_effect=fake_construct), \
         patch("pipeline.core.NewsSentimentFetcher", news, create=True), \
         patch("pipeline.core.ENSEMBLE_AVAILABLE", False), \
         patch("pipeline.core.IC_TRACKER_AVAILABLE", False):
        result = run_pipeline(use_ensemble=True, verbose=False, track_steps=False)

    screen.assert_not_called()
    news.assert_not_called()
    fetch_fund.assert_not_called()  # sectors come from the universe snapshot
    assert len(result.safe_tickers) == len(names)
    assert not captured  # the optimizer is not used for the frozen blend (stage 12)
    assert {"Score", "Predicted_Return", "Kronos_Score", "Momentum_12_1"} <= set(result.signals.columns)
    w = result.portfolio["Weight"]
    assert len(w) == len(result.signals) // 5 and w.sum() == pytest.approx(1.0) and w.nunique() == 1
    assert result.gross_target == pytest.approx(1.0)
    assert result.ensemble_weights == {"kronos": 0.5, "momentum_12_1": 0.5}


def test_kronos_only_applies_macro_overlay_when_not_verbose(monkeypatch):
    """Regression: the Kronos-only branch used to be `elif verbose:`."""
    from unittest.mock import MagicMock, patch

    from pipeline.core import run_pipeline

    ohlcv = _ohlcv(n_names=5, n_days=120)
    names = sorted(ohlcv)
    gen = MagicMock()
    gen.generate_signals.return_value = pd.DataFrame({"Predicted_Return": 0.01}, index=names)
    overlay = MagicMock()
    overlay.return_value.get_targets.return_value = MagicMock(
        gross_target=0.4, beta_target=0.9, primary_regime="recession"
    )
    regime = MagicMock()
    regime.return_value.get_risk_adjustment_factors.return_value = {"exposure_multiplier": 1.0}
    regime.return_value.should_halt_trading.return_value = (False, "")
    with patch("pipeline.core.get_universe", return_value=pd.DataFrame({"Ticker": names})), \
         patch("pipeline.core.get_fundamentals", return_value=pd.DataFrame()), \
         patch("pipeline.core.get_historical_ohlcv", return_value=ohlcv), \
         patch("pipeline.core.get_kronos_generator", return_value=gen), \
         patch("pipeline.core.construct_portfolio", return_value=pd.DataFrame({"Weight": [0.4]}, index=names[:1])), \
         patch("pipeline.core.MacroRiskOverlay", overlay, create=True), \
         patch("pipeline.core.UnifiedRegimeDetector", regime, create=True), \
         patch("pipeline.core.ENSEMBLE_AVAILABLE", True), \
         patch("pipeline.core.IC_TRACKER_AVAILABLE", False):
        result = run_pipeline(use_ensemble=False, verbose=False, track_steps=False)

    assert result.macro_regime == "recession"
    assert result.gross_target == pytest.approx(0.4)


def test_pipeline_blend_fails_closed_on_low_ohlcv_coverage(monkeypatch):
    from unittest.mock import MagicMock, patch

    from pipeline.core import run_pipeline

    monkeypatch.setenv("SIGNAL_MODE", "kronos_momentum_blend")
    ohlcv = _ohlcv(n_names=30, n_days=300)
    names = sorted(ohlcv) + [f"MISSING{i}" for i in range(10)]  # 30/40 = 75% coverage
    universe = pd.DataFrame({"Ticker": names, "Sector": "Tech"})
    gen = MagicMock()
    with patch("pipeline.core.get_universe", return_value=universe), \
         patch("pipeline.core.get_historical_ohlcv", return_value=ohlcv), \
         patch("pipeline.core.get_kronos_generator", return_value=gen), \
         patch("pipeline.core.ENSEMBLE_AVAILABLE", False), \
         patch("pipeline.core.IC_TRACKER_AVAILABLE", False):
        with pytest.raises(RuntimeError, match="OHLCV coverage 75%"):
            run_pipeline(verbose=False, track_steps=False)
    gen.generate_signals.assert_not_called()


def test_frozen_overrides_report_conflicts():
    from signals.blend import frozen_overrides

    cfg = {"model_size": "small", "sample_count": 10, "signal_horizon_days": 5,
           "lookback_days": 400, "temperature": 1.0, "top_p": 0.9,
           "rebalance": {"frequency": "daily"}}
    assert frozen_overrides(cfg) == {}
    cfg.update(model_size="medium", sample_count="20", rebalance={"frequency": "weekly"})
    out = frozen_overrides(cfg)
    assert out == {"model_size": ("medium", "small"), "sample_count": ("20", 10),
                   "rebalance_frequency": ("weekly", "daily")}


def test_unsupported_model_size_fails_clearly():
    pytest.importorskip("torch")
    from strategy.kronos_alpha import KronosAlphaGenerator

    with pytest.raises(ValueError, match="Unsupported Kronos model size 'medium'"):
        KronosAlphaGenerator(model_size="medium", device="cpu")


def test_blend_mode_forces_frozen_model_inputs(monkeypatch):
    from unittest.mock import MagicMock, patch

    from pipeline.core import run_pipeline

    monkeypatch.setenv("SIGNAL_MODE", "kronos_momentum_blend")
    monkeypatch.setenv("MODEL_SIZE", "base")
    monkeypatch.setenv("KRONOS_SAMPLE_COUNT", "3")
    ohlcv = _ohlcv(n_names=30, n_days=300)
    names = sorted(ohlcv)
    gen = MagicMock()
    gen.generate_signals.return_value = pd.DataFrame(
        {"Score": np.linspace(1, -1, len(names)), "Predicted_Return": 0.0}, index=names
    )
    with patch("pipeline.core.get_universe", return_value=pd.DataFrame({"Ticker": names, "Sector": "Tech"})), \
         patch("pipeline.core.get_historical_ohlcv", return_value=ohlcv), \
         patch("pipeline.core.get_kronos_generator", return_value=gen) as factory, \
         patch("pipeline.core.construct_portfolio", return_value=pd.DataFrame({"Weight": [1.0]}, index=names[:1])), \
         patch("pipeline.core.ENSEMBLE_AVAILABLE", False), \
         patch("pipeline.core.IC_TRACKER_AVAILABLE", False):
        run_pipeline(verbose=False, track_steps=False)

    assert factory.call_args.kwargs["model_size"] == "small"
    kw = gen.generate_signals.call_args.kwargs
    assert kw["sample_count"] == 10 and kw["pred_len"] == 5 and kw["lookback"] == 400
    assert gen.temperature == 1.0 and gen.top_p == 0.9


# --- Live IC judgement -------------------------------------------------------

LIVE_CFG = {
    "column": "ensemble", "backtest_mean_ic": 0.029, "backtest_ic_std": 0.145,
    "min_weeks": 13, "stop_shortfall_se": 2.0, "stop_nonpositive_after_weeks": 26,
    "confirm_after_weeks": 52, "confirm_t_stat": 2.0,
}


def _ic_history(values, start="2027-01-04", kronos=None):
    """One row per week on the first NYSE session, like the scheduled runs."""
    from research.live_ic import _nyse_sessions
    days = _nyse_sessions(pd.bdate_range(start, periods=len(values) * 5 + 20))
    iso = days.isocalendar()
    firsts = pd.Series(days, index=days).groupby((iso["year"] * 100 + iso["week"]).values).first()
    dates = list(firsts.values[: len(values)])
    assert len(dates) == len(values)
    dates = [pd.Timestamp(d) for d in dates]
    return pd.DataFrame({
        "timestamp": [d.strftime("%Y-%m-%d") for d in dates],
        "ensemble": values,
        "kronos": kronos if kronos is not None else [0.0] * len(values),
    })


def test_live_ic_collecting_before_min_weeks():
    from research.live_ic import evaluate_live_ic
    r = evaluate_live_ic(_ic_history([0.05] * 12), LIVE_CFG)
    assert r["status"] == "collecting" and r["n_weeks"] == 12


def test_live_ic_stops_when_far_below_backtest():
    from research.live_ic import evaluate_live_ic
    r = evaluate_live_ic(_ic_history([-0.06] * 13), LIVE_CFG)  # floor ~ -0.051
    assert r["status"] == "stop"


def test_live_ic_noisy_but_consistent_continues():
    from research.live_ic import evaluate_live_ic
    r = evaluate_live_ic(_ic_history([-0.02] * 13), LIVE_CFG)  # below 0 but within 2 SE
    assert r["status"] == "continue"


def test_live_ic_stops_nonpositive_after_26_weeks():
    from research.live_ic import evaluate_live_ic
    r = evaluate_live_ic(_ic_history([0.1, -0.1] * 13), LIVE_CFG)
    assert r["n_weeks"] == 26 and r["status"] == "stop"


def test_live_ic_confirms_after_52_weeks():
    from research.live_ic import evaluate_live_ic
    rng = np.random.default_rng(0)
    vals = list(0.06 + 0.1 * rng.standard_normal(52))
    r = evaluate_live_ic(_ic_history(vals), LIVE_CFG)
    assert r["status"] == "confirmed" and r["t_stat"] >= 2


def test_live_ic_counts_one_session_per_week_from_start_date():
    from research.live_ic import weekly_ic_series
    df = pd.DataFrame({
        "timestamp": ["2026-11-22",   # Sunday dry run: not a session
                      "2026-11-23",   # Monday scheduled run
                      "2026-11-25",   # manual mid-week run: same week, ignored
                      "2026-11-30", "2027-01-04"],
        "ensemble": [9.0, 0.01, 9.0, 0.02, 0.03],
    })
    s = weekly_ic_series(df, "ensemble")
    assert list(s.values) == [0.01, 0.02, 0.03]
    s2 = weekly_ic_series(df, "ensemble", start_date="2026-11-30")
    assert list(s2.values) == [0.02, 0.03]


# --- 4-week target refresh (stage 5 decision) ---------------------------------

def test_target_refresh_weeks():
    import scripts.run_production as prod
    anchor = "2026-11-30"  # Monday
    assert prod._is_target_refresh_week("2026-11-30", anchor, 4)
    assert prod._is_target_refresh_week("2026-12-01", anchor, 4)      # Tuesday of a refresh week (holiday shift)
    assert not prod._is_target_refresh_week("2026-12-07", anchor, 4)
    assert not prod._is_target_refresh_week("2026-12-21", anchor, 4)
    assert prod._is_target_refresh_week("2026-12-28", anchor, 4)
    assert prod._is_target_refresh_week("2026-11-02", anchor, 4)      # before the anchor too


def test_select_target_keeps_standing_target_off_cycle(tmp_path, monkeypatch):
    import scripts.run_production as prod
    monkeypatch.setattr(prod, "STANDING_TARGET", tmp_path / "standing_target.json")
    monkeypatch.setattr(prod, "_refresh_policy", lambda: (4, "2026-11-30"))
    monkeypatch.setattr(prod, "append_audit", lambda *a, **k: None)

    def result(weights):
        return type("R", (), {"portfolio": pd.DataFrame({"Weight": list(weights.values())}, index=list(weights))})()

    # Refresh week: adopt the new target and persist it
    assert prod._select_target(result({"A": 0.05, "B": 0.05}), today="2026-11-30") == ({"A": 0.05, "B": 0.05}, True, False)
    # Later days of the same refresh week (daily runs): no re-adoption
    assert prod._select_target(result({"C": 0.05}), today="2026-12-02") == ({"A": 0.05, "B": 0.05}, False, False)
    # Off-cycle weeks: keep the standing target even though the signal changed
    assert prod._select_target(result({"C": 0.05}), today="2026-12-07")[0] == {"A": 0.05, "B": 0.05}
    prod._mark_target_complete(True)
    assert prod._select_target(result({"C": 0.05}), today="2026-12-21") == ({"A": 0.05, "B": 0.05}, False, True)
    # Next refresh week: adopt the new signal
    assert prod._select_target(result({"C": 0.05}), today="2026-12-28") == ({"C": 0.05}, True, False)


def test_select_target_refreshes_when_stale_or_missing(tmp_path, monkeypatch):
    import json as _json
    import scripts.run_production as prod
    path = tmp_path / "standing_target.json"
    monkeypatch.setattr(prod, "STANDING_TARGET", path)
    monkeypatch.setattr(prod, "_refresh_policy", lambda: (4, "2026-11-30"))
    monkeypatch.setattr(prod, "append_audit", lambda *a, **k: None)
    r = type("R", (), {"portfolio": pd.DataFrame({"Weight": [0.05]}, index=["NEW"])})()
    # Missing standing target on an off-cycle week: refresh anyway
    assert prod._select_target(r, today="2026-12-07") == ({"NEW": 0.05}, True, False)
    # Standing target older than 4 weeks + 3 days (missed refresh): refresh
    path.write_text(_json.dumps({"set_on": "2026-10-01", "weights": {"OLD": 0.05}}))
    assert prod._select_target(r, today="2026-12-07") == ({"NEW": 0.05}, True, False)


def test_no_refresh_policy_outside_blend_mode(monkeypatch):
    import scripts.run_production as prod
    monkeypatch.setenv("SIGNAL_MODE", "kronos")
    assert prod._refresh_policy() is None
    monkeypatch.setenv("SIGNAL_MODE", "kronos_momentum_blend")
    assert prod._refresh_policy() == (4, "2026-11-30")


def test_should_trade_rules_for_daily_runs():
    import scripts.run_production as prod
    tgt = {"A": 0.5, "B": 0.5}
    at_target = {"A": 0.52, "B": 0.49}        # drifted a little
    assert prod._should_trade(True, False, 1.0, {}, tgt)[0]                 # refresh: trade
    assert prod._should_trade(False, False, 1.0, at_target, tgt)[0]         # unfinished move: trade
    ok, why = prod._should_trade(False, True, 1.0, at_target, tgt)
    assert not ok and "holding" in why                                      # drift alone: no churn
    assert prod._should_trade(False, True, 0.0, at_target, {})[0]           # flatten
    half = {k: v * 0.5 for k, v in tgt.items()}
    assert prod._should_trade(False, True, 0.5, at_target, half)[0]         # de-risk to half gross
    assert not prod._should_trade(False, True, 1.0, {"A": 0.3}, tgt)[0]     # under target: wait for refresh


def test_frozen_schedule_runs_daily():
    from signals.blend import FROZEN_SPEC
    assert FROZEN_SPEC["rebalance_frequency"] == "daily"
    assert FROZEN_SPEC["target_refresh_weeks"] == 4


def test_shadow_universe_cannot_trade(monkeypatch):
    import scripts.run_production as prod
    monkeypatch.setenv("KRONOS_UNIVERSE", "sp1500")
    for mode in ("paper", "live"):
        with pytest.raises(SystemExit, match="only run with KRONOS_MODE=dry"):
            prod._check_universe_mode(mode)
    prod._check_universe_mode("dry")                     # allowed
    monkeypatch.setenv("KRONOS_UNIVERSE", "sp500")
    prod._check_universe_mode("paper")                   # normal paper book unaffected


def test_vix_spike_check_uses_the_analysed_date(monkeypatch):
    """Regression: should_halt_trading fetched VIX as of 'now', so backtests saw today's spikes."""
    from datetime import datetime
    import risk.regime_detector as rd
    seen = []
    det = rd.UnifiedRegimeDetector()
    monkeypatch.setattr(det.vol_detector, "fetch_vix_data",
                        lambda as_of_date=None: (seen.append(as_of_date), pd.Series([12.0] * 10))[1])
    det.analyze_current_regime(returns_df=None, as_of_date=datetime(2024, 6, 3))
    seen.clear()
    det.should_halt_trading()
    assert seen == [datetime(2024, 6, 3)]


def test_live_ic_judges_only_at_quarterly_checks():
    from research.live_ic import evaluate_live_ic
    cfg = {**LIVE_CFG, "check_every_weeks": 13}
    # Fine for 26 weeks, then four terrible weeks: not judged until week 39
    vals = [0.05] * 26 + [-0.9] * 4
    r = evaluate_live_ic(_ic_history(vals), cfg)
    assert r["status"] == "continue" and r["judged_at_week"] == 26 and r["next_check_week"] == 39
    # A stop at an earlier check stays in force even if later weeks recover
    vals = [-0.06] * 13 + [0.5] * 20
    r = evaluate_live_ic(_ic_history(vals), cfg)
    assert r["status"] == "stop" and r["judged_at_week"] == 13 and r["next_check_week"] is None


def test_frozen_book_equal_weight_top_fifth():
    from signals.blend import frozen_book
    sig = pd.DataFrame({"Score": np.arange(50, dtype=float), "Predicted_Return": 0.001}, index=[f"T{i}" for i in range(50)])
    fund = pd.DataFrame({"Sector": "Tech"}, index=sig.index)
    book = frozen_book(sig, fund)
    assert list(book.index) == [f"T{i}" for i in range(49, 39, -1)]
    assert book["Weight"].sum() == pytest.approx(1.0) and book["Weight"].nunique() == 1
    assert (book["Sector"] == "Tech").all() and (book["Position"] == "LONG").all()


def test_name_cap_never_blocks_trimming_a_drifted_position():
    limits = PreTradeLimits(require_market_open=False)
    # Drifted to 12%, trimmed to 8%: still above the 5% cap but reducing -> allowed
    assert check_pre_trade({"A": 0.08}, current_weights={"A": 0.12}, equity=10_000, limits=limits).ok
    # Raising a name above the cap is still blocked
    res = check_pre_trade({"A": 0.08}, current_weights={"A": 0.03}, equity=10_000, limits=limits)
    assert not res.ok and any("A weight" in r for r in res.reasons)
