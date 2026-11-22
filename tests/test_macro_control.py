"""Checks for the statistics used by research.macro_control."""

import numpy as np
import pandas as pd
import pytest

from research.macro_control import _momentum, holm, ols_nw


def test_ols_nw_recovers_slope_and_plain_se_without_autocorrelation():
    rng = np.random.default_rng(0)
    x = pd.Series(rng.standard_normal(2000))
    y = 0.3 * x + rng.standard_normal(2000)
    r = ols_nw(y, x, lags=0)
    assert r["slope"] == pytest.approx(0.3, abs=0.05)
    # With i.i.d. errors the HC/NW SE is close to the classic OLS SE (1/sqrt(n))
    assert r["se"] == pytest.approx(1 / np.sqrt(2000), rel=0.15)


def test_ols_nw_widens_se_under_autocorrelation():
    rng = np.random.default_rng(1)
    n = 2000
    x = pd.Series(np.cumsum(rng.standard_normal(n)) * 0.05).diff().fillna(0).rolling(5).mean().fillna(0)
    e = pd.Series(rng.standard_normal(n)).rolling(5).mean().fillna(0)
    y = e  # no true relation, autocorrelated x and errors
    assert ols_nw(y, x, lags=8)["se"] > ols_nw(y, x, lags=0)["se"]


def test_holm_matches_hand_computation():
    # p sorted: 0.01*3=0.03, 0.02*2=0.04, 0.04*1=0.04
    assert holm([0.04, 0.01, 0.02]) == pytest.approx([0.04, 0.03, 0.04])
    assert holm([0.5, 0.9]) == pytest.approx([1.0, 1.0])


def test_momentum_matches_baseline_definition():
    from signals.baselines import momentum_12_1

    dates = pd.bdate_range("2020-01-01", periods=300)
    rng = np.random.default_rng(2)
    px = pd.DataFrame(
        100 * np.exp(np.cumsum(0.01 * rng.standard_normal((300, 4)), axis=0)),
        index=dates, columns=list("ABCD"),
    )
    ohlcv = {t: pd.DataFrame({"timestamps": dates, "close": px[t].values}) for t in px}
    ours = _momentum(px, list("ABCD"), len(px) - 1)
    theirs = momentum_12_1(ohlcv)
    pd.testing.assert_series_equal(ours.sort_index(), theirs.sort_index(), check_names=False)
