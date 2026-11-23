"""Timing and statistic checks for research.stages_4_6."""

import numpy as np
import pandas as pd
import pytest

from research.stages_4_6 import _qlike, entry_index, nw_mean


def test_entry_session_timing():
    # Sessions: Thu 2026-11-19, Fri 11-20, Mon 11-23 (weekend in between)
    s = pd.DatetimeIndex(["2026-11-19", "2026-11-20", "2026-11-23"])
    assert s[entry_index(s, pd.Timestamp("2026-11-20"), "pre")] == pd.Timestamp("2026-11-20")   # Fri 7:00 -> Fri open
    assert s[entry_index(s, pd.Timestamp("2026-11-19"), "post")] == pd.Timestamp("2026-11-20")  # Thu 16:05 -> Fri open
    assert s[entry_index(s, pd.Timestamp("2026-11-20"), "post")] == pd.Timestamp("2026-11-23")  # Fri 16:05 -> Mon open
    assert s[entry_index(s, pd.Timestamp("2026-11-21"), "pre")] == pd.Timestamp("2026-11-23")   # Sat release -> Mon open


def test_qlike_zero_for_perfect_forecast_and_penalizes_errors():
    rv = pd.Series([0.02, 0.03, 0.05])
    assert _qlike(rv, rv) == pytest.approx(0.0)
    assert _qlike(rv, rv * 0.5) > _qlike(rv, rv * 0.9) > 0


def test_nw_mean_iid():
    rng = np.random.default_rng(0)
    r = nw_mean(pd.Series(0.01 + 0.05 * rng.standard_normal(4000)), lags=6)
    assert r["mean"] == pytest.approx(0.01, abs=0.003)
    assert r["se"] == pytest.approx(0.05 / np.sqrt(4000), rel=0.2)
