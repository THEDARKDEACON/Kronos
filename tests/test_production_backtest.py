"""Construction helpers of research.production_backtest."""

import pandas as pd
import pytest

from research.production_backtest import target_weights


def test_constructions():
    run = {"weights": {"A": 0.02, "B": 0.01}, "gross_target": 0.6,
           "scores": {f"T{i}": float(i) for i in range(10)}}
    assert target_weights(run, "production") == {"A": 0.02, "B": 0.01}
    ov = target_weights(run, "ew_quintile_overlay")
    assert set(ov) == {"T9", "T8"} and sum(ov.values()) == pytest.approx(0.6)
    full = target_weights(run, "ew_quintile_full")
    assert set(full) == {"T9", "T8"} and sum(full.values()) == pytest.approx(1.0)
