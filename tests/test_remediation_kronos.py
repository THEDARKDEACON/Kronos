"""Phase 3 — Kronos signal correctness (mocked predictor)."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from strategy.kronos_alpha import KronosAlphaGenerator


@pytest.fixture
def sample_ohlcv():
    dfs = {}
    for ticker in ["AAPL", "MSFT", "GOOGL"]:
        # Include a future date past as_of to ensure filtering works
        dates = pd.bdate_range("2024-01-02", periods=150)
        dfs[ticker] = pd.DataFrame({
            "open": np.linspace(100, 110, 150),
            "high": np.linspace(105, 115, 150),
            "low": np.linspace(95, 105, 150),
            "close": np.linspace(102, 112, 150),
            "volume": np.full(150, 1_000_000.0),
            "amount": np.zeros(150),
            "timestamps": dates,
        })
    return dfs


def test_business_day_future_timestamps_and_as_of_filter(monkeypatch, sample_ohlcv):
    gen = KronosAlphaGenerator.__new__(KronosAlphaGenerator)
    gen.predictor = object()
    gen.batch_size = 32
    gen.use_amp = False
    gen.device = "cpu"
    gen.sample_count = 2
    gen.temperature = 1.0
    gen.top_p = 0.9

    captured = {}

    def fake_predict_batch(**kwargs):
        captured["y_ts"] = kwargs["y_timestamp_list"]
        captured["df_list"] = kwargs["df_list"]
        n = len(kwargs["df_list"])
        return [pd.DataFrame({"close": [105.0, 106.0, 107.0, 108.0, 109.0]}) for _ in range(n)]

    gen.predictor = type("P", (), {
        "predict_batch": lambda self, **kw: fake_predict_batch(**kw)
    })()

    import strategy.kronos_alpha as mod
    import contextlib
    monkeypatch.setattr(mod, "torch", type("T", (), {
        "manual_seed": staticmethod(lambda s: None),
        "cuda": type("C", (), {
            "is_available": staticmethod(lambda: False),
            "manual_seed_all": staticmethod(lambda s: None),
            "amp": type("A", (), {
                "autocast": staticmethod(lambda **k: contextlib.nullcontext())
            })(),
            "empty_cache": staticmethod(lambda: None),
        })(),
    })())
    monkeypatch.setattr(mod, "KRONOS_AVAILABLE", True)

    as_of = "2024-07-01"  # enough history after lookback filter
    signals = KronosAlphaGenerator.generate_signals(
        gen, sample_ohlcv, lookback=40, pred_len=5, as_of_date=as_of, sample_count=2
    )

    assert not signals.empty
    assert "Predicted_Return" in signals.columns
    assert "Pred_Std" in signals.columns
    assert "Score" in signals.columns

    # Future timestamps must be business days (no Saturday/Sunday)
    y0 = captured["y_ts"][0]
    for ts in y0:
        assert pd.Timestamp(ts).weekday() < 5

        # as_of filter: last input timestamp <= as_of; length ~ lookback*0.9
        for df in captured["df_list"]:
            assert len(df) >= 30
            assert len(df) <= 40


def test_multi_sample_aggregation_columns(monkeypatch, sample_ohlcv):
    gen = KronosAlphaGenerator.__new__(KronosAlphaGenerator)
    gen.batch_size = 8
    gen.use_amp = False
    gen.device = "cpu"
    gen.sample_count = 3
    gen.temperature = 1.0
    gen.top_p = 0.9

    calls = {"n": 0}

    def fake_predict_batch(**kwargs):
        calls["n"] += 1
        n = len(kwargs["df_list"])
        # Vary closes slightly per call
        base = 100 + calls["n"]
        return [pd.DataFrame({"close": [base + i for i in range(5)]}) for _ in range(n)]

    gen.predictor = type("P", (), {
        "predict_batch": lambda self, **kw: fake_predict_batch(**kw)
    })()

    import strategy.kronos_alpha as mod
    import contextlib
    monkeypatch.setattr(mod, "torch", type("T", (), {
        "manual_seed": staticmethod(lambda s: None),
        "cuda": type("C", (), {
            "is_available": staticmethod(lambda: False),
            "manual_seed_all": staticmethod(lambda s: None),
            "amp": type("A", (), {
                "autocast": staticmethod(lambda **k: contextlib.nullcontext())
            })(),
            "empty_cache": staticmethod(lambda: None),
        })(),
    })())
    monkeypatch.setattr(mod, "KRONOS_AVAILABLE", True)

    signals = KronosAlphaGenerator.generate_signals(
        gen, sample_ohlcv, lookback=40, pred_len=5, as_of_date="2024-07-01", sample_count=3
    )
    assert not signals.empty
    assert calls["n"] == 3  # one batch pass per sample
    assert (signals["Pred_Std"] >= 0).all()
