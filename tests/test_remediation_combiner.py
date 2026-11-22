"""Phase 4 — SignalCombiner z-scoring and shrinkage."""

from __future__ import annotations

import numpy as np
import pandas as pd

from signals.combiner import SignalCombiner, cross_sectional_zscore


# numpy used in filter-mode test


def test_zscore_is_cross_sectional():
    s = pd.Series({"A": 0.01, "B": 0.02, "C": 0.03, "D": -0.01, "E": 0.0})
    z = cross_sectional_zscore(s)
    assert abs(z.mean()) < 0.5  # rank→normal with n=5 is coarse
    assert z["C"] > z["A"] > z["D"]


def test_missing_sentiment_is_neutral():
    kronos = pd.DataFrame({
        "Predicted_Return": [0.02, 0.01, -0.01],
        "Score": [1.0, 0.5, -0.5],
        "Pred_Vol": [0.02, 0.02, 0.02],
    }, index=["A", "B", "C"])
    sentiment = pd.DataFrame({
        "Sentiment_Score": [0.8],
        "Confidence": [0.9],
    }, index=["A"])
    c = SignalCombiner(finbert_mode="alpha")
    out = c.combine_signals(kronos, sentiment)
    assert out.loc["B", "Has_Sentiment"] == False
    assert out.loc["B", "Sentiment_Z"] == 0.0
    assert out.loc["A", "Has_Sentiment"] == True


def test_weights_freeze_without_ic_history():
    c = SignalCombiner(kronos_weight=0.7, sentiment_weight=0.3, min_ic_observations=12)
    w = c.adapt_weights({"kronos": [0.05, 0.02], "sentiment": [0.01]})
    assert abs(w["kronos"] - 0.7) < 1e-6


def test_weights_adapt_with_enough_ic():
    c = SignalCombiner(min_ic_observations=5, shrink_prior_n=26, adaptation_speed=1.0)
    kronos_ics = [0.1] * 20
    sent_ics = [0.0] * 20
    w = c.adapt_weights({"kronos": kronos_ics, "sentiment": sent_ics})
    assert w["kronos"] > w["sentiment"]


def test_filter_mode_excludes_negative_sentiment():
    # Many names so B is clearly the bottom after z-score
    tickers = [f"T{i}" for i in range(20)]
    kronos = pd.DataFrame({
        "Predicted_Return": np.linspace(0.02, -0.01, 20),
        "Score": np.linspace(1.0, -0.5, 20),
        "Pred_Vol": np.full(20, 0.02),
    }, index=tickers)
    sent_scores = np.linspace(0.5, 0.4, 20)
    sent_scores[-1] = -0.99  # worst
    sentiment = pd.DataFrame({
        "Sentiment_Score": sent_scores,
        "Confidence": np.ones(20),
    }, index=tickers)
    c = SignalCombiner(finbert_mode="filter", sentiment_filter_z=-1.0)
    out = c.combine_signals(kronos, sentiment)
    worst = tickers[-1]
    assert out.loc[worst, "Sentiment_Z"] < -1.0
    assert bool(out.loc[worst, "Exclude"]) is True
