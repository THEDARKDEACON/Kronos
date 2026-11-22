"""
Multi-Model Signal Ensemble Module

Primary implementation: signals.combiner.SignalCombiner
AdaptiveEnsemble is a thin wrapper for backward compatibility.
Macro is a risk overlay (risk/macro_overlay.py), not a cross-sectional signal.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

from signals.combiner import SignalCombiner, cross_sectional_zscore, winsorize_series

__all__ = [
    "AdaptiveEnsemble",
    "SignalCombiner",
    "ModelPerformance",
    "EnsembleSignal",
    "create_ensemble_signals",
    "get_top_ensemble_picks",
    "cross_sectional_zscore",
    "winsorize_series",
]


@dataclass
class ModelPerformance:
    model_name: str
    ic_1d: float
    ic_5d: float
    volatility: float
    sharpe: float
    hit_rate: float
    decay_factor: float


@dataclass
class EnsembleSignal:
    ticker: str
    kronos_signal: float
    sentiment_signal: float
    macro_tilt: float
    ensemble_score: float
    confidence: float
    raw_predicted_return: float


class AdaptiveEnsemble(SignalCombiner):
    """Backward-compatible name for SignalCombiner."""

    def __init__(
        self,
        kronos_weight: float = 0.7,
        sentiment_weight: float = 0.3,
        macro_weight: float = 0.0,  # ignored — macro is overlay only
        adaptation_speed: float = 0.1,
        **kwargs,
    ):
        super().__init__(
            kronos_weight=kronos_weight,
            sentiment_weight=sentiment_weight,
            adaptation_speed=adaptation_speed,
            **{k: v for k, v in kwargs.items() if k in (
                "min_ic_observations", "shrink_prior_n", "finbert_mode", "sentiment_filter_z"
            )},
        )

    def combine_signals(  # type: ignore[override]
        self,
        kronos_signals: pd.DataFrame,
        sentiment_signals: Optional[pd.DataFrame] = None,
        macro_tilts: Optional[Dict[str, float]] = None,
    ) -> pd.DataFrame:
        del macro_tilts  # intentionally unused
        out = super().combine_signals(kronos_signals, sentiment_signals)
        if out.empty:
            return out
        out = out.rename(columns={
            "Combined_Z": "Ensemble_Score",
            "Predicted_Return": "Raw_Predicted_Return",
        })
        if "Raw_Predicted_Return" not in out.columns and "Ensemble_Score" in out.columns:
            out["Raw_Predicted_Return"] = out["Ensemble_Score"] * 0.05
        out["Kronos_Signal"] = out["Kronos_Z"] if "Kronos_Z" in out.columns else 0.0
        out["Sentiment_Signal"] = out["Sentiment_Z"] if "Sentiment_Z" in out.columns else 0.0
        out["Macro_Tilt"] = 0.0
        # Pipeline expects Predicted_Return
        out["Predicted_Return"] = out["Raw_Predicted_Return"]
        return out


def create_ensemble_signals(
    kronos_df: pd.DataFrame,
    sentiment_df: pd.DataFrame,
    macro_regime=None,
    adapt_weights: bool = True,
) -> pd.DataFrame:
    del macro_regime
    ensemble = AdaptiveEnsemble()
    if adapt_weights:
        ensemble.adapt_weights()
    return ensemble.combine_signals(kronos_df, sentiment_df)


def get_top_ensemble_picks(
    ensemble_df: pd.DataFrame,
    n_long: int = 20,
    n_short: int = 20,
    min_confidence: float = 0.3,
) -> Tuple[List[str], List[str]]:
    score_col = "Ensemble_Score" if "Ensemble_Score" in ensemble_df.columns else "Combined_Z"
    qualified = ensemble_df[ensemble_df.get("Confidence", 1.0) >= min_confidence]
    sorted_df = qualified.sort_values(score_col, ascending=False)
    longs = sorted_df.head(n_long).index.tolist()
    shorts = sorted_df.tail(n_short).index.tolist()
    return longs, shorts
