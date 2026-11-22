"""Strategy protocol — score a panel slice into a cross-sectional Series."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, Optional, Protocol, runtime_checkable

import pandas as pd


@dataclass
class StrategyConfig:
    name: str = "kronos"
    params: Dict[str, Any] = field(default_factory=dict)


@runtime_checkable
class Strategy(Protocol):
    name: str

    def score(self, panel_slice: pd.DataFrame, as_of: Optional[str] = None) -> pd.Series:
        """Return cross-sectional scores indexed by ticker (higher = more long)."""
        ...


class KronosStrategy:
    name = "kronos"

    def __init__(self, use_risk_adjusted: bool = True):
        self.use_risk_adjusted = use_risk_adjusted

    def score(self, panel_slice: pd.DataFrame, as_of: Optional[str] = None) -> pd.Series:
        if panel_slice is None or panel_slice.empty:
            return pd.Series(dtype=float)
        if self.use_risk_adjusted and "Score" in panel_slice.columns:
            return panel_slice["Score"].astype(float)
        if "Predicted_Return" in panel_slice.columns:
            return panel_slice["Predicted_Return"].astype(float)
        raise KeyError("panel_slice needs Score or Predicted_Return")


class EnsembleStrategy:
    name = "ensemble"

    def __init__(self):
        from signals.combiner import SignalCombiner
        self.combiner = SignalCombiner.from_config()

    def score(self, panel_slice: pd.DataFrame, as_of: Optional[str] = None) -> pd.Series:
        """
        panel_slice may already be a combiner output (Combined_Z) or raw Kronos + Sentiment cols.
        """
        if panel_slice is None or panel_slice.empty:
            return pd.Series(dtype=float)
        if "Combined_Z" in panel_slice.columns:
            out = panel_slice["Combined_Z"].astype(float)
            if "Exclude" in panel_slice.columns:
                out = out.where(~panel_slice["Exclude"].fillna(False), other=float("nan")).dropna()
            return out
        kronos = panel_slice[["Predicted_Return"]].copy() if "Predicted_Return" in panel_slice.columns else panel_slice
        sentiment = None
        if "Sentiment_Score" in panel_slice.columns:
            sentiment = panel_slice[["Sentiment_Score"]].copy()
            if "Confidence" in panel_slice.columns:
                sentiment["Confidence"] = panel_slice["Confidence"]
        combined = self.combiner.combine_signals(kronos, sentiment)
        return combined["Combined_Z"]


class MomentumStrategy:
    name = "momentum_12_1"

    def score(self, panel_slice: pd.DataFrame, as_of: Optional[str] = None) -> pd.Series:
        col = "momentum_12_1" if "momentum_12_1" in panel_slice.columns else "Predicted_Return"
        return panel_slice[col].astype(float)


def get_strategy(name: str) -> Strategy:
    mapping = {
        "kronos": KronosStrategy,
        "ensemble": EnsembleStrategy,
        "momentum_12_1": MomentumStrategy,
    }
    cls = mapping.get(name, KronosStrategy)
    return cls()
