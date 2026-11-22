"""
SignalCombiner — cross-sectional z-scored ensemble with shrunk IC-IR weights.

Macro is NOT in the cross-sectional score (see risk/macro_overlay.py).
FinBERT default role is filter; alpha mode is opt-in after IC gate.
"""

from __future__ import annotations

from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

from kronos_logging import get_logger

logger = get_logger("combiner")


def winsorize_series(s: pd.Series, lower: float = 0.01, upper: float = 0.99) -> pd.Series:
    if s.empty:
        return s
    lo, hi = s.quantile(lower), s.quantile(upper)
    return s.clip(lo, hi)


def cross_sectional_zscore(s: pd.Series) -> pd.Series:
    """Winsorize → rank → map ranks to approx standard normal z-scores."""
    if s.empty or s.notna().sum() < 2:
        return pd.Series(0.0, index=s.index)
    w = winsorize_series(s.dropna())
    n = len(w)
    # Mid-rank percentile avoids 0/1 extremes that explode norm.ppf
    ranks = (w.rank(method="average") - 0.5) / n
    try:
        from scipy.stats import norm
        z = pd.Series(norm.ppf(ranks.clip(1e-4, 1 - 1e-4)), index=ranks.index)
    except Exception:
        z = (ranks - ranks.mean()) / (ranks.std() + 1e-8)
    out = pd.Series(0.0, index=s.index, dtype=float)
    out.loc[z.index] = z
    return out


class SignalCombiner:
    """
    Combine Kronos (+ optional FinBERT) into a single cross-sectional alpha.
    """

    def __init__(
        self,
        kronos_weight: float = 0.7,
        sentiment_weight: float = 0.3,
        min_ic_observations: int = 12,
        shrink_prior_n: int = 26,
        adaptation_speed: float = 0.1,
        finbert_mode: str = "filter",
        sentiment_filter_z: float = -1.5,
    ):
        self.base_weights = {"kronos": kronos_weight, "sentiment": sentiment_weight}
        # Renormalize base to sum 1
        total = sum(self.base_weights.values())
        self.base_weights = {k: v / total for k, v in self.base_weights.items()}
        self.current_weights = self.base_weights.copy()
        self.min_ic_observations = min_ic_observations
        self.shrink_prior_n = shrink_prior_n
        self.adaptation_speed = adaptation_speed
        self.finbert_mode = finbert_mode
        self.sentiment_filter_z = sentiment_filter_z
        self.ic_history: Dict[str, List[float]] = {"kronos": [], "sentiment": []}

    @classmethod
    def from_config(cls):
        try:
            from config.loader import load_strategy_config
            cfg = load_strategy_config()
            ens = cfg.get("ensemble", {})
            return cls(
                kronos_weight=float(ens.get("kronos_weight", 0.7)),
                sentiment_weight=float(ens.get("sentiment_weight", 0.3)),
                min_ic_observations=int(ens.get("min_ic_observations", 12)),
                shrink_prior_n=int(ens.get("shrink_prior_n", 26)),
                adaptation_speed=float(ens.get("adaptation_speed", 0.1)),
                finbert_mode=str(ens.get("finbert_mode", "filter")),
                sentiment_filter_z=float(ens.get("sentiment_filter_z", -1.5)),
            )
        except Exception:
            return cls()

    def adapt_weights(self, ic_history: Optional[Dict[str, List[float]]] = None) -> Dict[str, float]:
        """
        Weight by IC information ratio, shrunk toward equal weight.
        Requires min_ic_observations before adapting; otherwise freeze at base.
        """
        if ic_history:
            for k, v in ic_history.items():
                if k in self.ic_history and v:
                    self.ic_history[k] = list(v)

        n_obs = min(len(self.ic_history["kronos"]), len(self.ic_history.get("sentiment", [])) or len(self.ic_history["kronos"]))
        # Use kronos length as primary gate
        n_kronos = len(self.ic_history["kronos"])
        if n_kronos < self.min_ic_observations:
            self.current_weights = self.base_weights.copy()
            logger.info(
                "IC history short (%d < %d) — freezing base weights %s",
                n_kronos, self.min_ic_observations, self.current_weights,
            )
            return self.current_weights

        raw_ir: Dict[str, float] = {}
        for name in ("kronos", "sentiment"):
            series = self.ic_history.get(name) or []
            if len(series) < self.min_ic_observations:
                raw_ir[name] = 0.0
                continue
            recent = np.array(series[-20:], dtype=float)
            mu, sigma = float(np.mean(recent)), float(np.std(recent) + 1e-8)
            raw_ir[name] = max(0.0, mu / sigma)

        # Equal-weight prior among alpha models
        models = list(raw_ir.keys())
        equal = {m: 1.0 / len(models) for m in models}
        n = max(n_kronos, 1)
        lam = n / (n + self.shrink_prior_n)

        total_ir = sum(raw_ir.values())
        if total_ir <= 0:
            target = equal
        else:
            ir_w = {m: raw_ir[m] / total_ir for m in models}
            target = {m: (1 - lam) * equal[m] + lam * ir_w[m] for m in models}

        # Smooth
        for m in models:
            self.current_weights[m] = (
                (1 - self.adaptation_speed) * self.current_weights.get(m, equal[m])
                + self.adaptation_speed * target[m]
            )
        tot = sum(self.current_weights.values())
        self.current_weights = {k: v / tot for k, v in self.current_weights.items()}
        logger.info("Adapted ensemble weights: %s (lambda=%.3f)", self.current_weights, lam)
        return self.current_weights

    def combine_signals(
        self,
        kronos_signals: pd.DataFrame,
        sentiment_signals: Optional[pd.DataFrame] = None,
    ) -> pd.DataFrame:
        """
        Cross-sectionally z-score Kronos Score (or Predicted_Return) and optional
        sentiment; combine with current weights. Macro is excluded.
        """
        if kronos_signals.empty:
            return pd.DataFrame()

        score_col = "Score" if "Score" in kronos_signals.columns else "Predicted_Return"
        kronos_raw = kronos_signals[score_col].astype(float)
        kronos_z = cross_sectional_zscore(kronos_raw)

        sentiment_z = pd.Series(0.0, index=kronos_z.index)
        sentiment_conf = pd.Series(0.0, index=kronos_z.index)
        has_sentiment = pd.Series(False, index=kronos_z.index)
        coverage = 0

        if sentiment_signals is not None and not sentiment_signals.empty:
            common = kronos_z.index.intersection(sentiment_signals.index)
            if len(common):
                sent = sentiment_signals.loc[common, "Sentiment_Score"].astype(float)
                sentiment_z.loc[common] = cross_sectional_zscore(sent).loc[common]
                if "Confidence" in sentiment_signals.columns:
                    sentiment_conf.loc[common] = sentiment_signals.loc[common, "Confidence"].astype(float)
                has_sentiment.loc[common] = True
                coverage = int(has_sentiment.sum())

        use_sentiment_alpha = self.finbert_mode == "alpha"
        w_k = self.current_weights.get("kronos", 0.7)
        w_s = self.current_weights.get("sentiment", 0.3) if use_sentiment_alpha else 0.0
        if not use_sentiment_alpha:
            w_k = 1.0

        combined_z = w_k * kronos_z + w_s * sentiment_z * sentiment_conf.clip(0, 1)

        # Agreement confidence: lower disagreement → higher confidence
        if use_sentiment_alpha:
            disagreement = (kronos_z - sentiment_z).abs()
            confidence = (1.0 - (disagreement / 4.0).clip(0, 1)).where(has_sentiment, 0.7)
        else:
            confidence = pd.Series(0.8, index=kronos_z.index)

        # Filter mode: mark names to exclude
        exclude = pd.Series(False, index=kronos_z.index)
        if self.finbert_mode == "filter" and coverage > 0:
            exclude = sentiment_z < self.sentiment_filter_z

        # Scale combined z back toward return space using kronos vol if present
        if "Pred_Vol" in kronos_signals.columns:
            vol = kronos_signals["Pred_Vol"].reindex(kronos_z.index).fillna(0.02)
        else:
            vol = pd.Series(0.02, index=kronos_z.index)
        # Grinold-ish: alpha ≈ z * vol * (kept small); IC applied later in optimizer
        raw_return = combined_z * vol * 0.1

        out = pd.DataFrame({
            "Kronos_Z": kronos_z,
            "Sentiment_Z": sentiment_z,
            "Combined_Z": combined_z,
            "Confidence": confidence,
            "Predicted_Return": raw_return,
            "Score": combined_z,
            "Exclude": exclude,
            "Has_Sentiment": has_sentiment,
            "Kronos_Weight": w_k,
            "Sentiment_Weight": w_s,
            "Sentiment_Coverage": coverage / max(len(kronos_z), 1),
        }, index=kronos_z.index)
        return out.sort_values("Combined_Z", ascending=False)

    def apply_sentiment_filter(
        self,
        signals: pd.DataFrame,
        earnings_blackout: Optional[pd.Series] = None,
    ) -> pd.DataFrame:
        """Drop names flagged Exclude or in earnings blackout."""
        keep = ~signals.get("Exclude", pd.Series(False, index=signals.index)).fillna(False)
        if earnings_blackout is not None:
            keep = keep & ~earnings_blackout.reindex(signals.index).fillna(False)
        return signals.loc[keep]


# Back-compat alias used by older imports
AdaptiveEnsemble = SignalCombiner
