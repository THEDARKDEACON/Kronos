"""
Macro risk overlay — maps regime to gross exposure and beta target.

Macro is NOT a cross-sectional alpha; it only scales risk.
Timing IC: overlay gross vs next-period SPY return (recorded separately).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Optional, Tuple

from kronos_logging import get_logger

logger = get_logger("macro_overlay")

try:
    from signals.macro_regime import MacroRegime, MacroRegimeDetector, RegimeState
except ImportError:  # pragma: no cover
    MacroRegime = None
    MacroRegimeDetector = None
    RegimeState = None


@dataclass
class OverlayTargets:
    gross_target: float
    beta_target: float
    primary_regime: str
    confidence: float


DEFAULT_GROSS = {
    "risk_on": 1.0,
    "recovery": 0.9,
    "growth": 1.0,
    "value": 1.0,
    "inflation": 0.8,
    "deflation": 0.9,
    "risk_off": 0.6,
    "recession": 0.4,
}


class MacroRiskOverlay:
    def __init__(self, gross_map: Optional[Dict[str, float]] = None, beta_target: float = 1.0):
        try:
            from config.loader import load_strategy_config
            cfg = load_strategy_config().get("macro_overlay", {})
            self.gross_map = gross_map or {
                "risk_on": float(cfg.get("risk_on_gross", 1.0)),
                "recovery": float(cfg.get("recovery_gross", 0.9)),
                "risk_off": float(cfg.get("risk_off_gross", 0.6)),
                "recession": float(cfg.get("recession_gross", 0.4)),
                "growth": 1.0,
                "value": 1.0,
                "inflation": 0.8,
                "deflation": 0.9,
            }
            self.default_beta = float(
                load_strategy_config().get("portfolio", {}).get("beta_target", beta_target)
            )
        except Exception:
            self.gross_map = gross_map or DEFAULT_GROSS.copy()
            self.default_beta = beta_target
        self.detector = MacroRegimeDetector() if MacroRegimeDetector else None

    def targets_from_regime(
        self,
        regime_name: str,
        confidence: float = 1.0,
        secondary: Optional[str] = None,
    ) -> OverlayTargets:
        key = regime_name.lower() if regime_name else "recovery"
        gross = self.gross_map.get(key, 0.9)
        # Secondary recession/risk_off further reduces
        if secondary:
            sec = secondary.lower()
            if sec in ("recession", "risk_off"):
                gross = min(gross, self.gross_map.get(sec, gross))

        beta = self.default_beta
        if key in ("risk_off", "recession"):
            beta = min(beta, 0.6)
        elif key == "risk_on":
            beta = self.default_beta

        # Blend toward neutral when confidence is low
        gross = confidence * gross + (1 - confidence) * 0.9
        return OverlayTargets(
            gross_target=float(gross),
            beta_target=float(beta),
            primary_regime=key,
            confidence=float(confidence),
        )

    def get_targets(self, as_of_date: Optional[str] = None) -> OverlayTargets:
        if self.detector is None:
            return OverlayTargets(0.9, self.default_beta, "recovery", 0.0)
        state = self.detector.get_current_regime(as_of_date=as_of_date)
        primary = state.primary_regime.value if hasattr(state.primary_regime, "value") else str(state.primary_regime)
        secondary = None
        if state.secondary_regime is not None:
            secondary = (
                state.secondary_regime.value
                if hasattr(state.secondary_regime, "value")
                else str(state.secondary_regime)
            )
        targets = self.targets_from_regime(primary, state.confidence, secondary)
        logger.info(
            "Macro overlay: regime=%s gross=%.2f beta=%.2f",
            targets.primary_regime, targets.gross_target, targets.beta_target,
        )
        return targets

    def apply_drawdown_ladder(
        self,
        gross_target: float,
        current_drawdown: float,
        ladder: Optional[list] = None,
    ) -> Tuple[float, bool]:
        """
        Apply drawdown ladder. Returns (adjusted_gross, require_manual_reset).
        """
        if ladder is None:
            try:
                from config.loader import load_strategy_config
                ladder = load_strategy_config().get("drawdown_ladder", [])
            except Exception:
                ladder = [
                    {"threshold": 0.10, "gross_multiplier": 0.5},
                    {"threshold": 0.15, "gross_multiplier": 0.0, "require_manual_reset": True},
                ]
        require_reset = False
        mult = 1.0
        for step in sorted(ladder, key=lambda x: x["threshold"]):
            if current_drawdown >= float(step["threshold"]):
                mult = float(step["gross_multiplier"])
                require_reset = bool(step.get("require_manual_reset", False))
        return gross_target * mult, require_reset
