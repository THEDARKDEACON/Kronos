"""Portfolio constraint helpers."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional


@dataclass
class PortfolioConstraints:
    mode: str = "long_only"  # long_only | long_short
    gross_target: float = 1.0
    vol_target_annual: float = 0.12
    max_name_weight: float = 0.05
    max_sector_weight: float = 0.25
    beta_target: float = 1.0
    beta_band: float = 0.1
    top_k: int = 40
    turnover_budget: float = 0.40
    transaction_cost: float = 0.0005
    portfolio_aum: float = 1_000_000.0
    min_avg_volume: float = 1_000_000.0
    max_position_by_volume: float = 0.02
    horizon_days: int = 5
    risk_aversion: float = 1.0
    l2_penalty: float = 0.1
    kelly_fraction_cap: float = 0.25

    @classmethod
    def from_config(cls, overrides: Optional[Dict] = None) -> "PortfolioConstraints":
        try:
            from config.loader import load_strategy_config
            cfg = load_strategy_config()
            p = cfg.get("portfolio", {})
            h = int(cfg.get("signal_horizon_days", 5))
        except Exception:
            p, h = {}, 5
        kwargs = dict(
            mode=p.get("mode", "long_only"),
            vol_target_annual=float(p.get("vol_target_annual", 0.12)),
            max_name_weight=float(p.get("max_name_weight", 0.05)),
            max_sector_weight=float(p.get("max_sector_weight", 0.25)),
            beta_target=float(p.get("beta_target", 1.0)),
            beta_band=float(p.get("beta_band", 0.1)),
            top_k=int(p.get("top_k", 40)),
            turnover_budget=float(p.get("turnover_budget", 0.40)),
            transaction_cost=float(p.get("transaction_cost", 0.0005)),
            portfolio_aum=float(p.get("portfolio_aum", 1_000_000)),
            kelly_fraction_cap=float(p.get("kelly_fraction_cap", 0.25)),
            risk_aversion=float(p.get("risk_aversion", 1.0)),
            l2_penalty=float(p.get("l2_penalty", 0.1)),
            horizon_days=h,
        )
        if overrides:
            kwargs.update(overrides)
        return cls(**kwargs)
