"""Load strategy.yaml with env overrides."""

from __future__ import annotations

import os
from functools import lru_cache
from pathlib import Path
from typing import Any, Dict

try:
    import yaml
except ImportError:  # pragma: no cover
    yaml = None

_CONFIG_PATH = Path(__file__).resolve().parent / "strategy.yaml"


@lru_cache(maxsize=1)
def load_strategy_config(path: str | None = None) -> Dict[str, Any]:
    cfg_path = Path(path) if path else _CONFIG_PATH
    if yaml is None:
        # Minimal fallback without PyYAML
        return {
            "signal_horizon_days": int(os.getenv("SIGNAL_HORIZON_DAYS", "5")),
            "kronos_train_cutoff": os.getenv("KRONOS_TRAIN_CUTOFF", "2024-06-01"),
            "model_size": os.getenv("MODEL_SIZE", "small"),
            "lookback_days": int(os.getenv("LOOKBACK_DAYS", "400")),
            "sample_count": int(os.getenv("KRONOS_SAMPLE_COUNT", "10")),
            "ensemble": {
                "kronos_weight": 0.7,
                "sentiment_weight": 0.3,
                "min_ic_observations": 12,
                "shrink_prior_n": 26,
                "finbert_mode": os.getenv("FINBERT_MODE", "filter"),
            },
            "portfolio": {
                "mode": os.getenv("PORTFOLIO_MODE", "long_only"),
                "vol_target_annual": 0.12,
                "max_name_weight": 0.05,
                "max_sector_weight": 0.25,
                "beta_target": 1.0,
                "beta_band": 0.1,
                "top_k": 40,
                "turnover_budget": 0.40,
                "transaction_cost": 0.0005,
                "kelly_fraction_cap": 0.25,
                "portfolio_aum": float(os.getenv("PORTFOLIO_AUM", "1000000")),
            },
            "macro_overlay": {
                "risk_on_gross": 1.0,
                "recovery_gross": 0.9,
                "risk_off_gross": 0.6,
                "recession_gross": 0.4,
            },
            "drawdown_ladder": [
                {"threshold": 0.10, "gross_multiplier": 0.5},
                {"threshold": 0.15, "gross_multiplier": 0.0, "require_manual_reset": True},
            ],
            "rebalance": {
                "frequency": os.getenv("REBALANCE_FREQUENCY", "weekly"),
                "time_et": os.getenv("REBALANCE_TIME", "15:45"),
                "timezone": "America/New_York",
            },
        }

    with open(cfg_path) as f:
        cfg = yaml.safe_load(f) or {}

    # Env overrides for common knobs
    if os.getenv("SIGNAL_HORIZON_DAYS"):
        cfg["signal_horizon_days"] = int(os.environ["SIGNAL_HORIZON_DAYS"])
    if os.getenv("KRONOS_TRAIN_CUTOFF"):
        cfg["kronos_train_cutoff"] = os.environ["KRONOS_TRAIN_CUTOFF"]
    if os.getenv("MODEL_SIZE"):
        cfg["model_size"] = os.environ["MODEL_SIZE"]
    if os.getenv("KRONOS_SAMPLE_COUNT"):
        cfg["sample_count"] = int(os.environ["KRONOS_SAMPLE_COUNT"])
    if os.getenv("PORTFOLIO_MODE"):
        cfg.setdefault("portfolio", {})["mode"] = os.environ["PORTFOLIO_MODE"]
    if os.getenv("FINBERT_MODE"):
        cfg.setdefault("ensemble", {})["finbert_mode"] = os.environ["FINBERT_MODE"]
    if os.getenv("PORTFOLIO_AUM"):
        cfg.setdefault("portfolio", {})["portfolio_aum"] = float(os.environ["PORTFOLIO_AUM"])
    return cfg


def clear_config_cache() -> None:
    load_strategy_config.cache_clear()
