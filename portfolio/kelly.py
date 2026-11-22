"""Kelly criterion helpers — reporting / gross ceiling, not the optimizer objective."""

from __future__ import annotations

from typing import Optional

import numpy as np
import pandas as pd


def fractional_kelly_gross_cap(
    expected_excess: float,
    variance: float,
    fraction: float = 0.25,
    max_gross: float = 1.0,
) -> float:
    """
    Simple Kelly f* = mu / sigma^2, then multiply by fraction and cap.
    """
    if variance <= 0:
        return max_gross * fraction
    f_star = expected_excess / variance
    return float(np.clip(f_star * fraction, 0.0, max_gross))


def kelly_report(weights: pd.Series, mu: pd.Series, cov: pd.DataFrame) -> dict:
    w = weights.reindex(mu.index).fillna(0.0).values
    m = mu.values
    port_mu = float(w @ m)
    port_var = float(w @ cov.reindex(index=mu.index, columns=mu.index).fillna(0).values @ w)
    f_full = port_mu / port_var if port_var > 0 else 0.0
    return {
        "port_mu": port_mu,
        "port_var": port_var,
        "kelly_full": f_full,
        "kelly_quarter": f_full * 0.25,
    }
