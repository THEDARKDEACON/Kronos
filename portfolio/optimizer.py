"""
Long-only (default) / long-short portfolio construction with consistent units.

No post-hoc rescaling of weights. Solver fallback OSQP → CLARABEL → ECOS.
On total failure, return previous weights (or empty).
"""

from __future__ import annotations

from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

from kronos_logging import get_logger
from portfolio.constraints import PortfolioConstraints

logger = get_logger("portfolio.optimizer")


def _horizon_scale(horizon_days: int) -> float:
    """Scale annual cov to horizon (approx trading days / 252)."""
    return max(horizon_days, 1) / 252.0


def _build_returns_matrix(
    ohlcv_dict: Dict[str, pd.DataFrame],
    tickers: List[str],
    min_coverage: float = 0.9,
) -> Tuple[pd.DataFrame, List[str]]:
    series = {}
    for t in tickers:
        if t not in ohlcv_dict:
            continue
        df = ohlcv_dict[t]
        if "timestamps" not in df.columns or "close" not in df.columns:
            continue
        s = df.sort_values("timestamps").set_index("timestamps")["close"].astype(float)
        series[t] = s.pct_change()
    if not series:
        return pd.DataFrame(), []
    prices = pd.DataFrame(series)
    # Require 90% non-null per column
    cov_ok = []
    for col in prices.columns:
        if prices[col].notna().mean() >= min_coverage:
            cov_ok.append(col)
    ret = prices[cov_ok].dropna(how="all")
    # Pairwise: fill remaining with 0 for alignment of recent window
    ret = ret.tail(252).fillna(0.0)
    return ret, cov_ok


def _shrunk_covariance(returns: pd.DataFrame) -> pd.DataFrame:
    if returns.empty or returns.shape[1] < 2:
        n = max(returns.shape[1], 1)
        return pd.DataFrame(np.eye(n) * 0.04, index=returns.columns, columns=returns.columns)
    try:
        from sklearn.covariance import LedoitWolf
        lw = LedoitWolf().fit(returns.values)
        cov = pd.DataFrame(lw.covariance_, index=returns.columns, columns=returns.columns)
    except Exception:
        cov = returns.cov()
    # Annualize
    return cov * 252.0


def _betas(returns: pd.DataFrame, market_col: Optional[str] = None) -> pd.Series:
    """Estimate beta vs equal-weight market proxy if SPY not in matrix."""
    if returns.empty:
        return pd.Series(dtype=float)
    if market_col and market_col in returns.columns:
        mkt = returns[market_col]
    else:
        mkt = returns.mean(axis=1)
    betas = {}
    var_m = float(mkt.var()) + 1e-12
    for col in returns.columns:
        betas[col] = float(returns[col].cov(mkt) / var_m)
    return pd.Series(betas)


def _solve_cvxpy(objective, constraints, w):
    import cvxpy as cp
    prob = cp.Problem(objective, constraints)
    for solver in (cp.OSQP, getattr(cp, "CLARABEL", None), cp.ECOS):
        if solver is None:
            continue
        try:
            prob.solve(solver=solver, warm_start=True, verbose=False)
            if w.value is not None:
                return w.value, solver
        except Exception as exc:
            logger.warning("Solver %s failed: %s", solver, exc)
    return None, None


def construct_portfolio(
    signals_df: pd.DataFrame,
    fundamentals_df: pd.DataFrame,
    ohlcv_dict: Dict[str, pd.DataFrame],
    prev_weights: Optional[Dict[str, float]] = None,
    constraints: Optional[PortfolioConstraints] = None,
    exposure_multiplier: float = 1.0,
    gross_target: Optional[float] = None,
    beta_target: Optional[float] = None,
    # Legacy kwargs kept for call-site compatibility
    risk_aversion: float = 1.0,
    l2_penalty: float = 0.5,
    use_kelly_criterion: bool = False,
    kelly_fraction: float = 0.25,
    transaction_cost: float = 0.0005,
    **_kwargs,
) -> pd.DataFrame:
    """
    Construct portfolio weights.

    Default mode: long_only with vol target, beta band, sector/name caps.
    Confidence column scales alpha when present.
    """
    if signals_df.empty or not ohlcv_dict:
        return pd.DataFrame()

    cons = constraints or PortfolioConstraints.from_config()
    if risk_aversion != 1.0:
        cons.risk_aversion = risk_aversion
    if l2_penalty != 0.5:
        cons.l2_penalty = l2_penalty
    cons.transaction_cost = transaction_cost
    if kelly_fraction != 0.25:
        cons.kelly_fraction_cap = kelly_fraction

    mode = cons.mode
    g_target = (gross_target if gross_target is not None else cons.gross_target) * exposure_multiplier
    # Kelly as gross ceiling only
    g_target = min(g_target, max(cons.kelly_fraction_cap * 4.0, g_target))  # soft; primary is overlay
    b_target = beta_target if beta_target is not None else cons.beta_target

    # Candidate selection
    score_col = "Score" if "Score" in signals_df.columns else "Predicted_Return"
    ranked = signals_df.sort_values(by=score_col, ascending=False)
    if "Exclude" in ranked.columns:
        ranked = ranked[~ranked["Exclude"].fillna(False)]

    if mode == "long_only":
        candidates = ranked.head(cons.top_k).index.tolist()
    else:
        # Long/short: top_k longs + bottom_k shorts
        top = ranked.head(cons.top_k).index.tolist()
        bottom = ranked.tail(cons.top_k).index.tolist()
        candidates = list(dict.fromkeys(top + bottom))

    returns, valid = _build_returns_matrix(ohlcv_dict, candidates)
    if not valid:
        logger.warning("No valid returns for candidates")
        return _prev_as_df(prev_weights, fundamentals_df, signals_df)

    valid_tickers = [t for t in candidates if t in valid]
    if len(valid_tickers) < 2:
        return _prev_as_df(prev_weights, fundamentals_df, signals_df)

    returns = returns[valid_tickers]
    cov_annual = _shrunk_covariance(returns)
    h_scale = _horizon_scale(cons.horizon_days)
    cov_h = cov_annual.values * h_scale

    # Alpha: Grinold alpha ≈ IC * vol * z; use Predicted_Return if present else Score*vol
    vols = np.sqrt(np.diag(cov_annual.values) + 1e-12)
    alphas = []
    confidences = []
    for t in valid_tickers:
        row = signals_df.loc[t] if t in signals_df.index else None
        if row is not None and "Predicted_Return" in signals_df.columns:
            a = float(row["Predicted_Return"])
        elif row is not None and "Combined_Z" in signals_df.columns:
            a = float(row["Combined_Z"]) * vols[valid_tickers.index(t)] * 0.05
        else:
            a = float(row[score_col]) * 0.01 if row is not None else 0.0
        conf = float(row["Confidence"]) if row is not None and "Confidence" in signals_df.columns else 1.0
        alphas.append(a * max(conf, 0.1))
        confidences.append(conf)
    mu = np.array(alphas)

    betas = _betas(returns).reindex(valid_tickers).fillna(1.0).values

    # Per-name caps: min(max_name, vol_cap, liquidity_cap)
    n = len(valid_tickers)
    bounds = []
    for i, t in enumerate(valid_tickers):
        vol = float(np.sqrt(cov_annual.values[i, i] + 1e-12))
        vol_cap = min(cons.max_name_weight, 0.01 / max(vol, 0.01))
        liq_cap = cons.max_name_weight
        if t in ohlcv_dict:
            df = ohlcv_dict[t]
            if "volume" in df.columns and "close" in df.columns and len(df) >= 20:
                avg_vol = float(df["volume"].tail(20).mean())
                avg_px = float(df["close"].tail(20).mean())
                if avg_vol < cons.min_avg_volume:
                    bounds.append((0.0, 0.0))
                    continue
                liq_cap = (cons.max_position_by_volume * avg_vol * avg_px) / cons.portfolio_aum
        cap = min(cons.max_name_weight, vol_cap, liq_cap)
        if mode == "long_only":
            bounds.append((0.0, cap))
        else:
            bounds.append((-cap, cap))

    # Sector map
    sector_map: Dict[str, List[int]] = {}
    for i, t in enumerate(valid_tickers):
        sector = (
            fundamentals_df.loc[t, "Sector"]
            if fundamentals_df is not None and t in fundamentals_df.index and "Sector" in fundamentals_df.columns
            else "Unknown"
        )
        sector_map.setdefault(str(sector), []).append(i)

    import cvxpy as cp

    w = cp.Variable(n)
    port_return = mu @ w
    port_var = cp.quad_form(w, cp.psd_wrap(cov_h))
    l2 = cons.l2_penalty * cp.sum_squares(w)

    prev_w = np.array([float((prev_weights or {}).get(t, 0.0)) for t in valid_tickers])
    turnover = cp.sum(cp.abs(w - prev_w))
    turnover_pen = cons.transaction_cost * turnover

    objective = cp.Maximize(port_return - cons.risk_aversion * port_var - l2 - turnover_pen)

    vol_target_h = cons.vol_target_annual * np.sqrt(h_scale)

    def _build_constraints(relax_turnover: bool = False, relax_beta: bool = False):
        cons_list = []
        if mode == "long_only":
            cons_list.append(cp.sum(w) <= g_target)
            cons_list.append(cp.sum(w) >= min(0.05, g_target * 0.2))  # stay invested unless overlay flats
            if g_target <= 1e-6:
                # Flat book
                cons_list.append(cp.sum(cp.abs(w)) <= 1e-6)
        else:
            cons_list.append(betas @ w <= b_target + cons.beta_band)  # soft; also lower
            cons_list.append(betas @ w >= b_target - cons.beta_band)
            cons_list.append(cp.sum(cp.abs(w)) <= g_target)
            cons_list.append(cp.sum(w) == 0)  # dollar neutral secondary

        for i, (lo, hi) in enumerate(bounds):
            cons_list.append(w[i] >= lo)
            cons_list.append(w[i] <= hi)

        for sector, idxs in sector_map.items():
            cons_list.append(cp.sum([cp.abs(w[i]) for i in idxs]) <= cons.max_sector_weight)

        # Ex-ante vol
        cons_list.append(port_var <= (vol_target_h ** 2) * max(g_target, 0.1))

        if mode == "long_only" and not relax_beta:
            cons_list.append(betas @ w <= b_target + cons.beta_band)
            cons_list.append(betas @ w >= max(0.0, b_target - cons.beta_band) * cp.sum(w))

        if not relax_turnover and prev_weights:
            cons_list.append(turnover <= cons.turnover_budget)

        return cons_list

    raw = None
    used_solver = None
    for relax_t, relax_b in ((False, False), (True, False), (True, True)):
        constraints = _build_constraints(relax_turnover=relax_t, relax_beta=relax_b)
        raw, used_solver = _solve_cvxpy(objective, constraints, w)
        if raw is not None:
            if relax_t or relax_b:
                logger.warning("Solved with relaxations turnover=%s beta=%s", relax_t, relax_b)
            break

    if raw is None:
        logger.error("Optimization failed — keeping previous weights")
        return _prev_as_df(prev_weights, fundamentals_df, signals_df)

    logger.info("CVXPY solved with %s; n=%d gross_target=%.2f", used_solver, n, g_target)

    final_weights = {}
    for i, t in enumerate(valid_tickers):
        if abs(raw[i]) > 0.001:
            final_weights[t] = float(raw[i])

    if not final_weights:
        return _prev_as_df(prev_weights, fundamentals_df, signals_df)

    rows = []
    for t, wt in final_weights.items():
        rows.append({
            "Ticker": t,
            "Sector": (
                fundamentals_df.loc[t, "Sector"]
                if fundamentals_df is not None and t in fundamentals_df.index and "Sector" in fundamentals_df.columns
                else "Unknown"
            ),
            "Weight": wt,
            "Position": "LONG" if wt > 0 else "SHORT",
            "Predicted_Return": float(signals_df.loc[t, "Predicted_Return"]) if t in signals_df.index and "Predicted_Return" in signals_df.columns else 0.0,
        })
    return pd.DataFrame(rows).set_index("Ticker").sort_values(by="Weight", ascending=False)


def _prev_as_df(prev_weights, fundamentals_df, signals_df) -> pd.DataFrame:
    if not prev_weights:
        return pd.DataFrame()
    rows = []
    for t, wt in prev_weights.items():
        if abs(wt) < 0.001:
            continue
        rows.append({
            "Ticker": t,
            "Sector": (
                fundamentals_df.loc[t, "Sector"]
                if fundamentals_df is not None and t in fundamentals_df.index and "Sector" in fundamentals_df.columns
                else "Unknown"
            ),
            "Weight": float(wt),
            "Position": "LONG" if wt > 0 else "SHORT",
            "Predicted_Return": float(signals_df.loc[t, "Predicted_Return"]) if signals_df is not None and t in signals_df.index and "Predicted_Return" in signals_df.columns else 0.0,
        })
    if not rows:
        return pd.DataFrame()
    return pd.DataFrame(rows).set_index("Ticker").sort_values(by="Weight", ascending=False)
