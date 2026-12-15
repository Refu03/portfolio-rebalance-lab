"""Portfolio optimization engine: Inverse-Volatility (Risk-Parity) & Minimum-Variance.

Assumptions & Limitations
-------------------------
- Assumes daily returns are clean, aligned, and free of survivorship or look-ahead bias.
- Historical volatility and covariance are backward-looking sample estimates.
- Educational/research portfolio analytics only — not investment advice.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy.optimize import minimize


@dataclass(frozen=True)
class AllocationResult:
    """Target portfolio weights, per-asset risk diagnostics, and correlation matrix."""

    method: str
    summary: pd.DataFrame
    correlation: pd.DataFrame
    portfolio_vol_annualized: float


def generate_synthetic_etf_returns(
    tickers: Sequence[str],
    n_days: int = 756,
    seed: int = 42,
) -> pd.DataFrame:
    """Generate correlated deterministic synthetic daily returns for offline reproducible demos."""
    if len(tickers) < 2:
        raise ValueError("Provide at least 2 tickers.")
    if n_days < 30:
        raise ValueError("n_days must be >= 30.")

    rng = np.random.default_rng(seed)
    k = len(tickers)
    # Realistic heterogeneous annualized volatilities (12% to 34%)
    ann_vols = np.linspace(0.14, 0.32, k)
    daily_vols = ann_vols / np.sqrt(252.0)

    # Positive-definite correlation structure (higher block correlation among later tech tickers)
    corr = np.full((k, k), 0.35, dtype=np.float64)
    np.fill_diagonal(corr, 1.0)
    if k >= 2:
        # Lower correlation for defensive/gold slot (index 1)
        corr[1, :] = 0.10
        corr[:, 1] = 0.10
        corr[1, 1] = 1.0
    if k >= 6:
        corr[4, 5] = corr[5, 4] = 0.88  # Semiconductor ETF pair

    cov = np.outer(daily_vols, daily_vols) * corr
    mean_daily = np.full(k, 0.07 / 252.0, dtype=np.float64)
    draws = rng.multivariate_normal(mean=mean_daily, cov=cov, size=n_days)
    dates = pd.bdate_range("2024-01-02", periods=n_days)
    return pd.DataFrame(draws, index=dates, columns=list(tickers))


def _asset_risk_table(returns: pd.DataFrame, weights: np.ndarray, periods: int) -> pd.DataFrame:
    ann_vol = returns.std(ddof=1) * np.sqrt(periods)
    cum = (1.0 + returns).cumprod()
    peak = cum.cummax()
    max_dd = ((cum - peak) / peak).min()

    cov_ann = returns.cov().to_numpy(dtype=np.float64) * periods
    port_var = float(weights @ cov_ann @ weights)
    port_vol = float(np.sqrt(max(port_var, 1e-16)))
    marginal_risk = (cov_ann @ weights) / port_vol
    risk_contrib = weights * marginal_risk / port_vol

    return pd.DataFrame(
        {
            "Annualized_Vol": ann_vol.to_numpy(dtype=np.float64),
            "Max_Drawdown": max_dd.to_numpy(dtype=np.float64),
            "Target_Weight": weights,
            "Risk_Contribution": risk_contrib,
        },
        index=returns.columns,
    )


def calculate_inverse_vol_weights(
    returns: pd.DataFrame,
    periods_per_year: int = 252,
) -> AllocationResult:
    """Compute naive inverse-volatility weights w_i = (1/sigma_i) / sum_j(1/sigma_j)."""
    if returns.empty or returns.shape[1] < 2:
        raise ValueError("returns DataFrame must have at least 2 asset columns.")
    ann_vol = returns.std(ddof=1) * np.sqrt(periods_per_year)
    if (ann_vol <= 0.0).any() or not np.all(np.isfinite(ann_vol)):
        raise ValueError("All assets must have strictly positive finite volatility.")

    inv_vol = 1.0 / ann_vol.to_numpy(dtype=np.float64)
    weights = inv_vol / np.sum(inv_vol)

    summary = _asset_risk_table(returns, weights, periods_per_year)
    cov_ann = returns.cov().to_numpy(dtype=np.float64) * periods_per_year
    port_vol = float(np.sqrt(weights @ cov_ann @ weights))
    return AllocationResult(
        method="inverse_volatility",
        summary=summary,
        correlation=returns.corr(),
        portfolio_vol_annualized=port_vol,
    )


def calculate_min_variance_weights(
    returns: pd.DataFrame,
    periods_per_year: int = 252,
    max_weight: float = 0.45,
) -> AllocationResult:
    """Compute long-only, capped minimum-variance weights via SLSQP."""
    if returns.empty or returns.shape[1] < 2:
        raise ValueError("returns DataFrame must have at least 2 asset columns.")
    n_assets = returns.shape[1]
    if max_weight * n_assets < 1.0 - 1e-9:
        raise ValueError("max_weight * n_assets must be >= 1.0 for a feasible long-only portfolio.")

    cov_ann = returns.cov().to_numpy(dtype=np.float64) * periods_per_year
    x0 = np.full(n_assets, 1.0 / n_assets, dtype=np.float64)
    bounds = [(0.0, max_weight) for _ in range(n_assets)]
    constraints = [{"type": "eq", "fun": lambda w: float(np.sum(w) - 1.0)}]

    res = minimize(
        lambda w: float(w @ cov_ann @ w),
        x0=x0,
        method="SLSQP",
        bounds=bounds,
        constraints=constraints,
        options={"ftol": 1e-12, "maxiter": 500},
    )
    if not res.success:
        raise RuntimeError(f"Minimum-variance optimization failed: {res.message}")

    weights = np.clip(res.x, 0.0, max_weight)
    weights = weights / np.sum(weights)
    summary = _asset_risk_table(returns, weights, periods_per_year)
    port_vol = float(np.sqrt(weights @ cov_ann @ weights))
    return AllocationResult(
        method="minimum_variance",
        summary=summary,
        correlation=returns.corr(),
        portfolio_vol_annualized=port_vol,
    )
