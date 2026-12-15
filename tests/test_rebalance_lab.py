"""Unit and mathematical invariant tests for portfolio_rebalance_lab."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from portfolio_rebalance_lab.config import CORE_TICKERS, load_gateway_config
from portfolio_rebalance_lab.optimizer import (
    calculate_inverse_vol_weights,
    calculate_min_variance_weights,
    generate_synthetic_etf_returns,
)
from portfolio_rebalance_lab.rebalancer import build_rebalance_plan, load_portfolio_book

SAMPLE_BOOK = Path(__file__).resolve().parents[1] / "data" / "sample_book.example.json"


def test_inverse_volatility_weights_conserve_unity_and_penalize_high_vol() -> None:
    returns = generate_synthetic_etf_returns(CORE_TICKERS, n_days=600, seed=42)
    res = calculate_inverse_vol_weights(returns)

    weights = res.summary["Target_Weight"].to_numpy()
    vols = res.summary["Annualized_Vol"].to_numpy()
    risk_contrib = res.summary["Risk_Contribution"].to_numpy()

    assert np.isclose(np.sum(weights), 1.0, atol=1e-12)
    assert np.all(weights > 0.0)
    assert np.isclose(np.sum(risk_contrib), 1.0, atol=1e-10)
    # Lowest-volatility asset must receive strictly higher weight than highest-volatility asset
    assert weights[int(np.argmin(vols))] > weights[int(np.argmax(vols))]


def test_min_variance_beats_equal_weight_and_respects_weight_cap() -> None:
    returns = generate_synthetic_etf_returns(CORE_TICKERS, n_days=600, seed=7)
    cap = 0.40
    mv = calculate_min_variance_weights(returns, max_weight=cap)

    weights = mv.summary["Target_Weight"].to_numpy()
    assert np.isclose(np.sum(weights), 1.0, atol=1e-9)
    assert np.all(weights >= -1e-9)
    assert np.all(weights <= cap + 1e-6)

    cov_ann = returns.cov().to_numpy() * 252.0
    ew = np.full(len(CORE_TICKERS), 1.0 / len(CORE_TICKERS))
    ew_vol = float(np.sqrt(ew @ cov_ann @ ew))
    assert mv.portfolio_vol_annualized < ew_vol


def test_rebalance_plan_is_self_financing_and_respects_drift_threshold() -> None:
    book = load_portfolio_book(SAMPLE_BOOK)
    returns = generate_synthetic_etf_returns(book["code"].tolist(), n_days=500, seed=42)
    inv_vol = calculate_inverse_vol_weights(returns)

    plan = build_rebalance_plan(book, inv_vol.summary["Target_Weight"], min_drift_threshold=0.02)
    assert np.isclose(plan.total_value, 100_000.0)
    assert abs(plan.net_cash_delta) < 1e-6
    assert 0.0 <= plan.one_way_turnover <= 1.0

    for _, row in plan.table.iterrows():
        if abs(row["Drift"]) <= 0.02:
            assert row["Action"] == "HOLD"
        elif row["Drift"] > 0.02:
            assert row["Action"] == "BUY"
        else:
            assert row["Action"] == "SELL"


def test_gateway_config_defaults_safely_to_simulate(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("MOOMOO_ACC_ID", raising=False)
    monkeypatch.delenv("MOOMOO_TRD_ENV", raising=False)
    cfg = load_gateway_config()
    assert cfg.acc_id == 0
    assert cfg.trd_env == "SIMULATE"
