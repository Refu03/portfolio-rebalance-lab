"""Offline reproducible rebalance demo & chart generator using synthetic data."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from portfolio_rebalance_lab.optimizer import (
    calculate_inverse_vol_weights,
    calculate_min_variance_weights,
    generate_synthetic_etf_returns,
)
from portfolio_rebalance_lab.rebalancer import build_rebalance_plan, load_portfolio_book

ROOT = Path(__file__).resolve().parents[1]
SAMPLE_BOOK = ROOT / "data" / "sample_book.example.json"
FIGURE_PATH = ROOT / "docs" / "figures" / "rebalance_weights_and_risk.png"


def main() -> None:
    book = load_portfolio_book(SAMPLE_BOOK)
    tickers = book["code"].tolist()
    returns = generate_synthetic_etf_returns(tickers, n_days=756, seed=42)

    inv_vol = calculate_inverse_vol_weights(returns)
    min_var = calculate_min_variance_weights(returns, max_weight=0.40)
    plan = build_rebalance_plan(book, inv_vol.summary["Target_Weight"], min_drift_threshold=0.015)

    print("=== Synthetic Inverse-Volatility Rebalance Plan ===")
    print(plan.table.round(4).to_string())
    print(
        f"\nPortfolio Vol (Inv-Vol): {inv_vol.portfolio_vol_annualized:.2%} | "
        f"Portfolio Vol (Min-Var): {min_var.portfolio_vol_annualized:.2%} | "
        f"One-Way Turnover: {plan.one_way_turnover:.2%}"
    )

    FIGURE_PATH.parent.mkdir(parents=True, exist_ok=True)
    x = np.arange(len(tickers))
    width = 0.26

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.2, 4.6), dpi=150)

    ax1.bar(x - width, plan.table["Current_Weight"] * 100.0, width, label="Current (Synthetic)")
    ax1.bar(x, inv_vol.summary["Target_Weight"] * 100.0, width, label="Inverse-Vol Target")
    ax1.bar(x + width, min_var.summary["Target_Weight"] * 100.0, width, label="Min-Variance Target")
    ax1.set_xticks(x)
    ax1.set_xticklabels([t.replace("US.", "") for t in tickers])
    ax1.set_ylabel("Portfolio Weight (%)")
    ax1.set_title("Current vs. Target Allocation Weights")
    ax1.legend()
    ax1.grid(True, axis="y", alpha=0.3)

    ax2.bar(
        x - 0.18,
        inv_vol.summary["Risk_Contribution"] * 100.0,
        0.36,
        label=f"Inv-Vol Risk Share (σ={inv_vol.portfolio_vol_annualized:.1%})",
    )
    ax2.bar(
        x + 0.18,
        min_var.summary["Risk_Contribution"] * 100.0,
        0.36,
        label=f"Min-Var Risk Share (σ={min_var.portfolio_vol_annualized:.1%})",
    )
    ax2.set_xticks(x)
    ax2.set_xticklabels([t.replace("US.", "") for t in tickers])
    ax2.set_ylabel("Contribution to Portfolio Volatility (%)")
    ax2.set_title("Per-Asset Risk Contribution Comparison")
    ax2.legend()
    ax2.grid(True, axis="y", alpha=0.3)

    fig.text(
        0.01,
        0.01,
        "100% synthetic ETF returns (756 trading days, seed=42) & sample book ($100k notional). "
        "Educational model only — not investment advice.",
        fontsize=8,
    )
    fig.tight_layout(rect=(0, 0.05, 1, 1))
    fig.savefig(FIGURE_PATH)
    plt.close(fig)
    print(f"Generated: {FIGURE_PATH}")


if __name__ == "__main__":
    main()
