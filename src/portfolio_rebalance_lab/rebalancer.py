"""Portfolio drift diagnostics and self-financing rebalance trade-plan generator."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class RebalancePlan:
    """Structured rebalance comparison table and aggregate turnover metrics."""

    total_value: float
    min_drift_threshold: float
    table: pd.DataFrame
    one_way_turnover: float
    net_cash_delta: float


def load_portfolio_book(book_path: str | Path) -> pd.DataFrame:
    """Load portfolio holdings from a JSON book file containing a ``positions`` list."""
    path = Path(book_path)
    payload = json.loads(path.read_text(encoding="utf-8"))
    positions = payload.get("positions", [])
    if not positions:
        raise ValueError(f"No positions found in {path}")
    df = pd.DataFrame(positions)
    if "code" not in df.columns or "market_val" not in df.columns:
        raise ValueError("Each position must include 'code' and 'market_val'.")
    df["market_val"] = df["market_val"].astype(float)
    return df


def build_rebalance_plan(
    positions: pd.DataFrame,
    target_weights: pd.Series,
    min_drift_threshold: float = 0.01,
) -> RebalancePlan:
    """Generate a self-financing rebalance plan comparing current vs target weights."""
    if min_drift_threshold < 0.0:
        raise ValueError("min_drift_threshold must be >= 0.")

    tickers = [t for t in target_weights.index if t in set(positions["code"])]
    if len(tickers) < 2:
        raise ValueError("At least 2 tickers must overlap between positions and target_weights.")

    pos_indexed = positions.set_index("code").loc[tickers]
    current_vals = pos_indexed["market_val"].astype(float)
    total_val = float(current_vals.sum())
    if total_val <= 0.0:
        raise ValueError("Total portfolio value must be strictly positive.")

    targets = target_weights.loc[tickers].astype(float)
    targets = targets / float(targets.sum())

    current_weights = current_vals / total_val
    drift = targets - current_weights
    raw_delta = drift * total_val

    actions = np.where(
        drift > min_drift_threshold,
        "BUY",
        np.where(drift < -min_drift_threshold, "SELL", "HOLD"),
    )

    table = pd.DataFrame(
        {
            "Current_Value": current_vals,
            "Current_Weight": current_weights,
            "Target_Weight": targets,
            "Drift": drift,
            "Target_Value": targets * total_val,
            "Rebalance_Delta": raw_delta,
            "Action": actions,
        },
        index=tickers,
    )
    one_way_turnover = float(0.5 * np.sum(np.abs(drift)))
    net_cash_delta = float(np.sum(raw_delta))

    return RebalancePlan(
        total_value=total_val,
        min_drift_threshold=min_drift_threshold,
        table=table,
        one_way_turnover=one_way_turnover,
        net_cash_delta=net_cash_delta,
    )
