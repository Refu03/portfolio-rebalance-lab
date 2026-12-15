"""Portfolio Allocation, Risk-Parity & Rebalance Diagnostics Library.

Educational and quantitative research software only — not financial or investment advice.
"""

from .config import CORE_TICKERS, BrokerGatewayConfig, load_gateway_config
from .optimizer import (
    AllocationResult,
    calculate_inverse_vol_weights,
    calculate_min_variance_weights,
    generate_synthetic_etf_returns,
)
from .rebalancer import (
    RebalancePlan,
    build_rebalance_plan,
    load_portfolio_book,
)

__all__ = [
    "AllocationResult",
    "BrokerGatewayConfig",
    "CORE_TICKERS",
    "RebalancePlan",
    "build_rebalance_plan",
    "calculate_inverse_vol_weights",
    "calculate_min_variance_weights",
    "generate_synthetic_etf_returns",
    "load_gateway_config",
    "load_portfolio_book",
]
