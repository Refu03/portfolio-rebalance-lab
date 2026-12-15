"""Environment-driven broker gateway configuration (defaults safely to SIMULATE)."""

from __future__ import annotations

import os
from dataclasses import dataclass

CORE_TICKERS: tuple[str, ...] = (
    "US.SPY",   # Broad US Equities
    "US.GLD",   # Gold / Inflation Hedge
    "US.MCHI",  # China Broad Equities
    "US.CQQQ",  # China Technology
    "US.SMH",   # Semiconductors (VanEck)
    "US.SOXX",  # Semiconductors (iShares)
)


@dataclass(frozen=True)
class BrokerGatewayConfig:
    """Optional local OpenD gateway settings loaded strictly from environment variables."""

    host: str
    port: int
    security_firm: str
    acc_id: int
    trd_env: str


def load_gateway_config() -> BrokerGatewayConfig:
    """Read gateway configuration from environment with safe non-live defaults."""
    return BrokerGatewayConfig(
        host=os.getenv("MOOMOO_OPEND_HOST", "127.0.0.1"),
        port=int(os.getenv("MOOMOO_OPEND_PORT", "11111")),
        security_firm=os.getenv("MOOMOO_SECURITY_FIRM", "FUTUMY"),
        acc_id=int(os.getenv("MOOMOO_ACC_ID", "0")),
        trd_env=os.getenv("MOOMOO_TRD_ENV", "SIMULATE"),
    )
