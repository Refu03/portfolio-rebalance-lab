# portfolio-rebalance-lab

[![CI](https://github.com/Refu03/portfolio-rebalance-lab/actions/workflows/ci.yml/badge.svg)](https://github.com/Refu03/portfolio-rebalance-lab/actions/workflows/ci.yml)
[![Python 3.11+](https://img.shields.io/badge/python-3.11%2B-3776AB?style=flat-square&logo=python&logoColor=white)](https://www.python.org/)
[![Ruff](https://img.shields.io/endpoint?url=https://raw.githubusercontent.com/astral-sh/ruff/main/assets/badge/v2.json)](https://github.com/astral-sh/ruff)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg?style=flat-square)](LICENSE)

A clean, tested Python library for **Inverse-Volatility (Risk-Parity) allocation, capped Minimum-Variance optimization, risk-contribution decomposition, and drift-aware portfolio rebalancing**.

Ships with a **100% synthetic sample portfolio book** (`data/sample_book.example.json`) and deterministic return generator so every workflow runs reproducibly offline with zero broker credentials.

> **Educational & Research Disclaimer:** All allocation models and sample rebalance plans are educational/research software only — they do **not** constitute financial or investment advice.

---

## Core Capabilities

| Module | Functionality | Mathematical Invariants Verified |
| :--- | :--- | :--- |
| [`optimizer.py`](src/portfolio_rebalance_lab/optimizer.py) | Inverse-Volatility weighting, capped long-only SLSQP Minimum-Variance optimization, correlation matrix, maximum drawdown, and Euler marginal risk-contribution share | $\sum w_i = 1$, $0 \le w_i \le w_{\max}$, $\sum RC_i = 1$, $\sigma_{\text{MinVar}} < \sigma_{\text{EW}}$ |
| [`rebalancer.py`](src/portfolio_rebalance_lab/rebalancer.py) | Drift diagnostics, self-financing rebalance trade plan (`BUY` / `SELL` / `HOLD`), minimum drift threshold filtering, and one-way turnover metrics | Self-financing budget conservation ($\sum \Delta V_i = 0$), strict threshold gating |
| [`config.py`](src/portfolio_rebalance_lab/config.py) | Environment-variable-only optional OpenD broker configuration defaulting safely to `SIMULATE` and `acc_id = 0` | Zero hardcoded account IDs or credentials |

---

## Reproducible Visual Output

Generated directly via `uv run python scripts/run_rebalance_demo.py`:

![Current vs Target Weights and Risk Contributions](docs/figures/rebalance_weights_and_risk.png)

---

## Quickstart & Verification

```bash
git clone https://github.com/Refu03/portfolio-rebalance-lab.git
cd portfolio-rebalance-lab
uv sync --python 3.11

# Run offline synthetic rebalance demo & regenerate chart
uv run --python 3.11 python scripts/run_rebalance_demo.py

# Lint & test
uv run --python 3.11 ruff check src tests scripts
uv run --python 3.11 pytest -v
```

---

## License

MIT License — see [LICENSE](LICENSE).
