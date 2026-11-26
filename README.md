# `vol-targeted-allocator`

A clean, modular, deterministic Python implementation of a **Volatility-Targeted Dual-Asset Trend & Carry Allocator** (e.g., Equities `SPY` + Long-Duration Treasuries `TLT`).

Designed with strict quantitative engineering discipline: **zero look-ahead bias**, **bit-for-bit deterministic execution**, **realistic execution friction** (rebalance buffers + transaction cost drag), **pure Python / NumPy / Pandas / Pydantic v2** architecture, and comprehensive edge-case test coverage.

---

## 1. Project Architecture

```text
vol-targeted-allocator/
├── pyproject.toml          # Package metadata & dependencies
├── README.md               # Quantitative design & engineering documentation
├── run_backtest.py         # CLI entry point (synthetic regimes & optional --yahoo mode)
├── src/
│   ├── __init__.py
│   ├── schemas.py          # Strict Pydantic v2 config & metrics models (extra="forbid")
│   ├── data_loader.py      # Anti-leakage alignment (ffill only) & deterministic regime generator
│   ├── math_utils.py       # Pure vectorized financial math (log vs simple returns, vol, metrics)
│   └── strategy.py         # Signal generation, vol targeting, leverage cap, lag & buffer engine
└── tests/
    ├── __init__.py
    └── test_edge_cases.py  # 8 rigorous unit tests for anti-leakage, math, & edge cases
```

---

## 2. Strict Anti-Leakage Mechanics

Data leakage in quantitative backtesting silently invalidates results. This engine enforces two hard structural barriers against look-ahead bias:

1. **Forward-Fill-Only Synchronization (`src/data_loader.py`)**:
   - Timestamps are sorted ascending and validated for uniqueness.
   - Exchange holidays / missing trading days are handled exclusively via `ffill(limit=5)` using *past* prices only. Backfilling (`bfill`) is strictly prohibited.
   - Leading rows where any asset lacks valid initialized pricing are dropped (`dropna`).

2. **Strict $t \to t+1$ Execution Lag (`src/strategy.py`)**:
   - Trend ($P_t > \text{SMA}_k$), carry ($P_t / P_{t-L} - 1 > 0$), and realized volatility ($\sigma_t$) are computed using closing prices up to and including day $t$.
   - Target portfolio weights finalized at close $t$ are shifted forward by one full trading day (`capped_weights.shift(1).fillna(0.0)`), meaning positions decided at close $t$ only earn returns starting on day $t+1$.
   - Verified in `test_no_lookahead_bias`: mutating day $N$ prices by $+50\%$ leaves all historical executed weights and returns through $N-1$ bit-for-bit identical.

---

## 3. Log Returns vs. Simple Returns

Financial mathematics requires distinguishing between **time-series compounding** and **cross-sectional aggregation**:

- **Log Returns ($r_t = \ln(P_t / P_{t-1})$)** for **Volatility Estimation**:
  Log returns are time-additive ($\sum_{i=1}^k r_i = \ln(P_k / P_0)$) and symmetric across gains and losses. They are used exclusively for computing rolling sample standard deviation (`ddof=1`) scaled by $\sqrt{252}$.
- **Simple Returns ($R_t = P_t / P_{t-1} - 1$)** for **Portfolio PnL**:
  Simple returns are linearly additive across portfolio weights at a given point in time:
  $$R_{p,t}^{\text{gross}} = w_{1,t}^{\text{exec}} R_{1,t} + w_{2,t}^{\text{exec}} R_{2,t}$$
  Using log returns for weighted cross-sectional aggregation introduces Jensen's inequality error and understates portfolio returns. Net returns deduct transaction cost drag ($R_{p,t}^{\text{net}} = R_{p,t}^{\text{gross}} - c_t$) before compounding the equity curve $E_t = \prod_{i=0}^t (1 + R_{p,i}^{\text{net}})$.

---

## 4. Realistic Friction & Risk Controls

- **Composite Conviction Score ($s_t \in \{0.0, 0.5, 1.0\}$)**:
  Combines equal weights ($0.5$) from trend ($P_t > \text{SMA}_{50}$) and trailing carry proxy ($R_{t, 20} > 0$).
- **Volatility Floor & Zero-Volatility Guard**:
  In completely flat markets ($\sigma_t = 0$ or `NaN`), raw weight defaults strictly to `0.0` (never `NaN` or `inf`). In ultra-quiet markets, effective volatility is bounded below by `vol_floor`:
  $$w_{i,t}^{\text{raw}} = s_{i,t} \times \frac{\sigma_{\text{target}}}{\max(\sigma_{i,t}, \sigma_{\text{floor}})}$$
- **Hard Gross Leverage Cap**:
  If $w_{1,t}^{\text{raw}} + w_{2,t}^{\text{raw}} > \text{max\_leverage}$ (default `1.5`), both asset weights are scaled down proportionally so gross exposure never breaches the ceiling. Unallocated capital sits in 0%-return cash.
- **No-Trade Rebalance Buffer & Transaction Costs**:
  Sequential execution checks whether $|w_{i,t}^{\text{target}} - w_{i,t-1}^{\text{exec}}| \ge \text{rebalance\_buffer}$ (default `2%`). Micro-drifts within the buffer are suppressed to eliminate needless turnover. Full risk-off exits ($w_{i,t}^{\text{target}} = 0.0$) execute immediately regardless of buffer size. Every unit of two-way weight turnover incurs `transaction_cost_bps` (default `5.0 bps`).

---

## 5. Edge-Case & Determinism Validation

### Installation
```bash
pip install -e .
```
*(Or install dependencies directly: `pip install numpy pandas pydantic pytest yfinance`)*

### Running the Backtest CLI
Run out-of-the-box offline using the built-in 3-regime deterministic synthetic market simulator (bull trend, sideways chop, crisis crash):
```bash
python run_backtest.py
```
Optionally pull historical `SPY` and `TLT` data from Yahoo Finance:
```bash
python run_backtest.py --yahoo --start 2018-01-01
```

### Running the Test Suite
```bash
pytest -v
```
All 8 unit tests in `tests/test_edge_cases.py` validate:
1. `test_no_lookahead_bias` — Mutating final day prices leaves prior weights/returns bit-for-bit identical.
2. `test_end_to_end_determinism` — Repeated runs produce bit-for-bit identical DataFrames and metrics.
3. `test_zero_volatility_and_floor_guard` — Flat prices yield `0.0` weights without `NaN`/`inf`; ultra-low vol is bounded by `vol_floor`.
4. `test_rebalance_buffer_suppresses_micro_trades` — Sub-buffer drifts yield zero turnover while `0.0` exits execute immediately.
5. `test_perfect_correlation_and_leverage_cap` — Identical trending assets never breach `max_leverage`.
6. `test_missing_trading_days_no_backfill` — Leading `NaN`s are dropped and mid-series gaps forward-fill only.
7. `test_log_vs_simple_return_math` — Verifies log-return compounding equivalence and cross-sectional simple-return linearity.
8. `test_pydantic_config_validation` — Invalid parameters and `extra` fields trigger Pydantic `ValidationError`.
