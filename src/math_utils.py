"""Pure, vectorized quantitative mathematics utilities.

Provides mathematically rigorous, zero-lookahead return computations,
volatility estimation, and portfolio performance / risk metrics.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from src.schemas import BacktestMetrics


def compute_log_returns(prices: pd.Series | pd.DataFrame) -> pd.Series | pd.DataFrame:
    """Compute continuously compounded (log) returns: r_t = ln(P_t / P_{t-1}).

    Log returns are time-additive and symmetric across gains and losses,
    making them mathematically ideal for time-series volatility estimation
    and statistical modeling.

    Parameters
    ----------
    prices : pd.Series | pd.DataFrame
        Asset price series or matrix with strictly positive values.

    Returns
    -------
    pd.Series | pd.DataFrame
        Log returns with the initial observation as NaN.

    Raises
    ------
    ValueError
        If any price is non-positive (<= 0).
    """
    if isinstance(prices, pd.DataFrame):
        has_non_positive = (prices <= 0).any().any()
    else:
        has_non_positive = (prices <= 0).any()

    if has_non_positive:
        raise ValueError("Prices must be strictly positive (> 0) to compute log returns.")

    return np.log(prices / prices.shift(1))


def compute_simple_returns(prices: pd.Series | pd.DataFrame) -> pd.Series | pd.DataFrame:
    """Compute discrete percentage (simple) returns: R_t = (P_t / P_{t-1}) - 1.

    Simple returns are linearly additive across assets in a cross-sectional portfolio:
    R_{p,t} = sum_i (w_{i,t} * R_{i,t}). Log returns do NOT aggregate linearly across
    weights, so simple returns must be used for cross-sectional portfolio PnL.

    Parameters
    ----------
    prices : pd.Series | pd.DataFrame
        Asset price series or matrix with strictly positive values.

    Returns
    -------
    pd.Series | pd.DataFrame
        Simple returns with the initial observation as NaN.

    Raises
    ------
    ValueError
        If any price is non-positive (<= 0).
    """
    if isinstance(prices, pd.DataFrame):
        has_non_positive = (prices <= 0).any().any()
    else:
        has_non_positive = (prices <= 0).any()

    if has_non_positive:
        raise ValueError("Prices must be strictly positive (> 0) to compute simple returns.")

    return (prices / prices.shift(1)) - 1.0


def compute_rolling_annualized_vol(
    log_returns: pd.Series | pd.DataFrame,
    window: int,
    trading_days: int = 252,
) -> pd.Series | pd.DataFrame:
    """Compute rolling annualized volatility from log returns.

    Calculates sample standard deviation (Bessel's correction ddof=1) over
    a backward-looking rolling window and scales by sqrt(trading_days):
        sigma_{ann, t} = std(r_{t-W+1 : t}, ddof=1) * sqrt(trading_days)

    Parameters
    ----------
    log_returns : pd.Series | pd.DataFrame
        Continuous returns series or DataFrame.
    window : int
        Lookback window in trading days (must be >= 2).
    trading_days : int
        Annualization factor (typically 252 for daily equities/bonds).

    Returns
    -------
    pd.Series | pd.DataFrame
        Rolling annualized volatility. Rows with fewer than `window` valid points are NaN.
    """
    if window < 2:
        raise ValueError(f"window must be at least 2, got {window}")

    return log_returns.rolling(window=window, min_periods=window).std(ddof=1) * np.sqrt(trading_days)


def compute_performance_metrics(
    net_simple_returns: pd.Series,
    turnover: pd.Series,
    trading_days: int = 252,
) -> BacktestMetrics:
    """Compute comprehensive risk, return, and friction metrics from daily portfolio series.

    Math formulas:
    - Cumulative Equity: E_t = prod_{i=0}^t (1 + R_{p,i})
    - Total Return: E_N - 1.0
    - Annualized Return (CAGR): (E_N)^(trading_days / N) - 1.0 (safely capped if E_N <= 0)
    - Annualized Volatility: std(R_{p}, ddof=1) * sqrt(trading_days)
    - Sharpe Ratio: Annualized Return / Annualized Volatility (assuming 0% risk-free rate)
    - Max Drawdown: min_t (E_t - cummax(E)_t) / cummax(E)_t  (non-positive float)
    - Calmar Ratio: Annualized Return / |Max Drawdown| (0.0 if Max Drawdown is 0.0)
    - Avg Daily Turnover: mean(turnover)

    Parameters
    ----------
    net_simple_returns : pd.Series
        Daily portfolio net simple returns (after transaction costs).
    turnover : pd.Series
        Daily total portfolio turnover (sum of absolute weight reallocations).
    trading_days : int
        Trading days per year (default 252).

    Returns
    -------
    BacktestMetrics
        Validated Pydantic metrics model.
    """
    clean_returns = net_simple_returns.dropna()
    n_days = len(clean_returns)

    if n_days == 0:
        return BacktestMetrics(
            total_return=0.0,
            annualized_return=0.0,
            annualized_volatility=0.0,
            sharpe_ratio=0.0,
            calmar_ratio=0.0,
            max_drawdown=0.0,
            avg_daily_turnover=0.0,
        )

    # Cumulative equity curve starting from base 1.0
    equity_curve = (1.0 + clean_returns).cumprod()
    final_equity = float(equity_curve.iloc[-1])
    total_return = float(final_equity - 1.0)

    # Annualized Return (CAGR)
    if final_equity <= 0.0:
        annualized_return = -1.0
    else:
        annualized_return = float((final_equity ** (trading_days / n_days)) - 1.0)

    # Annualized Volatility
    sample_std = float(clean_returns.std(ddof=1))
    if np.isnan(sample_std) or sample_std <= 0.0:
        annualized_vol = 0.0
    else:
        annualized_vol = float(sample_std * np.sqrt(trading_days))

    # Sharpe Ratio (0% risk-free benchmark)
    if annualized_vol > 0.0:
        sharpe = float(annualized_return / annualized_vol)
    else:
        sharpe = 0.0

    # Drawdown series and Max Drawdown
    running_max = equity_curve.cummax()
    drawdown_series = (equity_curve - running_max) / running_max
    max_dd = float(drawdown_series.min())
    if np.isnan(max_dd) or max_dd > 0.0:
        max_dd = 0.0

    # Calmar Ratio: Annualized Return / |Max Drawdown|
    abs_dd = abs(max_dd)
    if abs_dd > 1e-12:
        calmar = float(annualized_return / abs_dd)
    else:
        calmar = 0.0

    # Average daily turnover
    clean_turnover = turnover.dropna()
    avg_turnover = float(clean_turnover.mean()) if len(clean_turnover) > 0 else 0.0

    return BacktestMetrics(
        total_return=total_return,
        annualized_return=annualized_return,
        annualized_volatility=annualized_vol,
        sharpe_ratio=sharpe,
        calmar_ratio=calmar,
        max_drawdown=max_dd,
        avg_daily_turnover=avg_turnover,
    )
