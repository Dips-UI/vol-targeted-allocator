"""Strategy execution engine for the Volatility-Targeted Dual-Asset Allocator.

Implements strict anti-leakage architecture:
1. Signal generation at market close t.
2. Volatility targeting with floor & zero-vol guard.
3. Hard gross leverage capping.
4. 1-day lagged execution (close t -> effective t+1).
5. Sequential no-trade rebalance buffer.
6. Execution friction (bps turnover cost drag) and equity compounding.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from src.data_loader import align_asset_prices
from src.math_utils import (
    compute_log_returns,
    compute_performance_metrics,
    compute_rolling_annualized_vol,
    compute_simple_returns,
)
from src.schemas import BacktestMetrics, StrategyConfig


def run_vol_targeted_backtest(
    prices: pd.DataFrame,
    config: StrategyConfig,
) -> tuple[pd.DataFrame, BacktestMetrics]:
    """Execute a deterministic, zero-lookahead backtest for a dual-asset portfolio.

    Steps:
    1. Returns separation: Log returns for volatility estimation; Simple returns
       for cross-sectional portfolio aggregation.
    2. Composite Trend + Carry Signal at close t:
       - Trend signal: 1.0 if P_t > SMA(trend_lookback), else 0.0.
       - Carry signal: 1.0 if (P_t / P_{t - carry_lookback} - 1) > 0, else 0.0.
       - Conviction score: s_t = 0.5 * trend_signal + 0.5 * carry_signal in {0.0, 0.5, 1.0}.
    3. Volatility targeting:
       - If raw rolling vol == 0 or NaN: raw weight = 0.0.
       - Else: eff_vol = max(raw_vol, vol_floor), raw weight = s_t * (target_vol / eff_vol).
    4. Gross leverage cap:
       - If (raw_w1 + raw_w2) > max_leverage, proportionally scale down to max_leverage.
    5. Rebalance buffer & 1-day execution lag:
       - Lagged target = capped_w.shift(1).fillna(0.0).
       - Sequentially update executed weight if |target - current| >= rebalance_buffer
         or if target == 0.0 (full risk-off exit).
    6. Performance & Friction:
       - Daily turnover, transaction costs, net portfolio return, and equity curve.

    Parameters
    ----------
    prices : pd.DataFrame
        Historical price DataFrame containing columns for growth and defensive tickers.
    config : StrategyConfig
        Validated strategy configuration.

    Returns
    -------
    tuple[pd.DataFrame, BacktestMetrics]
        Detailed daily backtest DataFrame and summary BacktestMetrics.
    """
    g = config.growth_ticker
    d = config.defensive_ticker

    if g not in prices.columns or d not in prices.columns:
        raise ValueError(
            f"Prices DataFrame missing required ticker columns: {[g, d]}. "
            f"Available columns: {list(prices.columns)}"
        )

    # Clean and align prices
    aligned_prices = align_asset_prices(prices[[g, d]])
    n_obs = len(aligned_prices)
    index = aligned_prices.index

    # 1. Returns separation
    log_returns = compute_log_returns(aligned_prices)
    simple_returns = compute_simple_returns(aligned_prices)

    # 2. Composite Trend + Carry Signal (computed at close t)
    # Trend Signal: P_t > SMA_trend
    sma_g = aligned_prices[g].rolling(window=config.trend_lookback, min_periods=config.trend_lookback).mean()
    sma_d = aligned_prices[d].rolling(window=config.trend_lookback, min_periods=config.trend_lookback).mean()

    trend_signal_g = np.where((~sma_g.isna()) & (aligned_prices[g] > sma_g), 1.0, 0.0)
    trend_signal_d = np.where((~sma_d.isna()) & (aligned_prices[d] > sma_d), 1.0, 0.0)

    # Carry Proxy Signal: Trailing return over carry_lookback > 0
    trailing_carry_g = (aligned_prices[g] / aligned_prices[g].shift(config.carry_lookback)) - 1.0
    trailing_carry_d = (aligned_prices[d] / aligned_prices[d].shift(config.carry_lookback)) - 1.0

    carry_signal_g = np.where((~trailing_carry_g.isna()) & (trailing_carry_g > 0.0), 1.0, 0.0)
    carry_signal_d = np.where((~trailing_carry_d.isna()) & (trailing_carry_d > 0.0), 1.0, 0.0)

    # Conviction score: 0.5 * trend + 0.5 * carry => in {0.0, 0.5, 1.0}
    conviction_g = 0.5 * trend_signal_g + 0.5 * carry_signal_g
    conviction_d = 0.5 * trend_signal_d + 0.5 * carry_signal_d

    # 3. Volatility Targeting with Floor & Zero-Vol Guard (at close t)
    vol_g = compute_rolling_annualized_vol(
        log_returns[g],
        window=config.vol_lookback,
        trading_days=config.trading_days_per_year,
    )
    vol_d = compute_rolling_annualized_vol(
        log_returns[d],
        window=config.vol_lookback,
        trading_days=config.trading_days_per_year,
    )

    def calc_raw_weight(conviction: np.ndarray, vol_series: pd.Series) -> np.ndarray:
        vol_arr = vol_series.to_numpy()
        valid_mask = (~np.isnan(vol_arr)) & (vol_arr > 0.0)
        eff_vol = np.maximum(vol_arr, config.vol_floor)
        # Where vol == 0 or NaN, raw weight is strictly 0.0
        raw_w = np.zeros(len(vol_arr), dtype=np.float64)
        np.divide(
            conviction * config.target_annual_vol,
            eff_vol,
            out=raw_w,
            where=valid_mask,
        )
        return raw_w

    raw_w_g = calc_raw_weight(conviction_g, vol_g)
    raw_w_d = calc_raw_weight(conviction_d, vol_d)

    # 4. Portfolio Gross Leverage Cap (at close t)
    gross_w = raw_w_g + raw_w_d
    leverage_scale = np.ones(n_obs, dtype=np.float64)
    cap_mask = gross_w > config.max_leverage
    np.divide(config.max_leverage, gross_w, out=leverage_scale, where=cap_mask)
    capped_w_g = raw_w_g * leverage_scale
    capped_w_d = raw_w_d * leverage_scale

    # 5. Rebalance Buffer & Strict Execution Lag (t -> t+1)
    # Decisions finalized at close t take effect at close t+1
    lagged_target_g = pd.Series(capped_w_g, index=index).shift(1).fillna(0.0).to_numpy()
    lagged_target_d = pd.Series(capped_w_d, index=index).shift(1).fillna(0.0).to_numpy()

    # Sequential execution loop with no-trade buffer
    exec_w_g = np.zeros(n_obs, dtype=np.float64)
    exec_w_d = np.zeros(n_obs, dtype=np.float64)

    buffer = config.rebalance_buffer

    for t in range(n_obs):
        prev_g = exec_w_g[t - 1] if t > 0 else 0.0
        prev_d = exec_w_d[t - 1] if t > 0 else 0.0

        target_g_t = lagged_target_g[t]
        target_d_t = lagged_target_d[t]

        # Growth asset buffer check (risk-off target=0.0 always executes immediately)
        if target_g_t == 0.0 or abs(target_g_t - prev_g) >= buffer:
            exec_w_g[t] = target_g_t
        else:
            exec_w_g[t] = prev_g

        # Defensive asset buffer check
        if target_d_t == 0.0 or abs(target_d_t - prev_d) >= buffer:
            exec_w_d[t] = target_d_t
        else:
            exec_w_d[t] = prev_d

    # 6. Turnover, Friction, and Portfolio Compounding
    # Daily turnover: sum of absolute weight changes across both assets
    turnover_g = np.zeros(n_obs, dtype=np.float64)
    turnover_d = np.zeros(n_obs, dtype=np.float64)

    turnover_g[0] = abs(exec_w_g[0] - 0.0)
    turnover_d[0] = abs(exec_w_d[0] - 0.0)
    if n_obs > 1:
        turnover_g[1:] = np.abs(exec_w_g[1:] - exec_w_g[:-1])
        turnover_d[1:] = np.abs(exec_w_d[1:] - exec_w_d[:-1])

    daily_turnover = pd.Series(turnover_g + turnover_d, index=index, name="turnover")

    # Transaction cost drag in simple return space
    cost_drag = daily_turnover * (config.transaction_cost_bps / 10000.0)

    # Gross portfolio simple return: w_1 * R_1 + w_2 * R_2
    sim_ret_g = simple_returns[g].fillna(0.0).to_numpy()
    sim_ret_d = simple_returns[d].fillna(0.0).to_numpy()

    gross_ret = (exec_w_g * sim_ret_g) + (exec_w_d * sim_ret_d)
    gross_returns = pd.Series(gross_ret, index=index, name="portfolio_gross_return")

    # Net portfolio return after friction
    net_returns = pd.Series(gross_ret - cost_drag.to_numpy(), index=index, name="portfolio_net_return")

    # Cumulative equity curve
    equity_curve = pd.Series((1.0 + net_returns).cumprod(), index=index, name="equity_curve")

    # Unallocated cash weight
    cash_w = 1.0 - (exec_w_g + exec_w_d)

    # Build comprehensive diagnostic DataFrame
    results_df = pd.DataFrame(
        {
            f"price_{g}": aligned_prices[g],
            f"price_{d}": aligned_prices[d],
            f"log_ret_{g}": log_returns[g],
            f"log_ret_{d}": log_returns[d],
            f"simple_ret_{g}": simple_returns[g],
            f"simple_ret_{d}": simple_returns[d],
            f"trend_signal_{g}": trend_signal_g,
            f"trend_signal_{d}": trend_signal_d,
            f"carry_signal_{g}": carry_signal_g,
            f"carry_signal_{d}": carry_signal_d,
            f"conviction_{g}": conviction_g,
            f"conviction_{d}": conviction_d,
            f"vol_{g}": vol_g,
            f"vol_{d}": vol_d,
            f"raw_w_{g}": raw_w_g,
            f"raw_w_{d}": raw_w_d,
            f"capped_w_{g}": capped_w_g,
            f"capped_w_{d}": capped_w_d,
            f"lagged_target_{g}": lagged_target_g,
            f"lagged_target_{d}": lagged_target_d,
            f"exec_w_{g}": exec_w_g,
            f"exec_w_{d}": exec_w_d,
            "exec_w_cash": cash_w,
            "turnover": daily_turnover,
            "cost_drag": cost_drag,
            "portfolio_gross_return": gross_returns,
            "portfolio_net_return": net_returns,
            "equity_curve": equity_curve,
        },
        index=index,
    )

    metrics = compute_performance_metrics(
        net_simple_returns=net_returns,
        turnover=daily_turnover,
        trading_days=config.trading_days_per_year,
    )

    return results_df, metrics
