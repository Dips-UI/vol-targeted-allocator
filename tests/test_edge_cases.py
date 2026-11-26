"""Comprehensive edge-case, determinism, and mathematical rigor test suite.

Validates zero look-ahead bias, strict determinism, zero-vol guards,
rebalance buffer suppression, leverage caps, data synchronization,
log vs simple returns, and Pydantic schema validation.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from pydantic import ValidationError

from src.data_loader import align_asset_prices, generate_synthetic_prices
from src.math_utils import (
    compute_log_returns,
    compute_performance_metrics,
    compute_rolling_annualized_vol,
    compute_simple_returns,
)
from src.schemas import StrategyConfig
from src.strategy import run_vol_targeted_backtest


def test_no_lookahead_bias():
    """Verify that future price mutations have zero effect on past allocations and returns.

    Mutating the final day's price by +50% must leave all executed weights and
    returns from t=0 through t=N-1 bit-for-bit identical. Furthermore, due to
    the 1-day execution lag, even the executed weights on day N must remain identical.
    """
    days = 250
    df_base = generate_synthetic_prices(days=days, seed=42)
    config = StrategyConfig(
        vol_lookback=20,
        trend_lookback=50,
        carry_lookback=20,
        rebalance_buffer=0.02,
    )

    results_base, metrics_base = run_vol_targeted_backtest(df_base, config)

    # Mutate the final observation (day N-1) by +50%
    df_mutated = df_base.copy()
    df_mutated.iloc[-1, df_mutated.columns.get_loc("SPY")] *= 1.50
    df_mutated.iloc[-1, df_mutated.columns.get_loc("TLT")] *= 0.70

    results_mutated, metrics_mutated = run_vol_targeted_backtest(df_mutated, config)

    # 1. Historical executed weights strictly up to the final day must be bit-for-bit identical
    pd.testing.assert_series_equal(
        results_base["exec_w_SPY"].iloc[:-1],
        results_mutated["exec_w_SPY"].iloc[:-1],
        check_exact=True,
    )
    pd.testing.assert_series_equal(
        results_base["exec_w_TLT"].iloc[:-1],
        results_mutated["exec_w_TLT"].iloc[:-1],
        check_exact=True,
    )

    # 2. Because of 1-day execution lag, even the final day's executed weights must be bit-for-bit identical
    assert results_base["exec_w_SPY"].iloc[-1] == results_mutated["exec_w_SPY"].iloc[-1]
    assert results_base["exec_w_TLT"].iloc[-1] == results_mutated["exec_w_TLT"].iloc[-1]

    # 3. Portfolio returns and turnover prior to the mutated day must be bit-for-bit identical
    pd.testing.assert_series_equal(
        results_base["portfolio_net_return"].iloc[:-1],
        results_mutated["portfolio_net_return"].iloc[:-1],
        check_exact=True,
    )
    pd.testing.assert_series_equal(
        results_base["turnover"].iloc[:-1],
        results_mutated["turnover"].iloc[:-1],
        check_exact=True,
    )
    pd.testing.assert_series_equal(
        results_base["equity_curve"].iloc[:-1],
        results_mutated["equity_curve"].iloc[:-1],
        check_exact=True,
    )


def test_end_to_end_determinism():
    """Verify that running identical pipelines yields bit-for-bit identical results."""
    df = generate_synthetic_prices(days=350, seed=123)
    config = StrategyConfig()

    res1, metrics1 = run_vol_targeted_backtest(df, config)
    res2, metrics2 = run_vol_targeted_backtest(df, config)

    pd.testing.assert_frame_equal(res1, res2, check_exact=True)
    assert metrics1.model_dump() == metrics2.model_dump()


def test_zero_volatility_and_floor_guard():
    """Test flat-price series (zero vol) and ultra-low vol series.

    - Flat prices (sigma == 0): Allocations must be strictly 0.0 with no NaN or Inf.
    - Low vol (sigma < vol_floor): Sizing must be bounded by vol_floor rather than blowing up.
    """
    dates = pd.date_range("2023-01-01", periods=100, freq="B")
    flat_df = pd.DataFrame(
        {"SPY": np.full(100, 100.0), "TLT": np.full(100, 100.0)},
        index=dates,
    )
    config = StrategyConfig(vol_floor=0.02, target_annual_vol=0.10)

    res, metrics = run_vol_targeted_backtest(flat_df, config)

    # Assert no NaNs or Infs in weights or returns
    assert not res["raw_w_SPY"].isna().any()
    assert not res["raw_w_TLT"].isna().any()
    assert not np.isinf(res["raw_w_SPY"].to_numpy()).any()
    assert not np.isinf(res["raw_w_TLT"].to_numpy()).any()

    # Zero volatility must result in zero allocation
    assert (res["raw_w_SPY"] == 0.0).all()
    assert (res["raw_w_TLT"] == 0.0).all()
    assert (res["exec_w_SPY"] == 0.0).all()
    assert (res["exec_w_TLT"] == 0.0).all()

    # Test vol_floor capping with tiny drift (sigma ~ 0.001 << vol_floor 0.02)
    t = np.arange(100)
    low_vol_prices = 100.0 + 0.001 * t
    low_vol_df = pd.DataFrame(
        {"SPY": low_vol_prices, "TLT": low_vol_prices},
        index=dates,
    )
    config_low = StrategyConfig(
        vol_floor=0.05,
        target_annual_vol=0.10,
        max_leverage=3.0,
        trend_lookback=10,
        carry_lookback=10,
        vol_lookback=10,
    )
    res_low, _ = run_vol_targeted_backtest(low_vol_df, config_low)

    # When sigma < vol_floor, target_vol / vol_floor = 0.10 / 0.05 = 2.0 max per asset
    # Conviction = 1.0 (prices consistently rise above SMA and carry > 0)
    # Raw weight should equal exactly 2.0 (target_vol / vol_floor)
    valid_days = res_low.index[30:]
    for date in valid_days:
        assert res_low.loc[date, "raw_w_SPY"] <= (config_low.target_annual_vol / config_low.vol_floor) + 1e-6


def test_rebalance_buffer_suppresses_micro_trades():
    """Verify that weight changes smaller than rebalance_buffer trigger 0 turnover,

    while full exits (target == 0.0) execute immediately regardless of buffer.
    """
    dates = pd.date_range("2023-01-01", periods=10, freq="B")
    # Base configuration with 5% rebalance buffer
    config = StrategyConfig(
        rebalance_buffer=0.05,
        transaction_cost_bps=10.0,
        trend_lookback=2,
        carry_lookback=2,
        vol_lookback=2,
    )

    # Synthetic prices where SPY trends and TLT is flat
    spy_p = [100.0, 101.0, 102.0, 102.05, 102.10, 102.15, 95.0, 90.0, 85.0, 80.0]
    tlt_p = [100.0] * 10
    df = pd.DataFrame({"SPY": spy_p, "TLT": tlt_p}, index=dates)

    res, metrics = run_vol_targeted_backtest(df, config)

    # Days 4 and 5 represent micro price changes where target weight shifts by < 0.05
    # Confirm turnover is suppressed on days where target drifts by < buffer
    lagged_spy = res["lagged_target_SPY"].to_numpy()
    exec_spy = res["exec_w_SPY"].to_numpy()

    for i in range(1, len(dates)):
        diff = abs(lagged_spy[i] - exec_spy[i - 1])
        if lagged_spy[i] != 0.0 and diff < config.rebalance_buffer:
            # Rebalance suppressed!
            assert exec_spy[i] == exec_spy[i - 1], f"Expected suppressed trade on day {i}"

    # Verify that when trend crashes at day 7-8 and signal drops to 0.0,
    # it exits immediately to 0.0
    zero_signal_days = res.index[res["lagged_target_SPY"] == 0.0]
    for d in zero_signal_days:
        assert res.loc[d, "exec_w_SPY"] == 0.0


def test_perfect_correlation_and_leverage_cap():
    """Pass two identical upward trending series (rho = 1.0) and assert gross weight <= max_leverage."""
    dates = pd.date_range("2023-01-01", periods=120, freq="B")
    t = np.arange(120)
    # Exponential growth at 20% annualized with near-zero vol
    prices = 100.0 * np.exp(0.001 * t)
    df = pd.DataFrame({"SPY": prices, "TLT": prices}, index=dates)

    max_lev = 1.25
    config = StrategyConfig(
        max_leverage=max_lev,
        target_annual_vol=0.15,
        vol_floor=0.01,
        trend_lookback=20,
        carry_lookback=20,
        vol_lookback=20,
    )

    res, metrics = run_vol_targeted_backtest(df, config)

    # Gross target weights before capping would be huge
    # Verify capped weights never exceed max_leverage
    gross_capped = res["capped_w_SPY"] + res["capped_w_TLT"]
    assert (gross_capped <= max_lev + 1e-9).all()

    # Executed weights never exceed max_leverage
    gross_exec = res["exec_w_SPY"] + res["exec_w_TLT"]
    assert (gross_exec <= max_lev + 1e-9).all()


def test_missing_trading_days_no_backfill():
    """Verify that alignment forward-fills past prices only and NEVER backfills future prices."""
    dates = pd.date_range("2023-01-01", periods=8, freq="B")

    # TLT is missing for first 2 days; SPY is missing on day 4 (holiday)
    data = {
        "SPY": [100.0, 101.0, 102.0, np.nan, 104.0, 105.0, 106.0, 107.0],
        "TLT": [np.nan, np.nan, 80.0, 81.0, 82.0, 83.0, 84.0, 85.0],
    }
    raw_df = pd.DataFrame(data, index=dates)

    aligned = align_asset_prices(raw_df)

    # 1. The first 2 rows where TLT was NaN must be dropped (not backfilled with 80.0!)
    assert len(aligned) == 6
    assert aligned.index[0] == dates[2]
    assert aligned.loc[dates[2], "TLT"] == 80.0

    # 2. Day 4 SPY was NaN, must be forward-filled from Day 3 (102.0), not backfilled from Day 5 (104.0)
    assert aligned.loc[dates[3], "SPY"] == 102.0

    # Verify duplicate timestamps trigger error
    dup_index = dates.copy()
    dup_df = pd.DataFrame(
        {"SPY": [100.0] * 8, "TLT": [80.0] * 8},
        index=[dates[0], dates[0], *dates[2:]],
    )
    with pytest.raises(ValueError, match="duplicate timestamps"):
        align_asset_prices(dup_df)


def test_log_vs_simple_return_math():
    """Verify mathematical properties:

    1. Multi-period compounded simple returns == exp(sum of log returns) - 1.
    2. Portfolio aggregation is strictly linear in simple returns, not log returns.
    """
    prices = pd.Series([100.0, 105.0, 95.0, 110.0])
    log_ret = compute_log_returns(prices).dropna()
    simple_ret = compute_simple_returns(prices).dropna()

    # 1. Multi-period cumulative equivalence
    cum_log = float(log_ret.sum())
    cum_simple = float((1.0 + simple_ret).cumprod().iloc[-1] - 1.0)
    assert np.isclose(cum_simple, np.exp(cum_log) - 1.0)

    # 2. Cross-sectional portfolio linearity
    # Consider 2 assets: Asset A returns +10%, Asset B returns -10%, equal 50% weights
    R_A = 0.10
    R_B = -0.10
    w_A = 0.5
    w_B = 0.5
    true_portfolio_simple_return = w_A * R_A + w_B * R_B
    assert np.isclose(true_portfolio_simple_return, 0.0)

    # If an engineer incorrectly averaged log returns:
    r_A = np.log(1.0 + R_A)
    r_B = np.log(1.0 + R_B)
    false_log_portfolio_return = w_A * r_A + w_B * r_B
    # ln(1.1) + ln(0.9) = ln(0.99) < 0, which is Jensen's inequality drag!
    assert not np.isclose(false_log_portfolio_return, 0.0)
    assert false_log_portfolio_return < 0.0

    # Check non-positive price error
    bad_prices = pd.Series([100.0, -5.0, 102.0])
    with pytest.raises(ValueError, match="strictly positive"):
        compute_log_returns(bad_prices)
    with pytest.raises(ValueError, match="strictly positive"):
        compute_simple_returns(bad_prices)


def test_pydantic_config_validation():
    """Verify that invalid configuration arguments raise Pydantic ValidationError."""
    # Negative target volatility
    with pytest.raises(ValidationError):
        StrategyConfig(target_annual_vol=-0.05)

    # Zero or negative volatility floor
    with pytest.raises(ValidationError):
        StrategyConfig(vol_floor=0.0)

    # Window lookbacks < 2
    with pytest.raises(ValidationError):
        StrategyConfig(vol_lookback=1)
    with pytest.raises(ValidationError):
        StrategyConfig(trend_lookback=1)
    with pytest.raises(ValidationError):
        StrategyConfig(carry_lookback=0)

    # Excessive leverage (> 3.0) or non-positive leverage
    with pytest.raises(ValidationError):
        StrategyConfig(max_leverage=3.5)
    with pytest.raises(ValidationError):
        StrategyConfig(max_leverage=0.0)

    # Invalid rebalance buffer (>= 1.0 or < 0.0)
    with pytest.raises(ValidationError):
        StrategyConfig(rebalance_buffer=1.0)
    with pytest.raises(ValidationError):
        StrategyConfig(rebalance_buffer=-0.01)

    # Extra forbidden attributes (ConfigDict(extra="forbid"))
    with pytest.raises(ValidationError):
        StrategyConfig(arbitrary_extra_param=123)
