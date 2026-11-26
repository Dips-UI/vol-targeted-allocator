"""Volatility-Targeted Dual-Asset Trend & Carry Allocator."""

from src.data_loader import align_asset_prices, generate_synthetic_prices, load_yahoo_prices
from src.math_utils import (
    compute_log_returns,
    compute_performance_metrics,
    compute_rolling_annualized_vol,
    compute_simple_returns,
)
from src.schemas import BacktestMetrics, StrategyConfig
from src.strategy import run_vol_targeted_backtest

__all__ = [
    "StrategyConfig",
    "BacktestMetrics",
    "align_asset_prices",
    "generate_synthetic_prices",
    "load_yahoo_prices",
    "compute_log_returns",
    "compute_simple_returns",
    "compute_rolling_annualized_vol",
    "compute_performance_metrics",
    "run_vol_targeted_backtest",
]
