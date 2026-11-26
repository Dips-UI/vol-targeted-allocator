"""Pydantic v2 schemas and data validation models for vol-targeted-allocator."""

from pydantic import BaseModel, ConfigDict, Field


class StrategyConfig(BaseModel):
    """Configuration model for the Volatility-Targeted Dual-Asset Allocator.

    All fields are strictly validated to prevent look-ahead bias, division by zero,
    or unstable leverage spikes.
    """

    model_config = ConfigDict(extra="forbid")

    growth_ticker: str = Field(
        default="SPY",
        description="Ticker symbol for the primary growth / risk asset.",
    )
    defensive_ticker: str = Field(
        default="TLT",
        description="Ticker symbol for the defensive / flight-to-safety asset.",
    )
    target_annual_vol: float = Field(
        default=0.10,
        gt=0.0,
        description="Target annualized volatility (e.g. 0.10 for 10% annual volatility target).",
    )
    vol_floor: float = Field(
        default=0.01,
        gt=0.0,
        description="Minimum annualized volatility floor to prevent division-by-zero or extreme leverage in ultra-quiet regimes.",
    )
    vol_lookback: int = Field(
        default=20,
        ge=2,
        description="Rolling window lookback (trading days) for realized volatility estimation.",
    )
    trend_lookback: int = Field(
        default=50,
        ge=2,
        description="Rolling window lookback (trading days) for trend simple moving average (SMA).",
    )
    carry_lookback: int = Field(
        default=20,
        ge=2,
        description="Lookback window (trading days) for trailing return / carry proxy calculation.",
    )
    max_leverage: float = Field(
        default=1.5,
        gt=0.0,
        le=3.0,
        description="Hard gross leverage ceiling (sum of absolute weights) across all assets.",
    )
    rebalance_buffer: float = Field(
        default=0.02,
        ge=0.0,
        lt=1.0,
        description="No-trade band threshold; rebalancing skipped if |target_w - current_w| < buffer.",
    )
    transaction_cost_bps: float = Field(
        default=5.0,
        ge=0.0,
        description="One-way transaction cost per unit of weight turnover in basis points (1 bp = 0.0001).",
    )
    trading_days_per_year: int = Field(
        default=252,
        gt=0,
        description="Number of trading days per year for annualizing return and volatility.",
    )


class BacktestMetrics(BaseModel):
    """Performance and risk evaluation metrics from a backtest run."""

    model_config = ConfigDict(extra="forbid")

    total_return: float = Field(
        ...,
        description="Cumulative net simple return over the full backtest horizon (E_final - 1.0).",
    )
    annualized_return: float = Field(
        ...,
        description="Compound Annual Growth Rate (CAGR) derived from the cumulative equity curve.",
    )
    annualized_volatility: float = Field(
        ...,
        description="Sample standard deviation of daily net simple returns multiplied by sqrt(trading_days).",
    )
    sharpe_ratio: float = Field(
        ...,
        description="Annualized Sharpe ratio assuming 0% risk-free rate.",
    )
    calmar_ratio: float = Field(
        ...,
        description="Annualized return divided by maximum drawdown magnitude (returns 0.0 if drawdown is 0).",
    )
    max_drawdown: float = Field(
        ...,
        description="Maximum peak-to-trough decline of the equity curve (expressed as a non-positive float <= 0.0).",
    )
    avg_daily_turnover: float = Field(
        ...,
        description="Mean daily portfolio two-way weight turnover.",
    )
