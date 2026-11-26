"""CLI entry point for running the Volatility-Targeted Dual-Asset Trend & Carry Allocator."""

from __future__ import annotations

import argparse
import sys

from src.data_loader import generate_synthetic_prices, load_yahoo_prices
from src.schemas import StrategyConfig
from src.strategy import run_vol_targeted_backtest


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run Volatility-Targeted Dual-Asset Trend & Carry Allocator Backtest."
    )
    parser.add_argument(
        "--yahoo",
        action="store_true",
        help="Pull historical SPY and TLT daily close prices from Yahoo Finance instead of synthetic data.",
    )
    parser.add_argument(
        "--start",
        type=str,
        default="2018-01-01",
        help="Start date (YYYY-MM-DD) when using --yahoo (default: 2018-01-01).",
    )
    parser.add_argument(
        "--days",
        type=int,
        default=600,
        help="Number of business days for synthetic regime-switching simulation (default: 600).",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed for synthetic price generator (default: 42).",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    config = StrategyConfig()

    print("=" * 72)
    print("  Volatility-Targeted Dual-Asset Trend & Carry Allocator")
    print("=" * 72)

    if args.yahoo:
        print(
            f"Data Source : Yahoo Finance ({config.growth_ticker} / {config.defensive_ticker}) "
            f"from {args.start}"
        )
        try:
            prices = load_yahoo_prices(
                growth_ticker=config.growth_ticker,
                defensive_ticker=config.defensive_ticker,
                start_date=args.start,
            )
        except Exception as exc:
            print(f"[ERROR] Failed to load Yahoo Finance data: {exc}", file=sys.stderr)
            return 1
    else:
        print(
            f"Data Source : Deterministic Synthetic Regimes "
            f"({args.days} days, seed={args.seed})"
        )
        prices = generate_synthetic_prices(
            days=args.days,
            seed=args.seed,
            growth_col=config.growth_ticker,
            defensive_col=config.defensive_ticker,
        )

    print(f"Date Range  : {prices.index[0].strftime('%Y-%m-%d')} -> {prices.index[-1].strftime('%Y-%m-%d')} ({len(prices)} days)")
    print(f"Config      : Target Vol={config.target_annual_vol:.1%}, Max Lev={config.max_leverage:.2f}x, "
          f"Buffer={config.rebalance_buffer:.1%}, Cost={config.transaction_cost_bps:.1f} bps")
    print("-" * 72)

    results_df, metrics = run_vol_targeted_backtest(prices, config)

    print("\nPerformance & Risk Metrics:")
    print(f"  {'Total Return':<26} {metrics.total_return:>10.2%}")
    print(f"  {'Annualized Return':<26} {metrics.annualized_return:>10.2%}")
    print(f"  {'Annualized Volatility':<26} {metrics.annualized_volatility:>10.2%}")
    print(f"  {'Sharpe Ratio':<26} {metrics.sharpe_ratio:>10.2f}")
    print(f"  {'Calmar Ratio':<26} {metrics.calmar_ratio:>10.2f}")
    print(f"  {'Max Drawdown':<26} {metrics.max_drawdown:>10.2%}")
    print(f"  {'Avg Daily Turnover':<26} {metrics.avg_daily_turnover:>10.4%}")

    g = config.growth_ticker
    d = config.defensive_ticker
    display_cols = [
        f"price_{g}",
        f"price_{d}",
        f"exec_w_{g}",
        f"exec_w_{d}",
        "exec_w_cash",
        "turnover",
        "portfolio_net_return",
        "equity_curve",
    ]

    print("\nSample Allocation Rows (Tail 10 Days):")
    sample = results_df[display_cols].tail(10).copy()
    sample.index = sample.index.strftime("%Y-%m-%d")
    print(
        sample.to_string(
            formatters={
                f"price_{g}": "{:.2f}".format,
                f"price_{d}": "{:.2f}".format,
                f"exec_w_{g}": "{:.2%}".format,
                f"exec_w_{d}": "{:.2%}".format,
                "exec_w_cash": "{:.2%}".format,
                "turnover": "{:.2%}".format,
                "portfolio_net_return": "{:+.3%}".format,
                "equity_curve": "{:.4f}".format,
            }
        )
    )
    print("=" * 72)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
