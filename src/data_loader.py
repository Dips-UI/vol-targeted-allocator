"""Data ingestion, synchronization, and synthetic market regime simulation.

Strictly enforces zero look-ahead bias by prohibiting backfilling (bfill),
sorting chronologically, and forward-filling with a finite safety limit.
"""

from __future__ import annotations

import numpy as np
import pandas as pd


def align_asset_prices(df: pd.DataFrame) -> pd.DataFrame:
    """Clean, sort, and chronologically align dual-asset price data.

    Guarantees zero look-ahead bias:
    1. Validates that the index is a DatetimeIndex without duplicates.
    2. Sorts chronological ascending order.
    3. Handles missing trading days / exchange holidays strictly via forward-fill
       (`ffill(limit=5)`) from past observations only. Backfilling (`bfill`) is
       strictly prohibited because it peeks into future prices.
    4. Drops leading rows before both assets have valid initialized prices.
    5. Validates that all prices are strictly positive (> 0).

    Parameters
    ----------
    df : pd.DataFrame
        DataFrame containing price series indexed by DatetimeIndex.

    Returns
    -------
    pd.DataFrame
        Aligned price DataFrame with clean DateTime index and no leading NaNs.

    Raises
    ------
    ValueError
        If index is invalid, duplicate timestamps exist, or prices are non-positive.
    """
    if not isinstance(df.index, pd.DatetimeIndex):
        raise ValueError("Price DataFrame index must be a pd.DatetimeIndex.")

    if df.index.has_duplicates:
        raise ValueError("Price DataFrame contains duplicate timestamps in its index.")

    # Chronological sort
    aligned = df.sort_index().copy()

    # Forward fill ONLY from past observations (max 5 days for typical long holidays)
    aligned = aligned.ffill(limit=5)

    # Drop leading rows where one or both assets do not yet have price history
    aligned = aligned.dropna(how="any")

    if aligned.empty:
        raise ValueError("DataFrame is empty after dropping leading NaN values.")

    # Guard against non-positive prices
    if (aligned <= 0).any().any():
        raise ValueError("Prices must be strictly positive (> 0).")

    return aligned


def generate_synthetic_prices(
    days: int = 600,
    seed: int = 42,
    growth_col: str = "SPY",
    defensive_col: str = "TLT",
) -> pd.DataFrame:
    """Generate realistic, deterministic synthetic daily price history across 3 regimes.

    Regimes simulated:
    1. Regime 1 (Days 0 to 240): Steady Bull Trend & Low Volatility
       - Growth asset: steady positive drift (+14% ann), low vol (11% ann).
       - Defensive asset: steady yield (+4% ann), low vol (7% ann).
    2. Regime 2 (Days 240 to 420): Sideways Chop & Low Trend Conviction
       - Growth asset: zero drift (0% ann), mean-reverting chop (16% ann vol).
       - Defensive asset: flat drift (+1% ann), low vol (8% ann).
    3. Regime 3 (Days 420 to end): Crisis Crash & Flight-to-Safety
       - Growth asset: severe drawdown (-45% ann drift), high vol (35% ann).
       - Defensive asset: positive flight-to-safety (+12% ann drift), negative correlation (-0.4).

    Parameters
    ----------
    days : int
        Total number of business days to simulate (default 600).
    seed : int
        Pseudorandom seed for 100% deterministic reproducibility across runs.
    growth_col : str
        Name of the growth asset column (default 'SPY').
    defensive_col : str
        Name of the defensive asset column (default 'TLT').

    Returns
    -------
    pd.DataFrame
        DataFrame indexed by business dates with columns [growth_col, defensive_col].
    """
    if days < 60:
        raise ValueError("Synthetic price simulation requires at least 60 days.")

    rng = np.random.default_rng(seed)
    dt_index = pd.date_range("2022-01-03", periods=days, freq="B")

    # Divide into 3 distinct regimes
    idx_regime1 = min(240, days // 2)
    idx_regime2 = min(420, (days * 7) // 10)

    daily_growth_returns = np.zeros(days)
    daily_defensive_returns = np.zeros(days)

    # Regime 1: Bull trend
    n1 = idx_regime1
    mu1_g = 0.14 / 252.0
    sigma1_g = 0.11 / np.sqrt(252.0)
    mu1_d = 0.04 / 252.0
    sigma1_d = 0.07 / np.sqrt(252.0)
    daily_growth_returns[:n1] = rng.normal(mu1_g, sigma1_g, n1)
    daily_defensive_returns[:n1] = rng.normal(mu1_d, sigma1_d, n1)

    # Regime 2: Sideways chop
    n2 = idx_regime2 - idx_regime1
    if n2 > 0:
        mu2_g = 0.00 / 252.0
        sigma2_g = 0.16 / np.sqrt(252.0)
        mu2_d = 0.01 / 252.0
        sigma2_d = 0.08 / np.sqrt(252.0)
        daily_growth_returns[idx_regime1:idx_regime2] = rng.normal(mu2_g, sigma2_g, n2)
        daily_defensive_returns[idx_regime1:idx_regime2] = rng.normal(mu2_d, sigma2_d, n2)

    # Regime 3: High-vol crash and flight to safety
    n3 = days - idx_regime2
    if n3 > 0:
        mu3_g = -0.45 / 252.0
        sigma3_g = 0.35 / np.sqrt(252.0)
        mu3_d = 0.12 / 252.0
        sigma3_d = 0.14 / np.sqrt(252.0)
        corr3 = -0.45

        # Bivariate normal generation with negative correlation
        cov_matrix = np.array([
            [sigma3_g ** 2, corr3 * sigma3_g * sigma3_d],
            [corr3 * sigma3_g * sigma3_d, sigma3_d ** 2],
        ])
        z = rng.multivariate_normal([mu3_g, mu3_d], cov_matrix, size=n3)
        daily_growth_returns[idx_regime2:] = z[:, 0]
        daily_defensive_returns[idx_regime2:] = z[:, 1]

    # Convert simple returns to price paths starting at initial prices (100.0)
    growth_prices = 100.0 * np.cumprod(1.0 + daily_growth_returns)
    defensive_prices = 100.0 * np.cumprod(1.0 + daily_defensive_returns)

    df = pd.DataFrame(
        {
            growth_col: growth_prices,
            defensive_col: defensive_prices,
        },
        index=dt_index,
    )

    return align_asset_prices(df)


def load_yahoo_prices(
    growth_ticker: str = "SPY",
    defensive_ticker: str = "TLT",
    start_date: str = "2018-01-01",
    end_date: str | None = None,
) -> pd.DataFrame:
    """Download historical close prices from Yahoo Finance using yfinance.

    Parameters
    ----------
    growth_ticker : str
        Ticker symbol for the growth asset (e.g. 'SPY').
    defensive_ticker : str
        Ticker symbol for the defensive asset (e.g. 'TLT').
    start_date : str
        Start date string (YYYY-MM-DD).
    end_date : str | None
        End date string (YYYY-MM-DD) or None for latest available.

    Returns
    -------
    pd.DataFrame
        Aligned price DataFrame.
    """
    try:
        import yfinance as yf
    except ImportError as exc:
        raise ImportError(
            "yfinance is required to load live market data. Install it via `pip install yfinance`."
        ) from exc

    tickers = [growth_ticker, defensive_ticker]
    data = yf.download(
        tickers=tickers,
        start=start_date,
        end=end_date,
        auto_adjust=True,
        progress=False,
    )

    if data.empty:
        raise ValueError(f"No data returned for tickers {tickers}.")

    # yfinance multi-ticker returns MultiIndex columns: ('Close', 'SPY')
    if isinstance(data.columns, pd.MultiIndex):
        if "Close" in data.columns.levels[0]:
            close_df = data["Close"]
        else:
            close_df = data.xs("Close", axis=1, level=0)
    else:
        close_df = data[["Close"]].rename(columns={"Close": growth_ticker})

    # Ensure desired columns exist
    aligned_subset = close_df[[growth_ticker, defensive_ticker]].copy()
    aligned_subset.index = pd.to_datetime(aligned_subset.index)

    return align_asset_prices(aligned_subset)
