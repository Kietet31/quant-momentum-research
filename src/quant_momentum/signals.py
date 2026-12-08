"""Signal computation and deterministic cross-sectional ranking without look-ahead."""

from __future__ import annotations

import pandas as pd


def compute_momentum_scores(
    prices: pd.DataFrame,
    lookback_days: int = 252,
    skip_days: int = 21,
) -> pd.DataFrame:
    """Compute lookback-minus-skip momentum return using strictly historical prices.

    Formula at close of trading day t:
        mom(i, t) = P(i, t - skip_days) / P(i, t - lookback_days) - 1

    When lookback_days=252 and skip_days=21, this is classic 12-1 momentum:
    the cumulative total return from 12 months ago to 1 month ago, skipping the
    most recent month to reduce short-term microstructure reversal noise.
    """
    if lookback_days <= skip_days or skip_days < 0:
        raise ValueError(
            f"Require lookback_days > skip_days >= 0, got {lookback_days}, {skip_days}"
        )
    recent = prices.shift(skip_days)
    distant = prices.shift(lookback_days)
    scores = recent / distant - 1.0
    return scores


def get_rebalance_dates(
    dates: pd.DatetimeIndex,
    frequency: str = "M",
) -> pd.DatetimeIndex:
    """Return the last available trading day in each calendar month ('M') or quarter ('Q')."""
    freq = frequency.upper()
    if freq not in {"M", "Q"}:
        raise ValueError(f"Unsupported frequency '{frequency}'. Expected 'M' or 'Q'.")
    if not isinstance(dates, pd.DatetimeIndex):
        dates = pd.DatetimeIndex(dates)
    periods = dates.to_period(freq)
    last_dates = pd.Series(dates, index=dates).groupby(periods).max().sort_values()
    return pd.DatetimeIndex(last_dates.values, name="date")


def rank_scores_cross_sectionally(scores_row: pd.Series) -> list[str]:
    """Rank asset tickers by score descending with deterministic alphabetical tie-breaking."""
    valid = scores_row.dropna()
    if valid.empty:
        return []
    # Sort by (-score, ticker) so exact score ties always resolve deterministically.
    ordered = sorted(
        ((float(val), str(ticker)) for ticker, val in valid.items()),
        key=lambda item: (-item[0], item[1]),
    )
    return [ticker for _, ticker in ordered]
