"""Portfolio construction helpers translating signals into explicit target weights."""

from __future__ import annotations

import pandas as pd

from quant_momentum.signals import rank_scores_cross_sectionally


def build_momentum_target_weights(
    scores: pd.DataFrame,
    rebalance_dates: pd.DatetimeIndex,
    top_k: int = 3,
) -> pd.DataFrame:
    """Select the top_k ranked sectors on each rebalance date with equal 1/top_k weights."""
    if not (1 <= top_k <= scores.shape[1]):
        raise ValueError(f"top_k={top_k} must be between 1 and {scores.shape[1]}")

    weights = pd.DataFrame(0.0, index=rebalance_dates, columns=scores.columns)
    weights.index.name = "signal_date"

    valid_dates: list[pd.Timestamp] = []
    for dt_idx in rebalance_dates:
        if dt_idx not in scores.index:
            continue
        row = scores.loc[dt_idx]
        if row.isna().any():
            continue
        ranked = rank_scores_cross_sectionally(row)
        selected = ranked[:top_k]
        weights.loc[dt_idx, selected] = 1.0 / float(top_k)
        valid_dates.append(dt_idx)

    return weights.loc[valid_dates]


def build_equal_weight_target_weights(
    tickers: list[str],
    rebalance_dates: pd.DatetimeIndex,
) -> pd.DataFrame:
    """Construct equal-weight 1/N target weights across all universe assets."""
    n_assets = len(tickers)
    if n_assets == 0:
        raise ValueError("tickers list cannot be empty")
    weights = pd.DataFrame(1.0 / float(n_assets), index=rebalance_dates, columns=tickers)
    weights.index.name = "signal_date"
    return weights


def build_buy_and_hold_weights(
    tickers: list[str],
    held_ticker: str,
    start_date: pd.Timestamp,
) -> pd.DataFrame:
    """Construct a single initial 100% allocation in held_ticker with zero later rebalances."""
    if held_ticker not in tickers:
        raise ValueError(f"{held_ticker} not in tickers {tickers}")
    weights = pd.DataFrame(0.0, index=pd.DatetimeIndex([start_date], name="signal_date"), columns=tickers)
    weights.loc[start_date, held_ticker] = 1.0
    return weights


def build_long_short_spread_weights(
    scores: pd.DataFrame,
    rebalance_dates: pd.DatetimeIndex,
    top_k: int = 3,
) -> pd.DataFrame:
    """Construct diagnostic dollar-neutral (+1/K top K, -1/K bottom K) target weights."""
    if 2 * top_k > scores.shape[1]:
        raise ValueError(f"2 * top_k ({2 * top_k}) exceeds number of assets ({scores.shape[1]})")

    weights = pd.DataFrame(0.0, index=rebalance_dates, columns=scores.columns)
    weights.index.name = "signal_date"

    valid_dates: list[pd.Timestamp] = []
    for dt_idx in rebalance_dates:
        if dt_idx not in scores.index:
            continue
        row = scores.loc[dt_idx]
        if row.isna().any():
            continue
        ranked = rank_scores_cross_sectionally(row)
        winners = ranked[:top_k]
        losers = ranked[-top_k:]
        weights.loc[dt_idx, winners] = 1.0 / float(top_k)
        weights.loc[dt_idx, losers] = -1.0 / float(top_k)
        valid_dates.append(dt_idx)

    return weights.loc[valid_dates]
