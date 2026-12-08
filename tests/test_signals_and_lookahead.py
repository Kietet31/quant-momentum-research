"""Tests for signal math and strict zero-lookahead invariance."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from quant_momentum.backtest import run_backtest
from quant_momentum.metrics import classify_regimes
from quant_momentum.portfolio import build_momentum_target_weights
from quant_momentum.signals import compute_momentum_scores, get_rebalance_dates, rank_scores_cross_sectionally


def test_hand_calculated_momentum_score():
    dates = pd.bdate_range("2023-01-02", periods=6)
    prices = pd.DataFrame({"A": [100.0, 105.0, 110.0, 120.0, 130.0, 140.0]}, index=dates)
    # lookback=4, skip=1 on final row (index 5, price=140):
    # P(t-1) = 130, P(t-4) = 105 -> 130 / 105 - 1
    scores = compute_momentum_scores(prices, lookback_days=4, skip_days=1)
    assert scores.iloc[:4]["A"].isna().all()
    assert scores.iloc[4]["A"] == pytest.approx(120.0 / 100.0 - 1.0)
    assert scores.iloc[5]["A"] == pytest.approx(130.0 / 105.0 - 1.0)


def test_strict_no_lookahead_invariance(synthetic_market):
    """Mutating future prices strictly after signal date t must leave signal(t),
    weights(t), and backtest returns through (t + execution_lag_days) bit-for-bit identical.
    """
    prices, returns, _ = synthetic_market
    sectors = [c for c in prices.columns if c != "SPY"]
    sec_prices = prices[sectors]
    sec_returns = returns[sectors]

    rebal_dates = get_rebalance_dates(sec_prices.index, frequency="M")
    # Pick a mid-sample signal date after warm-up
    cutoff_idx = 20
    t_signal = rebal_dates[cutoff_idx]
    t_pos = sec_prices.index.get_loc(t_signal)
    t_exec = sec_prices.index[t_pos + 1]  # 1-day execution lag

    # Baseline run
    scores_base = compute_momentum_scores(sec_prices, lookback_days=252, skip_days=21)
    weights_base = build_momentum_target_weights(scores_base, rebal_dates, top_k=3)
    bt_base = run_backtest(
        name="base",
        returns=sec_returns,
        target_weights=weights_base,
        execution_lag_days=1,
        cost_bps=10.0,
        eval_start=sec_prices.index[270],
        eval_end=sec_prices.index[-1],
    )

    # Corrupt all prices strictly after t_signal
    corrupted_prices = sec_prices.copy()
    corrupted_prices.loc[corrupted_prices.index > t_signal, :] *= 3.7
    corrupted_prices.loc[corrupted_prices.index > t_signal, "XLE"] *= 0.1
    corrupted_returns = corrupted_prices.pct_change().dropna()

    scores_mut = compute_momentum_scores(corrupted_prices, lookback_days=252, skip_days=21)
    weights_mut = build_momentum_target_weights(scores_mut, rebal_dates, top_k=3)
    bt_mut = run_backtest(
        name="mut",
        returns=corrupted_returns,
        target_weights=weights_mut,
        execution_lag_days=1,
        cost_bps=10.0,
        eval_start=sec_prices.index[270],
        eval_end=sec_prices.index[-1],
    )

    # 1. Scores on and before t_signal are identical
    pd.testing.assert_frame_equal(scores_base.loc[:t_signal], scores_mut.loc[:t_signal])

    # 2. Target weights decided on and before t_signal are identical
    pd.testing.assert_frame_equal(weights_base.loc[:t_signal], weights_mut.loc[:t_signal])

    # 3. Portfolio weights used up through t_exec (next day) are identical
    pd.testing.assert_frame_equal(
        bt_base.daily_weights.loc[:t_exec], bt_mut.daily_weights.loc[:t_exec]
    )
    # And daily returns up through t_signal are identical
    pd.testing.assert_series_equal(
        bt_base.net_returns.loc[:t_signal],
        bt_mut.net_returns.loc[:t_signal],
        check_names=False,
    )


def test_regime_labels_are_strictly_lagged(synthetic_market):
    """Mutating SPY price on day t must NOT alter day t's regime classification."""
    prices, returns, _ = synthetic_market
    spy_p = prices["SPY"]
    spy_r = returns["SPY"]
    base_regimes = classify_regimes(spy_p, spy_r, sma_window=200, vol_window=63)

    t_check = spy_p.index[400]
    mut_p = spy_p.copy()
    mut_p.loc[t_check:] *= 0.25
    mut_r = mut_p.pct_change().dropna()
    mut_regimes = classify_regimes(mut_p, mut_r, sma_window=200, vol_window=63)

    assert base_regimes.loc[t_check, "trend_regime"] == mut_regimes.loc[t_check, "trend_regime"]
    assert base_regimes.loc[t_check, "vol_regime"] == mut_regimes.loc[t_check, "vol_regime"]


def test_deterministic_tie_breaking():
    row = pd.Series({"XLU": 0.10, "XLB": 0.10, "XLE": 0.10, "XLK": 0.25})
    ranked = rank_scores_cross_sectionally(row)
    assert ranked == ["XLK", "XLB", "XLE", "XLU"]
