"""Tests for portfolio weights, rebalancing calendar, and baseline construction."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from quant_momentum.portfolio import (
    build_buy_and_hold_weights,
    build_equal_weight_target_weights,
    build_long_short_spread_weights,
    build_momentum_target_weights,
)
from quant_momentum.signals import compute_momentum_scores, get_rebalance_dates


def test_momentum_weights_sum_and_cardinality(synthetic_market):
    prices, _, _ = synthetic_market
    sectors = [c for c in prices.columns if c != "SPY"]
    scores = compute_momentum_scores(prices[sectors], lookback_days=252, skip_days=21)
    rebal = get_rebalance_dates(prices.index, frequency="M")
    w = build_momentum_target_weights(scores, rebal, top_k=3)

    assert np.allclose(w.sum(axis=1), 1.0)
    assert ((w > 0).sum(axis=1) == 3).all()
    assert np.allclose(w[w > 0].fillna(0.0).max(axis=1), 1.0 / 3.0)


def test_equal_weight_and_buy_and_hold():
    sectors = ["A", "B", "C", "D"]
    rebal = pd.bdate_range("2022-01-31", periods=3, freq="BME")
    ew = build_equal_weight_target_weights(sectors, rebal)
    assert np.allclose(ew.to_numpy(), 0.25)

    bh = build_buy_and_hold_weights(["A", "B", "SPY"], "SPY", rebal[0])
    assert len(bh) == 1
    assert bh.iloc[0]["SPY"] == 1.0
    assert bh.iloc[0]["A"] == 0.0


def test_long_short_weights_are_dollar_neutral(synthetic_market):
    prices, _, _ = synthetic_market
    sectors = [c for c in prices.columns if c != "SPY"]
    scores = compute_momentum_scores(prices[sectors], lookback_days=252, skip_days=21)
    rebal = get_rebalance_dates(prices.index, frequency="Q")
    ls_w = build_long_short_spread_weights(scores, rebal, top_k=3)

    assert np.allclose(ls_w.sum(axis=1), 0.0)
    assert np.allclose(ls_w.abs().sum(axis=1), 2.0)
    assert ((ls_w > 0).sum(axis=1) == 3).all()
    assert ((ls_w < 0).sum(axis=1) == 3).all()


def test_rebalance_dates_are_month_ends(synthetic_market):
    prices, _, _ = synthetic_market
    m_dates = get_rebalance_dates(prices.index, frequency="M")
    # Every returned date must be the max date in its (year, month) group
    grouped = pd.Series(prices.index, index=prices.index).groupby(prices.index.to_period("M")).max()
    assert list(m_dates) == list(grouped.sort_values().values)
