"""Hand-verified backtest accounting, weight drift, transaction cost, and benchmark tests."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from quant_momentum.backtest import run_backtest
from quant_momentum.portfolio import build_buy_and_hold_weights


def test_hand_calculated_drift_lag_and_cost():
    """Verify exact 4-day backtest with 1-day lag, weight drift, and 50 bps cost."""
    dates = pd.bdate_range("2024-01-02", periods=4)
    # Asset A and B returns:
    # Day 0 (2024-01-02): A=+10%, B=0%
    # Day 1 (2024-01-03): A=0%, B=+20%
    # Day 2 (2024-01-04): A=+5%, B=-5%
    # Day 3 (2024-01-05): A=-2%, B=+4%
    returns = pd.DataFrame(
        {
            "A": [0.10, 0.00, 0.05, -0.02],
            "B": [0.00, 0.20, -0.05, 0.04],
        },
        index=dates,
    )
    # Signal 0 at Day 0 -> Target A=1.0, B=0.0 (initial entry at Day 0 with lag 0 or Day 1 with lag 1;
    # let's set Signal 0 at Day 0 with lag=0? Wait: test lag=1 using Signal 0 at Day 0 -> exec Day 1?
    # Let's include an init signal on Day 0? Better: test initial entry on Day 0 from signal on Day 0,
    # and Signal 1 on Day 1 -> exec Day 2 (lag=1) switching 100% to B!)
    targets = pd.DataFrame(
        {
            "A": [1.0, 0.0],
            "B": [0.0, 1.0],
        },
        index=pd.DatetimeIndex([dates[0], dates[1]], name="signal_date"),
    )
    # Wait: with execution_lag_days=1, dates[0] maps to exec dates[1].
    # Let's have signal_date = dates[0] (exec Day 1) and signal_date = dates[1] (exec Day 2),
    # starting eval at dates[1]!
    targets = pd.DataFrame(
        {
            "A": [1.0, 0.0],
            "B": [0.0, 1.0],
        },
        index=pd.DatetimeIndex([dates[0], dates[1]], name="signal_date"),
    )

    res = run_backtest(
        name="hand",
        returns=returns,
        target_weights=targets,
        execution_lag_days=1,
        cost_bps=50.0,  # 0.0050 per dollar traded
        eval_start=dates[1],
        eval_end=dates[3],
        initial_capital=1000.0,
    )

    # Day 1 (eval idx 0): initial entry into [1, 0], cost = 0.005 * 1.0 = 0.005
    # gross_ret = 1*0 + 0*0.2 = 0.0 -> net_ret = (1+0)*(1-0.005)-1 = -0.005
    assert res.gross_returns.iloc[0] == pytest.approx(0.0)
    assert res.transaction_cost.iloc[0] == pytest.approx(0.005)
    assert res.net_returns.iloc[0] == pytest.approx(-0.005)

    # Day 2 (eval idx 1): prior weights [1, 0] earn A=+5% -> gross_ret = 0.05
    # drifted weights = [1*(1.05)/1.05, 0] = [1, 0].
    # Signal from dates[1] executes at dates[2] close -> target [0, 1].
    # two-way turnover = |0-1| + |1-0| = 2.0, one-way = 1.0, cost = 0.005 * 2.0 = 0.01
    # net_ret = (1.05)*(1 - 0.01) - 1 = 0.0395
    assert res.gross_returns.iloc[1] == pytest.approx(0.05)
    assert res.two_way_turnover.iloc[1] == pytest.approx(2.0)
    assert res.one_way_turnover.iloc[1] == pytest.approx(1.0)
    assert res.transaction_cost.iloc[1] == pytest.approx(0.01)
    assert res.net_returns.iloc[1] == pytest.approx(1.05 * 0.99 - 1.0)

    # Day 3 (eval idx 2): holds [0, 1], earns B=+4% -> gross = net = 0.04
    assert res.gross_returns.iloc[2] == pytest.approx(0.04)
    assert res.net_returns.iloc[2] == pytest.approx(0.04)
    assert res.net_equity.iloc[-1] == pytest.approx(
        1000.0 * (1.0 - 0.005) * (1.05 * 0.99) * 1.04
    )


def test_zero_cost_equals_gross(synthetic_market):
    prices, returns, _ = synthetic_market
    sectors = [c for c in prices.columns if c != "SPY"]
    targets = pd.DataFrame(1.0 / len(sectors), index=prices.index[::21], columns=sectors)
    res = run_backtest(
        name="zero_cost",
        returns=returns[sectors],
        target_weights=targets,
        execution_lag_days=1,
        cost_bps=0.0,
        eval_start=returns.index[25],
        eval_end=returns.index[-1],
    )
    pd.testing.assert_series_equal(res.gross_returns, res.net_returns, check_names=False)
    assert (res.transaction_cost == 0.0).all()


def test_spy_buy_and_hold_matches_price_ratio(synthetic_market):
    prices, returns, _ = synthetic_market
    eval_start = returns.index[10]
    eval_end = returns.index[-1]
    targets = build_buy_and_hold_weights(list(prices.columns), "SPY", eval_start)
    res = run_backtest(
        name="SPY",
        returns=returns,
        target_weights=targets,
        execution_lag_days=0,
        cost_bps=0.0,
        eval_start=eval_start,
        eval_end=eval_end,
        initial_capital=10000.0,
    )
    # Compounded return from eval_start through eval_end equals P[eval_end] / P[prev_day] - 1
    prev_day = prices.index[prices.index.get_loc(eval_start) - 1]
    expected_cum = float(prices.loc[eval_end, "SPY"] / prices.loc[prev_day, "SPY"] - 1.0)
    actual_cum = float((1.0 + res.net_returns).prod() - 1.0)
    assert actual_cum == pytest.approx(expected_cum, rel=1e-12)
