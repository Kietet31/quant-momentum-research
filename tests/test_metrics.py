"""Unit tests for CAGR, volatility, Sharpe, Sortino, drawdown, and CAPM/HAC regressions."""

from __future__ import annotations

import math

import numpy as np
import pandas as pd
import pytest

from quant_momentum.metrics import compute_drawdown_stats, compute_performance_metrics


def test_exact_metrics_on_known_series():
    dates = pd.bdate_range("2023-01-02", periods=252)
    # Alternating +2% and -1% daily returns
    rets = pd.Series(np.where(np.arange(252) % 2 == 0, 0.02, -0.01), index=dates)
    rf = pd.Series(0.0, index=dates)
    m = compute_performance_metrics(rets, rf, initial_capital=10000.0)

    expected_cum = ((1.02 * 0.99) ** 126) - 1.0
    assert m["cumulative_return"] == pytest.approx(expected_cum, rel=1e-12)
    assert m["cagr"] == pytest.approx(expected_cum, rel=1e-12)  # exact 252 trading days = 1 yr
    expected_vol = rets.std(ddof=1) * math.sqrt(252.0)
    assert m["annualized_vol"] == pytest.approx(expected_vol, rel=1e-12)
    expected_sharpe = (rets.mean() * 252.0) / expected_vol
    assert m["sharpe_ratio"] == pytest.approx(expected_sharpe, rel=1e-12)


def test_drawdown_and_unrecovered_duration():
    dates = pd.bdate_range("2024-01-01", periods=5)
    # Wealth path: 1.10 -> 1.21 -> 0.968 (-20% from 1.21) -> 1.05 -> 1.05 (unrecovered)
    rets = pd.Series([0.10, 0.10, -0.20, 0.05, 0.00], index=dates)
    dd = compute_drawdown_stats(rets)
    assert dd["max_drawdown"] == pytest.approx(-0.20, rel=1e-12)
    assert dd["max_dd_peak_date"] == dates[1].strftime("%Y-%m-%d")
    assert dd["max_dd_trough_date"] == dates[2].strftime("%Y-%m-%d")
    assert dd["max_dd_recovery_date"] == "Unrecovered"
    assert dd["max_dd_duration_trading_days"] == 3


def test_capm_regression_identity_and_known_linear_relationship():
    dates = pd.bdate_range("2020-01-01", periods=500)
    rng = np.random.default_rng(7)
    bench = pd.Series(rng.normal(0.0004, 0.01, size=500), index=dates)
    rf = pd.Series(0.0001, index=dates)

    # Identical series -> beta = 1, alpha = 0, R^2 = 1
    m_id = compute_performance_metrics(bench, rf, benchmark_returns=bench)
    reg_id = m_id["benchmark_comparison"]
    assert reg_id["beta"] == pytest.approx(1.0, abs=1e-10)
    assert reg_id["alpha_annualized"] == pytest.approx(0.0, abs=1e-10)
    assert reg_id["r_squared"] == pytest.approx(1.0, abs=1e-10)

    # Portfolio excess = 0.05/252 + 0.5 * bench_excess -> alpha_ann = 5%, beta = 0.5
    port = rf + (0.05 / 252.0) + 0.5 * (bench - rf)
    m_lin = compute_performance_metrics(port, rf, benchmark_returns=bench)
    reg_lin = m_lin["benchmark_comparison"]
    assert reg_lin["beta"] == pytest.approx(0.5, abs=1e-10)
    assert reg_lin["alpha_annualized"] == pytest.approx(0.05, abs=1e-10)
    assert reg_lin["r_squared"] == pytest.approx(1.0, abs=1e-10)
