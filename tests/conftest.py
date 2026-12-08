"""Shared deterministic synthetic fixtures for unit and look-ahead tests."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest


@pytest.fixture
def synthetic_market() -> tuple[pd.DataFrame, pd.DataFrame, pd.Series]:
    """Create 800 business days of deterministic synthetic ETF prices and RF series."""
    dates = pd.bdate_range("2020-01-01", periods=800)
    rng = np.random.default_rng(42)
    tickers = ["XLB", "XLE", "XLF", "XLI", "XLK", "XLP", "XLU", "XLV", "XLY", "SPY"]

    # Deliberately give distinct drifts so momentum rankings vary predictably
    drifts = np.array([0.0002, 0.0005, 0.0001, 0.0003, 0.0007, 0.00015, 0.00005, 0.0004, 0.00035, 0.0003])
    rets = rng.normal(loc=drifts, scale=0.011, size=(len(dates), len(tickers)))
    prices_arr = 100.0 * np.cumprod(1.0 + rets, axis=0)
    prices = pd.DataFrame(prices_arr, index=dates, columns=tickers)
    prices.index.name = "date"
    returns = prices.pct_change().dropna()
    rf = pd.Series(0.02 / 252.0, index=returns.index, name="RF")
    return prices, returns, rf
