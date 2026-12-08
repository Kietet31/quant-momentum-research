"""Tests for data integrity, validation guards, and RF alignment."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from quant_momentum.data import align_risk_free_rate, validate_price_data


def test_validate_price_data_accepts_clean_data(synthetic_market):
    prices, _, _ = synthetic_market
    summary = validate_price_data(prices, expected_tickers=list(prices.columns))
    assert summary["n_rows"] == len(prices)
    assert summary["n_tickers"] == prices.shape[1]


def test_validate_price_data_rejects_nans(synthetic_market):
    prices, _, _ = synthetic_market
    bad = prices.copy()
    bad.iloc[10, 0] = np.nan
    with pytest.raises(ValueError, match="missing values"):
        validate_price_data(bad)


def test_validate_price_data_rejects_non_positive_prices(synthetic_market):
    prices, _, _ = synthetic_market
    bad = prices.copy()
    bad.iloc[5, 2] = 0.0
    with pytest.raises(ValueError, match="zero or negative"):
        validate_price_data(bad)


def test_validate_price_data_rejects_unsorted_and_duplicate_dates(synthetic_market):
    prices, _, _ = synthetic_market
    unsorted = prices.iloc[::-1]
    with pytest.raises(ValueError, match="strictly increasing"):
        validate_price_data(unsorted)

    dup = pd.concat([prices.iloc[:5], prices.iloc[4:10]])
    with pytest.raises(ValueError, match="strictly increasing|duplicate"):
        validate_price_data(dup)


def test_validate_price_data_rejects_missing_ticker(synthetic_market):
    prices, _, _ = synthetic_market
    with pytest.raises(ValueError, match="Missing expected tickers"):
        validate_price_data(prices, expected_tickers=[*prices.columns, "MISSING_ETF"])


def test_align_risk_free_rate_fills_rare_holidays():
    dates = pd.bdate_range("2022-01-03", periods=10)
    rf_df = pd.DataFrame({"RF": 0.0001}, index=dates.drop(dates[3]))
    aligned, missing_cnt = align_risk_free_rate(rf_df, dates)
    assert missing_cnt == 1
    assert len(aligned) == len(dates)
    assert not aligned.isna().any()
    assert aligned.iloc[3] == pytest.approx(0.0001)
