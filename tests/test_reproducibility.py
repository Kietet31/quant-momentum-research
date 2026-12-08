"""Reproducibility test ensuring repeated pipeline runs yield bit-for-bit identical outputs."""

from __future__ import annotations

import pandas as pd

from quant_momentum.analysis import run_full_analysis
from quant_momentum.config import ResearchConfig


def test_full_analysis_is_deterministic(tmp_path, synthetic_market):
    prices, returns, rf = synthetic_market
    sectors = [c for c in prices.columns if c != "SPY"]

    def _make_cfg(sub_dir: str) -> ResearchConfig:
        base = tmp_path / sub_dir
        return ResearchConfig(
            title="Test Reproducibility",
            initial_capital=10000.0,
            sectors=sectors,
            benchmark="SPY",
            data_start=prices.index[0].strftime("%Y-%m-%d"),
            data_end=prices.index[-1].strftime("%Y-%m-%d"),
            eval_start=prices.index[270].strftime("%Y-%m-%d"),
            eval_end=prices.index[-1].strftime("%Y-%m-%d"),
            in_sample_start=prices.index[270].strftime("%Y-%m-%d"),
            in_sample_end=prices.index[550].strftime("%Y-%m-%d"),
            out_of_sample_start=prices.index[551].strftime("%Y-%m-%d"),
            out_of_sample_end=prices.index[-1].strftime("%Y-%m-%d"),
            lookback_days=252,
            skip_days=21,
            top_k=3,
            rebalance_frequency="M",
            execution_lag_days=1,
            cost_bps=10.0,
            sma_window=200,
            vol_window=63,
            vol_threshold=0.20,
            cost_bps_grid=[0.0, 10.0],
            lookback_skip_grid=[(252, 21), (126, 21)],
            top_k_grid=[3],
            rebalance_lag_grid=[("M", 1)],
            raw_dir=base / "raw",
            processed_dir=base / "processed",
            figures_dir=base / "figures",
            results_dir=base / "results",
        )

    res1 = run_full_analysis(_make_cfg("run1"), prices, returns, rf)
    res2 = run_full_analysis(_make_cfg("run2"), prices, returns, rf)

    pd.testing.assert_frame_equal(res1["equity"], res2["equity"])
    pd.testing.assert_frame_equal(res1["momentum_weights"], res2["momentum_weights"])
    assert res1["summary"]["periods"] == res2["summary"]["periods"]
