"""End-to-end empirical research engine: strategies, sub-periods, regimes, attribution, and sensitivity."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from quant_momentum.backtest import BacktestResult, run_backtest
from quant_momentum.config import ResearchConfig
from quant_momentum.metrics import (
    TRADING_DAYS_PER_YEAR,
    classify_regimes,
    compute_drawdown_series,
    compute_performance_metrics,
    compute_regime_metrics,
)
from quant_momentum.portfolio import (
    build_buy_and_hold_weights,
    build_equal_weight_target_weights,
    build_long_short_spread_weights,
    build_momentum_target_weights,
)
from quant_momentum.signals import compute_momentum_scores, get_rebalance_dates


def _compute_breakeven_cost_bps(
    gross_returns: pd.Series,
    two_way_turnover: pd.Series,
    target_cagr: float,
    max_bps: float = 500.0,
) -> float | None:
    """Find one-way cost_bps where strategy Net CAGR equals target_cagr via bisection.

    Because proportional transaction costs do not alter post-rebalance relative asset
    weights, gross_returns and two_way_turnover are invariant to cost_bps.
    """
    g = gross_returns.to_numpy(dtype=float)
    tw = two_way_turnover.to_numpy(dtype=float)
    yrs = float(len(g)) / TRADING_DAYS_PER_YEAR

    def _cagr_at_cost(bps: float) -> float:
        rate = bps / 10000.0
        net = (1.0 + g) * (1.0 - rate * tw) - 1.0
        cum = float(np.prod(1.0 + net) - 1.0)
        return float((1.0 + cum) ** (1.0 / yrs) - 1.0)

    c0 = _cagr_at_cost(0.0)
    if c0 < target_cagr:
        return None
    c_hi = _cagr_at_cost(max_bps)
    if c_hi > target_cagr:
        return None

    lo, hi = 0.0, max_bps
    for _ in range(40):
        mid = 0.5 * (lo + hi)
        if _cagr_at_cost(mid) >= target_cagr:
            lo = mid
        else:
            hi = mid
    return round(0.5 * (lo + hi), 2)


def _summarize_period(
    strat_map: dict[str, tuple[pd.Series, pd.Series | None, pd.Series | None]],
    rf_daily: pd.Series,
    spy_net_returns: pd.Series,
    ew_net_returns: pd.Series,
    start: str,
    end: str,
    initial_capital: float,
) -> dict[str, Any]:
    """Compute metrics for every strategy in a given [start, end] window."""
    s_ts = pd.Timestamp(start)
    e_ts = pd.Timestamp(end)
    spy_sub = spy_net_returns.loc[s_ts:e_ts]
    ew_sub = ew_net_returns.loc[s_ts:e_ts]

    period_out: dict[str, Any] = {}
    for name, (ret_s, turn_s, cost_s) in strat_map.items():
        r_sub = ret_s.loc[s_ts:e_ts]
        t_sub = turn_s.loc[s_ts:e_ts] if turn_s is not None else None
        c_sub = cost_s.loc[s_ts:e_ts] if cost_s is not None else None
        bench = spy_sub if name != "SPY_Net" else None
        m = compute_performance_metrics(
            daily_returns=r_sub,
            rf_daily=rf_daily,
            turnover_series=t_sub,
            cost_series=c_sub,
            benchmark_returns=bench,
            initial_capital=initial_capital,
        )
        # Also include regression vs EW_9_Net for Momentum strategies
        if name.startswith("Momentum"):
            ew_comp = compute_performance_metrics(
                daily_returns=r_sub,
                rf_daily=rf_daily,
                benchmark_returns=ew_sub,
                initial_capital=initial_capital,
            ).get("benchmark_comparison")
            m["ew9_comparison"] = ew_comp
        period_out[name] = m
    return period_out


def _compute_sector_attribution(
    mom_res: BacktestResult,
    ew_res: BacktestResult,
    sector_returns: pd.DataFrame,
    momentum_target_weights: pd.DataFrame,
) -> pd.DataFrame:
    """Compute sector holding frequency, average weight, and return contribution."""
    eval_idx = mom_res.daily_weights.index
    ret_eval = sector_returns.loc[eval_idx]

    # Exact daily additive contribution (w_i,t * r_i,t) summed and annualized
    n_years = float(len(eval_idx)) / TRADING_DAYS_PER_YEAR
    mom_contrib_daily = mom_res.daily_weights * ret_eval
    ew_contrib_daily = ew_res.daily_weights * ret_eval

    # Selection frequency across monthly signal rebalance dates inside evaluation window
    rebal_in_eval = momentum_target_weights.loc[
        momentum_target_weights.index <= eval_idx[-1]
    ]
    # Keep rebalances starting from the initial signal (Dec 2000) through Nov 2025
    rebal_in_eval = rebal_in_eval.iloc[:-1] if len(rebal_in_eval) > 1 else rebal_in_eval

    rows: list[dict[str, Any]] = []
    for ticker in sector_returns.columns:
        sel_freq = float((rebal_in_eval[ticker] > 0.0).mean())
        avg_w = float(mom_res.daily_weights[ticker].mean())
        mom_total_contrib = float(mom_contrib_daily[ticker].sum())
        ew_total_contrib = float(ew_contrib_daily[ticker].sum())
        bh_cagr = float(
            (1.0 + ret_eval[ticker]).prod() ** (1.0 / n_years) - 1.0
        )
        rows.append(
            {
                "ticker": ticker,
                "selection_freq": sel_freq,
                "avg_daily_weight": avg_w,
                "mom_ann_arith_contrib": mom_total_contrib / n_years,
                "ew9_ann_arith_contrib": ew_total_contrib / n_years,
                "active_ann_arith_contrib": (mom_total_contrib - ew_total_contrib) / n_years,
                "sector_buy_hold_cagr": bh_cagr,
            }
        )
    df = pd.DataFrame(rows).sort_values("mom_ann_arith_contrib", ascending=False)
    return df.reset_index(drop=True)


def _compute_annual_returns(
    strat_returns: dict[str, pd.Series],
) -> pd.DataFrame:
    """Compute calendar-year compounded returns for each strategy."""
    df_ret = pd.DataFrame(strat_returns)
    annual = (1.0 + df_ret).groupby(df_ret.index.year).prod() - 1.0
    annual.index.name = "year"
    annual["Mom_Net_vs_SPY"] = annual["Momentum_Net"] - annual["SPY_Net"]
    annual["Mom_Net_vs_EW9"] = annual["Momentum_Net"] - annual["EW_9_Net"]
    return annual.reset_index()


def run_full_analysis(
    config: ResearchConfig,
    prices: pd.DataFrame,
    returns: pd.DataFrame,
    rf_daily: pd.Series,
) -> dict[str, Any]:
    """Execute the primary backtest, benchmarks, regimes, attribution, and sensitivity checks."""
    config.results_dir.mkdir(parents=True, exist_ok=True)

    sector_prices = prices[config.sectors]
    sector_returns = returns[config.sectors]
    spy_prices = prices[config.benchmark]
    spy_returns = returns[config.benchmark]

    # 1. Signals and target weights
    scores = compute_momentum_scores(
        sector_prices,
        lookback_days=config.lookback_days,
        skip_days=config.skip_days,
    )
    rebal_dates = get_rebalance_dates(sector_prices.index, frequency=config.rebalance_frequency)

    mom_targets = build_momentum_target_weights(scores, rebal_dates, top_k=config.top_k)
    ew_targets = build_equal_weight_target_weights(config.sectors, mom_targets.index)
    spy_targets = build_buy_and_hold_weights(
        config.all_tickers,
        config.benchmark,
        start_date=pd.Timestamp(config.eval_start),
    )
    ls_targets = build_long_short_spread_weights(scores, rebal_dates, top_k=config.top_k)

    # 2. Primary backtests
    mom_res = run_backtest(
        name="Momentum",
        returns=sector_returns,
        target_weights=mom_targets,
        execution_lag_days=config.execution_lag_days,
        cost_bps=config.cost_bps,
        eval_start=config.eval_start,
        eval_end=config.eval_end,
        initial_capital=config.initial_capital,
    )
    ew_res = run_backtest(
        name="EW_9",
        returns=sector_returns,
        target_weights=ew_targets,
        execution_lag_days=config.execution_lag_days,
        cost_bps=config.cost_bps,
        eval_start=config.eval_start,
        eval_end=config.eval_end,
        initial_capital=config.initial_capital,
    )
    spy_res = run_backtest(
        name="SPY",
        returns=returns[config.all_tickers],
        target_weights=spy_targets,
        execution_lag_days=0,
        cost_bps=config.cost_bps,
        eval_start=config.eval_start,
        eval_end=config.eval_end,
        initial_capital=config.initial_capital,
    )
    ls_res = run_backtest(
        name="LS_Top3_Bot3",
        returns=sector_returns,
        target_weights=ls_targets,
        execution_lag_days=config.execution_lag_days,
        cost_bps=config.cost_bps,
        eval_start=config.eval_start,
        eval_end=config.eval_end,
        initial_capital=config.initial_capital,
        long_short_spread=True,
    )

    strat_map = {
        "Momentum_Gross": (mom_res.gross_returns, mom_res.one_way_turnover, None),
        "Momentum_Net": (mom_res.net_returns, mom_res.one_way_turnover, mom_res.transaction_cost),
        "EW_9_Net": (ew_res.net_returns, ew_res.one_way_turnover, ew_res.transaction_cost),
        "SPY_Net": (spy_res.net_returns, spy_res.one_way_turnover, spy_res.transaction_cost),
        "LS_Top3_Bot3_Net": (ls_res.net_returns, ls_res.one_way_turnover, ls_res.transaction_cost),
    }

    periods = {
        "full_sample": (config.eval_start, config.eval_end),
        "in_sample": (config.in_sample_start, config.in_sample_end),
        "out_of_sample": (config.out_of_sample_start, config.out_of_sample_end),
    }
    period_metrics = {
        p_name: _summarize_period(
            strat_map=strat_map,
            rf_daily=rf_daily,
            spy_net_returns=spy_res.net_returns,
            ew_net_returns=ew_res.net_returns,
            start=p_start,
            end=p_end,
            initial_capital=config.initial_capital,
        )
        for p_name, (p_start, p_end) in periods.items()
    }

    # 3. Market-regime analysis (strictly 1-day-lagged regimes)
    regimes_df = classify_regimes(
        spy_prices=spy_prices,
        spy_returns=spy_returns,
        sma_window=config.sma_window,
        vol_window=config.vol_window,
        vol_threshold=config.vol_threshold,
    ).loc[mom_res.net_returns.index]

    regime_strats = {
        "Momentum_Gross": mom_res.gross_returns,
        "Momentum_Net": mom_res.net_returns,
        "EW_9_Net": ew_res.net_returns,
        "SPY_Net": spy_res.net_returns,
    }
    regime_trend = compute_regime_metrics(
        regime_strats, rf_daily, regimes_df["trend_regime"], "Trend"
    )
    regime_vol = compute_regime_metrics(
        regime_strats, rf_daily, regimes_df["vol_regime"], "Volatility"
    )
    regime_metrics_df = pd.concat([regime_trend, regime_vol], ignore_index=True)

    # 4. Attribution (sector & annual)
    sector_attr_df = _compute_sector_attribution(mom_res, ew_res, sector_returns, mom_targets)
    annual_df = _compute_annual_returns(regime_strats)

    # 5. Pre-declared sensitivity analysis: transaction costs
    cost_rows: list[dict[str, Any]] = []
    for bps in config.cost_bps_grid:
        m_bps = run_backtest(
            name=f"Mom_{bps}",
            returns=sector_returns,
            target_weights=mom_targets,
            execution_lag_days=config.execution_lag_days,
            cost_bps=bps,
            eval_start=config.eval_start,
            eval_end=config.eval_end,
            initial_capital=config.initial_capital,
        )
        ew_bps = run_backtest(
            name=f"EW_{bps}",
            returns=sector_returns,
            target_weights=ew_targets,
            execution_lag_days=config.execution_lag_days,
            cost_bps=bps,
            eval_start=config.eval_start,
            eval_end=config.eval_end,
            initial_capital=config.initial_capital,
        )
        for p_name, (p_start, p_end) in periods.items():
            s_ts, e_ts = pd.Timestamp(p_start), pd.Timestamp(p_end)
            mm = compute_performance_metrics(
                m_bps.net_returns.loc[s_ts:e_ts],
                rf_daily,
                m_bps.one_way_turnover.loc[s_ts:e_ts],
                m_bps.transaction_cost.loc[s_ts:e_ts],
                initial_capital=config.initial_capital,
            )
            em = compute_performance_metrics(
                ew_bps.net_returns.loc[s_ts:e_ts],
                rf_daily,
                ew_bps.one_way_turnover.loc[s_ts:e_ts],
                ew_bps.transaction_cost.loc[s_ts:e_ts],
                initial_capital=config.initial_capital,
            )
            cost_rows.append(
                {
                    "period": p_name,
                    "cost_bps": bps,
                    "mom_cagr": mm["cagr"],
                    "mom_sharpe": mm["sharpe_ratio"],
                    "mom_max_dd": mm["max_drawdown"],
                    "mom_cost_drag_bps": mm["ann_cost_drag_bps"],
                    "ew9_cagr": em["cagr"],
                    "ew9_sharpe": em["sharpe_ratio"],
                    "cagr_diff_vs_ew9": mm["cagr"] - em["cagr"],
                }
            )
    sensitivity_costs_df = pd.DataFrame(cost_rows)

    spy_full_cagr = period_metrics["full_sample"]["SPY_Net"]["cagr"]
    ew9_full_cagr = period_metrics["full_sample"]["EW_9_Net"]["cagr"]
    breakeven_vs_spy = _compute_breakeven_cost_bps(
        mom_res.gross_returns,
        mom_res.two_way_turnover,
        target_cagr=spy_full_cagr,
    )
    breakeven_vs_ew9 = _compute_breakeven_cost_bps(
        mom_res.gross_returns,
        mom_res.two_way_turnover,
        target_cagr=ew9_full_cagr,
    )

    # 6. Pre-declared sensitivity analysis: lookback/skip, top_k, rebalance/lag
    param_rows: list[dict[str, Any]] = []

    def _eval_variant(label: str, group: str, lb: int, sk: int, k: int, freq: str, lag: int) -> None:
        sc = compute_momentum_scores(sector_prices, lookback_days=lb, skip_days=sk)
        rb = get_rebalance_dates(sector_prices.index, frequency=freq)
        tw = build_momentum_target_weights(sc, rb, top_k=k)
        res = run_backtest(
            name=label,
            returns=sector_returns,
            target_weights=tw,
            execution_lag_days=lag,
            cost_bps=config.cost_bps,
            eval_start=config.eval_start,
            eval_end=config.eval_end,
            initial_capital=config.initial_capital,
        )
        for p_name, (p_start, p_end) in periods.items():
            s_ts, e_ts = pd.Timestamp(p_start), pd.Timestamp(p_end)
            m = compute_performance_metrics(
                res.net_returns.loc[s_ts:e_ts],
                rf_daily,
                res.one_way_turnover.loc[s_ts:e_ts],
                res.transaction_cost.loc[s_ts:e_ts],
                initial_capital=config.initial_capital,
            )
            param_rows.append(
                {
                    "group": group,
                    "variant": label,
                    "period": p_name,
                    "lookback": lb,
                    "skip": sk,
                    "top_k": k,
                    "freq": freq,
                    "lag_days": lag,
                    "cagr": m["cagr"],
                    "ann_vol": m["annualized_vol"],
                    "sharpe": m["sharpe_ratio"],
                    "max_dd": m["max_drawdown"],
                    "ann_turnover": m["ann_one_way_turnover"],
                }
            )

    for lb, sk in config.lookback_skip_grid:
        _eval_variant(f"LB={lb}, Skip={sk}", "lookback_skip", lb, sk, config.top_k, config.rebalance_frequency, config.execution_lag_days)
    for k in config.top_k_grid:
        _eval_variant(f"Top-K={k}", "top_k", config.lookback_days, config.skip_days, k, config.rebalance_frequency, config.execution_lag_days)
    for freq, lag in config.rebalance_lag_grid:
        _eval_variant(f"Freq={freq}, Lag={lag}d", "rebalance_lag", config.lookback_days, config.skip_days, config.top_k, freq, lag)

    sensitivity_params_df = pd.DataFrame(param_rows)

    # 7. Persist all structured results
    equity_df = pd.DataFrame(
        {
            "Momentum_Gross": mom_res.gross_equity,
            "Momentum_Net": mom_res.net_equity,
            "EW_9_Net": ew_res.net_equity,
            "SPY_Net": spy_res.net_equity,
            "LS_Top3_Bot3_Net": ls_res.net_equity,
        }
    )
    drawdown_df = pd.DataFrame(
        {
            "Momentum_Gross": compute_drawdown_series(mom_res.gross_returns),
            "Momentum_Net": compute_drawdown_series(mom_res.net_returns),
            "EW_9_Net": compute_drawdown_series(ew_res.net_returns),
            "SPY_Net": compute_drawdown_series(spy_res.net_returns),
        }
    )
    daily_strat_df = pd.DataFrame(
        {
            "Momentum_Gross": mom_res.gross_returns,
            "Momentum_Net": mom_res.net_returns,
            "EW_9_Net": ew_res.net_returns,
            "SPY_Net": spy_res.net_returns,
            "LS_Top3_Bot3_Net": ls_res.net_returns,
            "Mom_OneWay_Turnover": mom_res.one_way_turnover,
            "Mom_Cost": mom_res.transaction_cost,
            "EW9_OneWay_Turnover": ew_res.one_way_turnover,
            "EW9_Cost": ew_res.transaction_cost,
        }
    )

    equity_df.to_csv(config.results_dir / "equity_curves.csv")
    drawdown_df.to_csv(config.results_dir / "drawdowns.csv")
    daily_strat_df.to_csv(config.results_dir / "daily_returns_strategies.csv")
    mom_res.daily_weights.to_csv(config.results_dir / "momentum_weights.csv")
    mom_res.rebalance_log.to_csv(config.results_dir / "momentum_rebalance_log.csv", index=False)
    regimes_df.to_csv(config.results_dir / "daily_regimes.csv")
    regime_metrics_df.to_csv(config.results_dir / "regime_metrics.csv", index=False)
    sector_attr_df.to_csv(config.results_dir / "sector_attribution.csv", index=False)
    annual_df.to_csv(config.results_dir / "annual_returns.csv", index=False)
    sensitivity_costs_df.to_csv(config.results_dir / "sensitivity_costs.csv", index=False)
    sensitivity_params_df.to_csv(config.results_dir / "sensitivity_params.csv", index=False)

    summary_payload: dict[str, Any] = {
        "config": {
            "title": config.title,
            "sectors": config.sectors,
            "benchmark": config.benchmark,
            "eval_start": config.eval_start,
            "eval_end": config.eval_end,
            "in_sample": [config.in_sample_start, config.in_sample_end],
            "out_of_sample": [config.out_of_sample_start, config.out_of_sample_end],
            "lookback_days": config.lookback_days,
            "skip_days": config.skip_days,
            "top_k": config.top_k,
            "rebalance_frequency": config.rebalance_frequency,
            "execution_lag_days": config.execution_lag_days,
            "cost_bps": config.cost_bps,
        },
        "periods": period_metrics,
        "breakeven_cost_bps": {
            "vs_SPY_Net": breakeven_vs_spy,
            "vs_EW_9_Net": breakeven_vs_ew9,
        },
    }
    (config.results_dir / "summary_metrics.json").write_text(
        json.dumps(summary_payload, indent=2),
        encoding="utf-8",
    )

    return {
        "summary": summary_payload,
        "equity": equity_df,
        "drawdowns": drawdown_df,
        "daily_strategies": daily_strat_df,
        "momentum_weights": mom_res.daily_weights,
        "regimes_daily": regimes_df,
        "regime_metrics": regime_metrics_df,
        "sector_attribution": sector_attr_df,
        "annual_returns": annual_df,
        "sensitivity_costs": sensitivity_costs_df,
        "sensitivity_params": sensitivity_params_df,
    }
