"""Performance, drawdown, factor-regression, and market-regime metrics."""

from __future__ import annotations

import math
from typing import Any

import numpy as np
import pandas as pd
from scipy import stats

TRADING_DAYS_PER_YEAR = 252.0


def compute_drawdown_series(returns: pd.Series) -> pd.Series:
    """Compute percentage drawdown series from daily simple returns."""
    wealth = (1.0 + returns).cumprod()
    # Include unit initial capital before day 1 so day-1 losses also register as drawdowns.
    peak = wealth.cummax().clip(lower=1.0)
    dd = wealth / peak - 1.0
    dd.name = "drawdown"
    return dd


def compute_drawdown_stats(returns: pd.Series) -> dict[str, Any]:
    """Compute maximum drawdown and peak/trough/recovery durations."""
    if returns.empty:
        raise ValueError("Cannot compute drawdown stats on empty series")

    wealth = (1.0 + returns).cumprod()
    running_peak = wealth.cummax().clip(lower=1.0)
    dd = wealth / running_peak - 1.0

    trough_date = dd.idxmin()
    max_dd = float(dd.loc[trough_date])

    # Peak date is the last date prior to or at trough where running_peak reached its trough-time level
    peak_val = float(running_peak.loc[trough_date])
    pre_trough = wealth.loc[:trough_date]
    at_peak = pre_trough[np.isclose(pre_trough.to_numpy(), peak_val, rtol=0.0, atol=1e-12)]
    peak_date = at_peak.index[-1] if not at_peak.empty else returns.index[0]

    # Longest underwater duration across the entire sample
    underwater = dd < -1e-12
    max_dur_days = 0
    max_dur_cal_days = 0
    cur_start_pos: int | None = None
    dates = returns.index
    for pos, is_uw in enumerate(underwater.to_numpy()):
        if is_uw:
            if cur_start_pos is None:
                cur_start_pos = pos
        else:
            if cur_start_pos is not None:
                dur_td = pos - cur_start_pos
                dur_cal = int((dates[pos] - dates[cur_start_pos]).days)
                max_dur_days = max(max_dur_days, dur_td)
                max_dur_cal_days = max(max_dur_cal_days, dur_cal)
                cur_start_pos = None
    if cur_start_pos is not None:
        dur_td = len(dates) - cur_start_pos
        dur_cal = int((dates[-1] - dates[cur_start_pos]).days)
        max_dur_days = max(max_dur_days, dur_td)
        max_dur_cal_days = max(max_dur_cal_days, dur_cal)

    # Recovery date for the maximum drawdown trough
    post_trough = wealth.loc[trough_date:]
    recovered = post_trough[post_trough >= peak_val - 1e-12]
    recovery_date = (
        recovered.index[0].strftime("%Y-%m-%d") if not recovered.empty else "Unrecovered"
    )

    return {
        "max_drawdown": max_dd,
        "max_dd_peak_date": peak_date.strftime("%Y-%m-%d"),
        "max_dd_trough_date": trough_date.strftime("%Y-%m-%d"),
        "max_dd_recovery_date": recovery_date,
        "max_dd_duration_trading_days": int(max_dur_days),
        "max_dd_duration_calendar_days": int(max_dur_cal_days),
    }


def newey_west_ols(y: np.ndarray, x: np.ndarray) -> dict[str, float]:
    """Run OLS y = alpha + beta * x + eps with both OLS and Newey-West HAC standard errors."""
    n = len(y)
    if n < 5:
        raise ValueError("Need at least 5 observations for regression")
    X = np.column_stack([np.ones(n), x])
    k = X.shape[1]
    xtx_inv = np.linalg.inv(X.T @ X)
    beta_hat = xtx_inv @ (X.T @ y)
    resid = y - X @ beta_hat

    # R-squared
    ss_res = float(np.sum(resid ** 2))
    ss_tot = float(np.sum((y - np.mean(y)) ** 2))
    r2 = 1.0 - ss_res / ss_tot if ss_tot > 0 else 0.0

    # Classical OLS SE
    s2 = ss_res / float(n - k)
    ols_cov = s2 * xtx_inv
    ols_se = np.sqrt(np.diag(ols_cov))

    # Newey-West (1987) automatic lag truncation L = floor(4 * (n / 100)^(2/9))
    max_lag = int(math.floor(4.0 * ((n / 100.0) ** (2.0 / 9.0))))
    xu = X * resid[:, None]
    omega = xu.T @ xu
    for lag in range(1, max_lag + 1):
        weight = 1.0 - lag / float(max_lag + 1)
        gamma = xu[lag:].T @ xu[:-lag]
        omega = omega + weight * (gamma + gamma.T)

    # Small-sample df adjustment n / (n - k)
    hac_cov = (float(n) / float(n - k)) * (xtx_inv @ omega @ xtx_inv)
    hac_se = np.sqrt(np.maximum(np.diag(hac_cov), 1e-30))

    t_alpha_ols = float(beta_hat[0] / ols_se[0]) if ols_se[0] > 0 else 0.0
    t_alpha_hac = float(beta_hat[0] / hac_se[0]) if hac_se[0] > 0 else 0.0
    p_alpha_ols = float(2.0 * stats.t.sf(abs(t_alpha_ols), df=n - k))
    p_alpha_hac = float(2.0 * stats.t.sf(abs(t_alpha_hac), df=n - k))

    return {
        "alpha_daily": float(beta_hat[0]),
        "alpha_annualized": float(beta_hat[0] * TRADING_DAYS_PER_YEAR),
        "beta": float(beta_hat[1]),
        "r_squared": float(r2),
        "alpha_t_ols": t_alpha_ols,
        "alpha_p_ols": p_alpha_ols,
        "alpha_t_hac": t_alpha_hac,
        "alpha_p_hac": p_alpha_hac,
        "hac_lags": int(max_lag),
    }


def compute_performance_metrics(
    daily_returns: pd.Series,
    rf_daily: pd.Series,
    turnover_series: pd.Series | None = None,
    cost_series: pd.Series | None = None,
    benchmark_returns: pd.Series | None = None,
    initial_capital: float = 10000.0,
) -> dict[str, Any]:
    """Compute comprehensive risk-adjusted performance metrics for a daily return series."""
    r = daily_returns.dropna()
    rf = rf_daily.reindex(r.index).fillna(0.0)
    n_days = len(r)
    if n_days < 2:
        raise ValueError("Need at least 2 observations to compute performance metrics")

    cum_return = float((1.0 + r).prod() - 1.0)
    ending_wealth = float(initial_capital * (1.0 + cum_return))
    years = float(n_days) / TRADING_DAYS_PER_YEAR
    cagr = float((1.0 + cum_return) ** (1.0 / years) - 1.0) if cum_return > -1.0 else -1.0

    ann_vol = float(r.std(ddof=1) * math.sqrt(TRADING_DAYS_PER_YEAR))
    excess = r - rf
    excess_mean_ann = float(excess.mean() * TRADING_DAYS_PER_YEAR)
    excess_vol = float(excess.std(ddof=1) * math.sqrt(TRADING_DAYS_PER_YEAR))
    sharpe_excess = float(excess_mean_ann / excess_vol) if excess_vol > 1e-12 else 0.0

    raw_mean_ann = float(r.mean() * TRADING_DAYS_PER_YEAR)
    sharpe_zero_rf = float(raw_mean_ann / ann_vol) if ann_vol > 1e-12 else 0.0

    downside_diff = np.minimum(excess.to_numpy(dtype=float), 0.0)
    downside_dev = float(np.sqrt(np.mean(downside_diff ** 2)) * math.sqrt(TRADING_DAYS_PER_YEAR))
    sortino = float(excess_mean_ann / downside_dev) if downside_dev > 1e-12 else 0.0

    dd_stats = compute_drawdown_stats(r)
    max_dd = dd_stats["max_drawdown"]
    calmar = float(cagr / abs(max_dd)) if abs(max_dd) > 1e-12 else 0.0

    ann_turnover = (
        float(turnover_series.reindex(r.index).fillna(0.0).sum() / years)
        if turnover_series is not None
        else 0.0
    )
    ann_cost_drag = (
        float(cost_series.reindex(r.index).fillna(0.0).sum() / years)
        if cost_series is not None
        else 0.0
    )

    out: dict[str, Any] = {
        "n_days": int(n_days),
        "years": round(years, 4),
        "start_date": r.index[0].strftime("%Y-%m-%d"),
        "end_date": r.index[-1].strftime("%Y-%m-%d"),
        "cumulative_return": cum_return,
        "ending_wealth": ending_wealth,
        "cagr": cagr,
        "annualized_vol": ann_vol,
        "sharpe_ratio": sharpe_excess,
        "sharpe_zero_rf": sharpe_zero_rf,
        "sortino_ratio": sortino,
        "calmar_ratio": calmar,
        "ann_one_way_turnover": ann_turnover,
        "ann_cost_drag": ann_cost_drag,
        "ann_cost_drag_bps": ann_cost_drag * 10000.0,
        **dd_stats,
    }

    if benchmark_returns is not None:
        b = benchmark_returns.reindex(r.index).dropna()
        common = r.index.intersection(b.index)
        r_c = r.loc[common]
        b_c = b.loc[common]
        rf_c = rf.loc[common]
        active = r_c - b_c
        te = float(active.std(ddof=1) * math.sqrt(TRADING_DAYS_PER_YEAR))
        active_cagr = float((1.0 + r_c).prod() ** (TRADING_DAYS_PER_YEAR / len(common)) - 1.0) - float(
            (1.0 + b_c).prod() ** (TRADING_DAYS_PER_YEAR / len(common)) - 1.0
        )
        ir = float((active.mean() * TRADING_DAYS_PER_YEAR) / te) if te > 1e-12 else 0.0
        reg = newey_west_ols(
            (r_c - rf_c).to_numpy(dtype=float),
            (b_c - rf_c).to_numpy(dtype=float),
        )
        out["benchmark_comparison"] = {
            "active_cagr_spread": active_cagr,
            "tracking_error": te,
            "information_ratio": ir,
            **reg,
        }

    return out


def classify_regimes(
    spy_prices: pd.Series,
    spy_returns: pd.Series,
    sma_window: int = 200,
    vol_window: int = 63,
    vol_threshold: float = 0.20,
) -> pd.DataFrame:
    """Classify daily market trend and volatility regimes using strictly lagged (t-1) data."""
    sma = spy_prices.rolling(window=sma_window, min_periods=sma_window).mean()
    # Lag both price and SMA by 1 day so today's regime label is known before today's return.
    prev_price = spy_prices.shift(1)
    prev_sma = sma.shift(1)
    trend = pd.Series(index=spy_prices.index, dtype="object")
    valid_trend = prev_price.notna() & prev_sma.notna()
    trend.loc[valid_trend] = np.where(
        prev_price.loc[valid_trend] >= prev_sma.loc[valid_trend],
        "Uptrend (SPY >= SMA200)",
        "Downtrend (SPY < SMA200)",
    )

    realized_vol = spy_returns.rolling(window=vol_window, min_periods=vol_window).std(ddof=1) * math.sqrt(
        TRADING_DAYS_PER_YEAR
    )
    prev_vol = realized_vol.shift(1).reindex(spy_prices.index)
    vol_regime = pd.Series(index=spy_prices.index, dtype="object")
    valid_vol = prev_vol.notna()
    vol_regime.loc[valid_vol] = np.where(
        prev_vol.loc[valid_vol] < vol_threshold,
        "Calm (Vol < 20%)",
        "Stressed (Vol >= 20%)",
    )

    return pd.DataFrame({"trend_regime": trend, "vol_regime": vol_regime}, index=spy_prices.index)


def compute_regime_metrics(
    strategy_returns: dict[str, pd.Series],
    rf_daily: pd.Series,
    regime_series: pd.Series,
    regime_dimension: str,
) -> pd.DataFrame:
    """Compute annualized return, volatility, and Sharpe ratio inside each market regime."""
    rows: list[dict[str, Any]] = []
    valid_regime = regime_series.dropna()
    total_days = len(valid_regime)

    for label in valid_regime.unique():
        mask_dates = valid_regime.index[valid_regime == label]
        n_days = len(mask_dates)
        pct_days = float(n_days) / float(total_days)
        for strat_name, ret_s in strategy_returns.items():
            sub_r = ret_s.reindex(mask_dates).dropna()
            sub_rf = rf_daily.reindex(sub_r.index).fillna(0.0)
            if len(sub_r) < 2:
                continue
            years_sub = float(len(sub_r)) / TRADING_DAYS_PER_YEAR
            ann_ret = float((1.0 + sub_r).prod() ** (1.0 / years_sub) - 1.0)
            ann_vol = float(sub_r.std(ddof=1) * math.sqrt(TRADING_DAYS_PER_YEAR))
            exc = sub_r - sub_rf
            exc_vol = float(exc.std(ddof=1) * math.sqrt(TRADING_DAYS_PER_YEAR))
            sharpe = (
                float((exc.mean() * TRADING_DAYS_PER_YEAR) / exc_vol)
                if exc_vol > 1e-12
                else 0.0
            )
            rows.append(
                {
                    "dimension": regime_dimension,
                    "regime": str(label),
                    "strategy": strat_name,
                    "n_days": int(len(sub_r)),
                    "pct_days": pct_days,
                    "cagr_in_regime": ann_ret,
                    "ann_vol": ann_vol,
                    "sharpe_ratio": sharpe,
                }
            )
    return pd.DataFrame(rows)
