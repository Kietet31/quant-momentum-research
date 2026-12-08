"""Vectorized/daily-accounting backtest engine with exact weight drift and transaction costs."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class BacktestResult:
    """Complete auditable output of a single strategy backtest."""

    name: str
    gross_returns: pd.Series
    net_returns: pd.Series
    gross_equity: pd.Series
    net_equity: pd.Series
    one_way_turnover: pd.Series
    two_way_turnover: pd.Series
    transaction_cost: pd.Series
    daily_weights: pd.DataFrame
    rebalance_log: pd.DataFrame


def _map_execution_dates(
    signal_dates: pd.DatetimeIndex,
    trading_index: pd.DatetimeIndex,
    execution_lag_days: int,
) -> dict[pd.Timestamp, pd.Timestamp]:
    """Map each signal observation date t to execution date t + execution_lag_days."""
    if execution_lag_days < 0:
        raise ValueError(f"execution_lag_days must be >= 0, got {execution_lag_days}")
    pos_map = {dt_idx: pos for pos, dt_idx in enumerate(trading_index)}
    exec_map: dict[pd.Timestamp, pd.Timestamp] = {}
    for sig_date in signal_dates:
        if sig_date not in pos_map:
            continue
        exec_pos = pos_map[sig_date] + execution_lag_days
        if exec_pos < len(trading_index):
            exec_map[trading_index[exec_pos]] = sig_date
    return exec_map


def run_backtest(
    name: str,
    returns: pd.DataFrame,
    target_weights: pd.DataFrame,
    execution_lag_days: int = 1,
    cost_bps: float = 10.0,
    eval_start: str | pd.Timestamp | None = None,
    eval_end: str | pd.Timestamp | None = None,
    initial_capital: float = 10000.0,
    long_short_spread: bool = False,
) -> BacktestResult:
    """Run an exact daily-accounting backtest with weight drift and close-of-day execution.

    Timing convention (zero look-ahead):
      - Signals observed at close of day t produce target_weights[t].
      - Execution occurs at close of day (t + execution_lag_days).
      - On execution day d:
          1. The portfolio first earns day d's return from its starting weights w_start[d].
          2. Weights drift to w_drifted[d] at day d close prior to trading.
          3. Trades rebalance from w_drifted[d] to target_weights[t].
          4. Transaction cost = (cost_bps / 10000) * sum(|w_target - w_drifted|).
          5. Next trading day starts with w_start[d+1] = w_target.

    Initial deployment:
      - If no execution falls strictly on eval_start, the latest target weights whose
        execution date is <= eval_start are deployed at eval_start close (or at eval_start
        open when investing from 100% cash: we model initial entry on eval_start by buying
        initial target weights from cash at eval_start start? Wait: to keep return
        attribution clean across SPY, EW_9, and Momentum, on eval_start:
          - Initial weights w_start[eval_start] = initial target weights (from the most
            recent signal whose execution date <= eval_start).
          - Initial entry turnover = sum(|w_start[eval_start] - 0|) = 1.0 (for long-only
            100% invested), so initial entry cost = (cost_bps / 10000) * sum(|w_init|) is
            charged on eval_start! That way SPY buy-and-hold, EW_9, and Momentum all pay
            the exact same initial entry cost on day 1.)
    """
    if cost_bps < 0:
        raise ValueError(f"cost_bps must be >= 0, got {cost_bps}")

    trading_index = returns.index
    eval_mask = pd.Series(True, index=trading_index)
    if eval_start is not None:
        eval_mask &= trading_index >= pd.Timestamp(eval_start)
    if eval_end is not None:
        eval_mask &= trading_index <= pd.Timestamp(eval_end)
    eval_dates = trading_index[eval_mask]
    if eval_dates.empty:
        raise ValueError("Evaluation date window produced zero trading days")

    assets = list(target_weights.columns)
    ret_mat = returns[assets].to_numpy(dtype=float)
    date_to_row = {d: i for i, d in enumerate(trading_index)}

    # Map signal_date -> exec_date over the full trading index
    exec_to_sig = _map_execution_dates(target_weights.index, trading_index, execution_lag_days)

    # Determine initial target weights valid at eval_dates[0]
    first_eval = eval_dates[0]
    eligible_execs = [d for d in sorted(exec_to_sig.keys()) if d <= first_eval]
    if not eligible_execs:
        raise ValueError(
            f"No target weights available on or before eval_start={first_eval.strftime('%Y-%m-%d')}"
        )
    init_exec_date = eligible_execs[-1]
    init_sig_date = exec_to_sig[init_exec_date]
    w_current = target_weights.loc[init_sig_date, assets].to_numpy(dtype=float).copy()

    n_eval = len(eval_dates)
    gross_rets = np.zeros(n_eval, dtype=float)
    net_rets = np.zeros(n_eval, dtype=float)
    one_way_turn = np.zeros(n_eval, dtype=float)
    two_way_turn = np.zeros(n_eval, dtype=float)
    costs = np.zeros(n_eval, dtype=float)
    weights_hist = np.zeros((n_eval, len(assets)), dtype=float)
    rebal_records: list[dict[str, object]] = []

    cost_rate = cost_bps / 10000.0

    for idx, d in enumerate(eval_dates):
        r_d = ret_mat[date_to_row[d]]
        port_ret = float(np.dot(w_current, r_d))
        gross_rets[idx] = port_ret

        # Compute post-return drifted weights before any close-of-day rebalance
        if long_short_spread:
            # Dollar-neutral spread: each leg grows independently relative to unit capital
            w_drifted = w_current * (1.0 + r_d)
        else:
            denom = 1.0 + port_ret
            if denom <= 0.0:
                raise RuntimeError(f"Portfolio wiped out on {d.strftime('%Y-%m-%d')}")
            w_drifted = w_current * (1.0 + r_d) / denom

        day_two_way = 0.0
        day_cost = 0.0

        # Initial deployment cost from 100% cash on first evaluation day
        if idx == 0:
            init_traded = float(np.sum(np.abs(w_current)))
            day_two_way += init_traded
            day_cost += cost_rate * init_traded
            rebal_records.append(
                {
                    "exec_date": d.strftime("%Y-%m-%d"),
                    "signal_date": init_sig_date.strftime("%Y-%m-%d"),
                    "event": "initial_entry",
                    "two_way_turnover": init_traded,
                    "one_way_turnover": 0.5 * init_traded,
                    "cost": cost_rate * init_traded,
                }
            )
            w_next = w_drifted.copy()
            # If eval_dates[0] also happens to be a subsequent rebalance execution date after init
            if d in exec_to_sig and d != init_exec_date:
                sig_d = exec_to_sig[d]
                w_target = target_weights.loc[sig_d, assets].to_numpy(dtype=float)
                traded = float(np.sum(np.abs(w_target - w_drifted)))
                day_two_way += traded
                day_cost += cost_rate * traded
                w_next = w_target.copy()
                rebal_records.append(
                    {
                        "exec_date": d.strftime("%Y-%m-%d"),
                        "signal_date": sig_d.strftime("%Y-%m-%d"),
                        "event": "rebalance",
                        "two_way_turnover": traded,
                        "one_way_turnover": 0.5 * traded,
                        "cost": cost_rate * traded,
                    }
                )
        elif d in exec_to_sig:
            sig_d = exec_to_sig[d]
            w_target = target_weights.loc[sig_d, assets].to_numpy(dtype=float)
            traded = float(np.sum(np.abs(w_target - w_drifted)))
            day_two_way = traded
            day_cost = cost_rate * traded
            w_next = w_target.copy()
            rebal_records.append(
                {
                    "exec_date": d.strftime("%Y-%m-%d"),
                    "signal_date": sig_d.strftime("%Y-%m-%d"),
                    "event": "rebalance",
                    "two_way_turnover": traded,
                    "one_way_turnover": 0.5 * traded,
                    "cost": day_cost,
                }
            )
        else:
            w_next = w_drifted

        two_way_turn[idx] = day_two_way
        one_way_turn[idx] = 0.5 * day_two_way
        costs[idx] = day_cost
        net_rets[idx] = (1.0 + port_ret) * (1.0 - day_cost) - 1.0
        weights_hist[idx] = w_current
        w_current = w_next

    gross_s = pd.Series(gross_rets, index=eval_dates, name=f"{name}_gross")
    net_s = pd.Series(net_rets, index=eval_dates, name=f"{name}_net")
    gross_eq = initial_capital * (1.0 + gross_s).cumprod()
    net_eq = initial_capital * (1.0 + net_s).cumprod()
    gross_eq.name = f"{name}_gross_equity"
    net_eq.name = f"{name}_net_equity"

    return BacktestResult(
        name=name,
        gross_returns=gross_s,
        net_returns=net_s,
        gross_equity=gross_eq,
        net_equity=net_eq,
        one_way_turnover=pd.Series(one_way_turn, index=eval_dates, name="one_way_turnover"),
        two_way_turnover=pd.Series(two_way_turn, index=eval_dates, name="two_way_turnover"),
        transaction_cost=pd.Series(costs, index=eval_dates, name="transaction_cost"),
        daily_weights=pd.DataFrame(weights_hist, index=eval_dates, columns=assets),
        rebalance_log=pd.DataFrame(rebal_records),
    )
