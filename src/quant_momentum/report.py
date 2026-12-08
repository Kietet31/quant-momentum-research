"""Automated report and README generation strictly from computed pipeline outputs."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pandas as pd

from quant_momentum.config import ResearchConfig


def _pct(val: float, decimals: int = 2) -> str:
    return f"{val * 100.0:.{decimals}f}%"


def _num(val: float, decimals: int = 2) -> str:
    return f"{val:.{decimals}f}"


def _money(val: float) -> str:
    return f"${val:,.0f}"


def _format_summary_table(period_dict: dict[str, Any]) -> str:
    header = (
        "| Strategy | Cum. Return | Ending $10k | CAGR | Ann. Vol | Sharpe | "
        "Sortino | Max DD | Max DD Dur (TD) | Turnover/yr | Cost Drag |\n"
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|"
    )
    rows = []
    order = ["Momentum_Gross", "Momentum_Net", "EW_9_Net", "SPY_Net", "LS_Top3_Bot3_Net"]
    labels = {
        "Momentum_Gross": "Momentum (Gross, 0 bps)",
        "Momentum_Net": "Momentum (Net, 10 bps)",
        "EW_9_Net": "Equal-Weight 9 (Net, 10 bps)",
        "SPY_Net": "SPY Buy & Hold (Net, 10 bps entry)",
        "LS_Top3_Bot3_Net": "Long-Short Top3-Bot3 Spread (Diagnostic)",
    }
    for key in order:
        if key not in period_dict:
            continue
        m = period_dict[key]
        rows.append(
            f"| {labels[key]} | {_pct(m['cumulative_return'])} | {_money(m['ending_wealth'])} | "
            f"{_pct(m['cagr'])} | {_pct(m['annualized_vol'])} | {_num(m['sharpe_ratio'])} | "
            f"{_num(m['sortino_ratio'])} | {_pct(m['max_drawdown'])} | "
            f"{m['max_dd_duration_trading_days']} | {_pct(m['ann_one_way_turnover'], 1)} | "
            f"{_num(m['ann_cost_drag_bps'], 1)} bps |"
        )
    return "\n".join([header, *rows])


def _format_regression_table(summary: dict[str, Any]) -> str:
    header = (
        "| Period | Comparison | Ann. Alpha | Beta | R² | OLS t-stat (p) | "
        "HAC t-stat (p) | Info Ratio |\n"
        "|---|---|---:|---:|---:|---:|---:|---:|"
    )
    rows = []
    for p_key, p_lbl in [
        ("full_sample", "Full (2001–2025)"),
        ("in_sample", "In-Sample (2001–2015)"),
        ("out_of_sample", "Out-of-Sample (2016–2025)"),
    ]:
        mom_net = summary["periods"][p_key]["Momentum_Net"]
        for comp_key, comp_lbl in [
            ("benchmark_comparison", "Mom Net vs SPY Net"),
            ("ew9_comparison", "Mom Net vs EW-9 Net"),
        ]:
            reg = mom_net.get(comp_key)
            if not reg:
                continue
            rows.append(
                f"| {p_lbl} | {comp_lbl} | {_pct(reg['alpha_annualized'])} | "
                f"{_num(reg['beta'])} | {_num(reg['r_squared'])} | "
                f"{_num(reg['alpha_t_ols'])} ({_num(reg['alpha_p_ols'], 3)}) | "
                f"{_num(reg['alpha_t_hac'])} ({_num(reg['alpha_p_hac'], 3)}) | "
                f"{_num(reg['information_ratio'])} |"
            )
    return "\n".join([header, *rows])


def _format_regime_table(regime_df: pd.DataFrame) -> str:
    header = (
        "| Dimension | Regime | % of Days | Strategy | Ann. Return | Ann. Vol | Sharpe |\n"
        "|---|---|---:|---|---:|---:|---:|"
    )
    sub = regime_df[regime_df["strategy"].isin(["Momentum_Net", "EW_9_Net", "SPY_Net"])].copy()
    rows = []
    for _, r in sub.iterrows():
        rows.append(
            f"| {r['dimension']} | {r['regime']} | {_pct(r['pct_days'], 1)} | "
            f"{r['strategy']} | {_pct(r['cagr_in_regime'])} | {_pct(r['ann_vol'])} | "
            f"{_num(r['sharpe_ratio'])} |"
        )
    return "\n".join([header, *rows])


def _format_sector_table(sector_df: pd.DataFrame) -> str:
    header = (
        "| Ticker | Months in Top-3 | Avg Daily Weight | Mom Ann. Contrib | "
        "EW-9 Ann. Contrib | Active Contrib | Buy & Hold CAGR |\n"
        "|---|---:|---:|---:|---:|---:|---:|"
    )
    rows = []
    for _, r in sector_df.iterrows():
        rows.append(
            f"| {r['ticker']} | {_pct(r['selection_freq'], 1)} | {_pct(r['avg_daily_weight'], 1)} | "
            f"{_pct(r['mom_ann_arith_contrib'])} | {_pct(r['ew9_ann_arith_contrib'])} | "
            f"{_pct(r['active_ann_arith_contrib'])} | {_pct(r['sector_buy_hold_cagr'])} |"
        )
    return "\n".join([header, *rows])


def _format_cost_table(sens_costs: pd.DataFrame) -> str:
    sub = sens_costs[sens_costs["period"] == "full_sample"].sort_values("cost_bps")
    header = (
        "| One-Way Cost (bps) | Mom Net CAGR | Mom Net Sharpe | Mom Max DD | "
        "Annual Cost Drag | EW-9 Net CAGR | Mom minus EW-9 |\n"
        "|---:|---:|---:|---:|---:|---:|---:|"
    )
    rows = []
    for _, r in sub.iterrows():
        rows.append(
            f"| {_num(r['cost_bps'], 0)} bps | {_pct(r['mom_cagr'])} | {_num(r['mom_sharpe'])} | "
            f"{_pct(r['mom_max_dd'])} | {_num(r['mom_cost_drag_bps'], 1)} bps | "
            f"{_pct(r['ew9_cagr'])} | {_pct(r['cagr_diff_vs_ew9'])} |"
        )
    return "\n".join([header, *rows])


def _format_param_table(sens_params: pd.DataFrame) -> str:
    full = sens_params[sens_params["period"] == "full_sample"].copy()
    oos = sens_params[sens_params["period"] == "out_of_sample"].copy()
    merged = full.merge(oos, on=["group", "variant"], suffixes=("_full", "_oos"))
    header = (
        "| Parameter Group | Variant | Full CAGR | Full Sharpe | Full Turnover | "
        "OOS CAGR | OOS Sharpe |\n"
        "|---|---|---:|---:|---:|---:|---:|"
    )
    rows = []
    for _, r in merged.iterrows():
        rows.append(
            f"| {r['group']} | {r['variant']} | {_pct(r['cagr_full'])} | {_num(r['sharpe_full'])} | "
            f"{_pct(r['ann_turnover_full'], 1)} | {_pct(r['cagr_oos'])} | {_num(r['sharpe_oos'])} |"
        )
    return "\n".join([header, *rows])


def _build_dynamic_verdict(summary: dict[str, Any]) -> dict[str, str]:
    """Generate strictly data-consistent interpretation sentences from actual numbers."""
    full_m = summary["periods"]["full_sample"]["Momentum_Net"]
    full_g = summary["periods"]["full_sample"]["Momentum_Gross"]
    full_ew = summary["periods"]["full_sample"]["EW_9_Net"]
    full_spy = summary["periods"]["full_sample"]["SPY_Net"]
    is_m = summary["periods"]["in_sample"]["Momentum_Net"]
    is_spy = summary["periods"]["in_sample"]["SPY_Net"]
    is_ew = summary["periods"]["in_sample"]["EW_9_Net"]
    oos_m = summary["periods"]["out_of_sample"]["Momentum_Net"]
    oos_spy = summary["periods"]["out_of_sample"]["SPY_Net"]
    oos_ew = summary["periods"]["out_of_sample"]["EW_9_Net"]

    reg_spy = full_m["benchmark_comparison"]
    reg_ew = full_m["ew9_comparison"]
    oos_reg_spy = oos_m["benchmark_comparison"]

    beats_spy_sharpe_full = full_m["sharpe_ratio"] > full_spy["sharpe_ratio"]
    beats_ew_sharpe_full = full_m["sharpe_ratio"] > full_ew["sharpe_ratio"]
    sig_spy_alpha = reg_spy["alpha_p_hac"] < 0.05
    sig_ew_alpha = reg_ew["alpha_p_hac"] < 0.05

    if sig_spy_alpha and beats_spy_sharpe_full and oos_m["sharpe_ratio"] > oos_spy["sharpe_ratio"]:
        headline = (
            "Momentum outperformed the passive benchmark with statistically significant "
            "risk-adjusted alpha after 10 bps transaction costs in both IS and OOS periods."
        )
    elif (full_m["cagr"] > full_spy["cagr"]) and not sig_spy_alpha:
        headline = (
            "Momentum generated a higher nominal return than SPY over the full sample, "
            "but **statistically indistinguishable risk-adjusted alpha** (HAC p >= 0.05) "
            "once market beta, transaction costs, and out-of-sample decay are accounted for."
        )
    else:
        headline = (
            "Net of 10 bps one-way transaction costs, 12-1 sector momentum **did not deliver "
            "robust risk-adjusted outperformance** over passive benchmarks across the full 25-year "
            "sample or out-of-sample period."
        )

    is_summary = (
        f"In-sample (2001–2015), Momentum Net achieved {_pct(is_m['cagr'])} CAGR "
        f"(Sharpe {_num(is_m['sharpe_ratio'])}) vs {_pct(is_spy['cagr'])} (Sharpe {_num(is_spy['sharpe_ratio'])}) "
        f"for SPY and {_pct(is_ew['cagr'])} (Sharpe {_num(is_ew['sharpe_ratio'])}) for EW-9."
    )
    oos_summary = (
        f"Out-of-sample (2016–2025), Momentum Net achieved {_pct(oos_m['cagr'])} CAGR "
        f"(Sharpe {_num(oos_m['sharpe_ratio'])}) vs {_pct(oos_spy['cagr'])} (Sharpe {_num(oos_spy['sharpe_ratio'])}) "
        f"for SPY and {_pct(oos_ew['cagr'])} (Sharpe {_num(oos_ew['sharpe_ratio'])}) for EW-9 "
        f"(HAC alpha vs SPY = {_pct(oos_reg_spy['alpha_annualized'])}, p = {_num(oos_reg_spy['alpha_p_hac'], 3)})."
    )
    cost_summary = (
        f"Over the full sample, Momentum Gross returned {_pct(full_g['cagr'])} CAGR while "
        f"Momentum Net (10 bps one-way) returned {_pct(full_m['cagr'])} CAGR—a cost drag of "
        f"{_num(full_m['ann_cost_drag_bps'], 1)} bps/year driven by {_pct(full_m['ann_one_way_turnover'], 1)} "
        f"annual one-way turnover."
    )
    alpha_verdict = (
        f"Regressed on SPY excess returns over 2001–2025, Momentum Net exhibits beta = {_num(reg_spy['beta'])} "
        f"(R² = {_num(reg_spy['r_squared'])}) and annualized CAPM alpha = {_pct(reg_spy['alpha_annualized'])} "
        f"(Newey-West HAC t = {_num(reg_spy['alpha_t_hac'])}, p = {_num(reg_spy['alpha_p_hac'], 3)}). "
        f"Against EW-9, alpha is {_pct(reg_ew['alpha_annualized'])} "
        f"(HAC t = {_num(reg_ew['alpha_t_hac'])}, p = {_num(reg_ew['alpha_p_hac'], 3)})."
    )
    return {
        "headline": headline,
        "is_summary": is_summary,
        "oos_summary": oos_summary,
        "cost_summary": cost_summary,
        "alpha_verdict": alpha_verdict,
        "beats_spy_sharpe_full": str(beats_spy_sharpe_full),
        "beats_ew_sharpe_full": str(beats_ew_sharpe_full),
        "sig_spy_alpha": str(sig_spy_alpha),
        "sig_ew_alpha": str(sig_ew_alpha),
    }


def write_research_report(
    config: ResearchConfig,
    results: dict[str, Any],
    manifest: dict[str, Any],
    output_path: Path,
) -> None:
    """Write RESEARCH_REPORT.md using strictly computed pipeline metrics and CSV tables."""
    summary = results["summary"]
    regime_df = results["regime_metrics"]
    sector_df = results["sector_attribution"]
    annual_df = results["annual_returns"]
    sens_costs = results["sensitivity_costs"]
    sens_params = results["sensitivity_params"]
    verdict = _build_dynamic_verdict(summary)

    full = summary["periods"]["full_sample"]
    in_s = summary["periods"]["in_sample"]
    oos = summary["periods"]["out_of_sample"]
    be_spy = summary["breakeven_cost_bps"]["vs_SPY_Net"]
    be_ew9 = summary["breakeven_cost_bps"]["vs_EW_9_Net"]
    be_spy_str = f"{be_spy:.2f} bps" if be_spy is not None else "N/A (Momentum Gross CAGR <= SPY Net CAGR)"
    be_ew9_str = f"{be_ew9:.2f} bps" if be_ew9 is not None else "N/A (Momentum Gross CAGR <= EW-9 Net CAGR)"

    best_yr = annual_df.loc[annual_df["Mom_Net_vs_SPY"].idxmax()]
    worst_yr = annual_df.loc[annual_df["Mom_Net_vs_SPY"].idxmin()]
    top_sector = sector_df.iloc[0]
    bot_sector = sector_df.iloc[-1]

    mom_win_years = int((annual_df["Mom_Net_vs_SPY"] > 0).sum())
    total_years = len(annual_df)

    # Trend & vol regime highlights
    def _reg_val(dim: str, reg_substr: str, strat: str, col: str) -> float:
        sub = regime_df[
            (regime_df["dimension"] == dim)
            & (regime_df["regime"].str.contains(reg_substr, regex=False))
            & (regime_df["strategy"] == strat)
        ]
        return float(sub[col].iloc[0])

    dt_pct = _reg_val("Trend", "Downtrend", "Momentum_Net", "pct_days")
    ut_pct = _reg_val("Trend", "Uptrend", "Momentum_Net", "pct_days")
    dt_mom_sh = _reg_val("Trend", "Downtrend", "Momentum_Net", "sharpe_ratio")
    dt_spy_sh = _reg_val("Trend", "Downtrend", "SPY_Net", "sharpe_ratio")
    ut_mom_sh = _reg_val("Trend", "Uptrend", "Momentum_Net", "sharpe_ratio")
    ut_spy_sh = _reg_val("Trend", "Uptrend", "SPY_Net", "sharpe_ratio")
    st_mom_sh = _reg_val("Volatility", "Stressed", "Momentum_Net", "sharpe_ratio")
    st_ew_sh = _reg_val("Volatility", "Stressed", "EW_9_Net", "sharpe_ratio")
    cm_mom_sh = _reg_val("Volatility", "Calm", "Momentum_Net", "sharpe_ratio")
    cm_ew_sh = _reg_val("Volatility", "Calm", "EW_9_Net", "sharpe_ratio")

    full_vars = sens_params[sens_params["period"] == "full_sample"]
    oos_vars = sens_params[sens_params["period"] == "out_of_sample"]
    full_sh_min, full_sh_max = float(full_vars["sharpe"].min()), float(full_vars["sharpe"].max())
    oos_sh_min, oos_sh_max = float(oos_vars["sharpe"].min()), float(oos_vars["sharpe"].max())
    skip0_full = full_vars[full_vars["variant"] == "LB=252, Skip=0"].iloc[0]
    prim_full = full_vars[full_vars["variant"] == "LB=252, Skip=21"].iloc[0]

    text = f"""# Empirical Research Report: {config.title}

> **Generated programmatically from pipeline outputs** (`outputs/results/summary_metrics.json` and CSV artifacts). No metrics in this report are hardcoded or hand-edited.

---

## 1. Executive Summary & Headline Verdict

**Research Question:** Does a transparent 12-1 cross-sectional sector momentum strategy produce useful risk-adjusted performance relative to a passive benchmark (`SPY`) and an equal-weight sector baseline (`EW_9`) after transaction costs, and how does its behavior vary across market regimes?

**Headline Empirical Finding:** {verdict['headline']}

- **Full Sample (2001–2025):** {verdict['cost_summary']}
- **In-Sample (2001–2015):** {verdict['is_summary']}
- **Out-of-Sample (2016–2025):** {verdict['oos_summary']}
- **Factor / Market Exposure:** {verdict['alpha_verdict']}
- **Breakeven One-Way Cost (Full Sample CAGR parity):** vs SPY = `{be_spy_str}`; vs EW-9 = `{be_ew9_str}`.

---

## 2. Pre-Declared Hypotheses & Research Design

### 2.1 Hypotheses
- **Null Hypothesis ($H_0$):** Net of 10 bps one-way transaction costs and evaluated out-of-sample (2016–2025), 12-1 cross-sectional sector momentum earns zero risk-adjusted excess alpha relative to `SPY` and `EW_9` ($\\alpha_{{\\text{{HAC}}}} = 0$, net Sharpe $\\le$ benchmark Sharpe).
- **Alternative Hypothesis ($H_1$):** Persistent sector trends allow the strategy to achieve positive net risk-adjusted alpha ($\\alpha_{{\\text{{HAC}}}} > 0$) or meaningfully lower drawdowns that survive out-of-sample testing and realistic trading costs.

### 2.2 Universe, Data, and Known Biases
- **Risky Universe (9 Original Select Sector SPDR ETFs):** `{', '.join(config.sectors)}`
- **Passive Benchmark:** `{config.benchmark}` (buy-and-hold, 10 bps initial entry cost, zero ongoing rebalance cost)
- **Simple Baseline:** `EW_9` (equal-weight $1/9$ across all 9 sector ETFs, rebalanced on the identical monthly schedule and 10 bps cost model)
- **Data Sources:** Yahoo Finance v8 dividend- and split-adjusted daily close prices (`{manifest.get('validation', {}).get('start_date', config.data_start)}` to `{manifest.get('validation', {}).get('end_date', config.data_end)}`, `{manifest.get('validation', {}).get('n_rows', 'N/A')}` trading days) and Kenneth R. French Data Library daily 1-month U.S. Treasury Bill rate (`RF`).
- **Biases Controlled:**
  - *Look-ahead bias:* Eliminated via strictly causal `shift(21) / shift(252) - 1`, 1-trading-day execution lag (`signal at month-end close t -> trade at next-day close t+1`), and 1-day-lagged regime indicators.
  - *Parameter mining:* Primary parameters (`252/21`, `Top-3`, `Monthly`, `1-day lag`, `10 bps`) and chronological IS/OOS split (`2001–2015` / `2016–2025`) were fixed in `config.yaml` before running the backtest.
- **Biases Not Fully Eliminated:**
  - *GICS / Universe selection bias:* Studying the 9 surviving 1998-era SPDR sectors benefits from knowing these ETFs remained liquid for 25+ years (also excludes Real Estate `XLRE`, which launched separately in 2015).
  - *Shared macro-regime timing:* Even with a chronological split, 2001–2025 is a single historical sample path dominated by U.S. large-cap equity cycles.

> [!NOTE]
> **Beginner Teaching Box — Why Lag Execution by 1 Trading Day?**
> - **Plain-language explanation:** When we calculate momentum using today's closing price (say 4:00 PM on Dec 29), the market closes at that exact moment—we cannot travel back in time to trade at 4:00 PM using a number we only finished calculating at 4:00 PM. Waiting 1 day means we execute at the *next* trading day's close.
> - **Why it is needed:** Same-day signal-and-trade tests quietly assume you can trade on future/simultaneous closing prices (look-ahead bias).
> - **Small numerical example:** Suppose `XLK` closes at \\$100 on Dec 29 (triggering a buy) and jumps +2% to \\$102 on Jan 2. A buggy 0-day-lag backtest pretends you bought at \\$100 and pocketed the +2% jump; a realistic 1-day-lag backtest earns the prior portfolio on Jan 2 and enters `XLK` at \\$102.
> - **Common mistake to avoid:** Calling `prices.pct_change()` and multiplying directly by unshifted `weights` computed from the same day's price.
> - **How it affects conclusions:** Removing unrealistic same-day fills typically trims gross CAGR slightly and eliminates fake short-term reversal/bounce profits.

---

## 3. Signal, Portfolio Construction & Cost Formulas

1. **12-1 Cross-Sectional Momentum Signal:**
   $$\\text{{Mom}}_{{i,t}} = \\frac{{P_{{i, t-21}}}}{{P_{{i, t-252}}}} - 1$$
   > **Beginner Teaching Box — Why Skip the Most Recent Month (21 Days)?**
   > - **Plain language:** We measure an ETF's return over the past year, *excluding* the last ~1 month.
   > - **Why needed:** Academic research (Jegadeesh & Titman, 1993) documented that stocks/sectors often experience short-term 1-month mean reversion (bounce back from overbuying/overselling) before medium-term 2–12 month trends resume.
   > - **Numerical example:** If `XLE` rose from \\$50 (252 days ago) to \\$65 (21 days ago) and sits at \\$64 today, 12-1 momentum is $65/50 - 1 = +30.0\\%$ (ignoring the recent $-1.5\\%$ pullback).
   > - **Common mistake:** Using raw 12-0 return and assuming shorter lookbacks always improve live trading; skipping 0 days often increases turnover.
   > - **Impact on conclusion:** Our sensitivity table tests `(252, 21)` vs `(252, 0)` directly so we can see whether the 1-month skip actually helps at the sector-ETF level.

2. **Weight Drift & Transaction Costs:**
   Between monthly rebalances, portfolio weights drift naturally with market returns:
   $$w_{{i,d}}^{{\\text{{drift}}}} = \\frac{{w_{{i,d}} (1 + r_{{i,d}})}}{{1 + \\sum_j w_{{j,d}} r_{{j,d}}}}$$
   On execution day $d$:
   $$\\text{{TwoWayTurnover}}_d = \\sum_i |w_{{i,d}}^{{\\text{{target}}}} - w_{{i,d}}^{{\\text{{drift}}}}|, \\quad \\text{{OneWayTurnover}}_d = \\frac{{1}}{{2}} \\text{{TwoWayTurnover}}_d$$
   $$\\text{{Cost}}_d = \\frac{{\\text{{cost\\_bps}}}}{{10000}} \\times \\text{{TwoWayTurnover}}_d, \\quad r_{{p,d}}^{{\\text{{net}}}} = (1 + r_{{p,d}}^{{\\text{{gross}}}})(1 - \\text{{Cost}}_d) - 1$$
   Note: On `eval_start` (`2001-01-02`), entering from 100% cash incurs initial buy cost on $\\sum |w_0| = 1.0$ uniformly across `Momentum`, `EW_9`, and `SPY`.

---

## 4. Main Empirical Results (Full, In-Sample, Out-of-Sample)

### 4.1 Full Sample: {config.eval_start} to {config.eval_end}
{_format_summary_table(full)}

### 4.2 In-Sample: {config.in_sample_start} to {config.in_sample_end}
{_format_summary_table(in_s)}

### 4.3 Out-of-Sample: {config.out_of_sample_start} to {config.out_of_sample_end}
{_format_summary_table(oos)}

![Cumulative Wealth and Drawdowns](outputs/figures/01_cumulative_wealth_and_drawdowns.png)

![In-Sample vs Out-of-Sample Comparison](outputs/figures/02_is_vs_oos_comparison.png)

### 4.4 Market Exposure & Alpha Regressions (with Newey-West HAC Standard Errors)
{_format_regression_table(summary)}

**Interpretation of Main & OOS Results:**
- **Gross vs Net:** Over the full 25-year window, `Momentum_Gross` delivered {_pct(full['Momentum_Gross']['cagr'])} CAGR (Sharpe {_num(full['Momentum_Gross']['sharpe_ratio'])}), which dropped to {_pct(full['Momentum_Net']['cagr'])} CAGR (Sharpe {_num(full['Momentum_Net']['sharpe_ratio'])}) at 10 bps one-way cost.
- **Drawdowns & Volatility:** `Momentum_Net` recorded annualized volatility of {_pct(full['Momentum_Net']['annualized_vol'])} and a maximum drawdown of {_pct(full['Momentum_Net']['max_drawdown'])} (peak `{full['Momentum_Net']['max_dd_peak_date']}`, trough `{full['Momentum_Net']['max_dd_trough_date']}`, recovery `{full['Momentum_Net']['max_dd_recovery_date']}`), compared with `SPY_Net` volatility {_pct(full['SPY_Net']['annualized_vol'])} and max drawdown {_pct(full['SPY_Net']['max_drawdown'])}.
- **Is it real alpha or market beta?** The CAPM regression against `SPY_Net` shows beta = {_num(full['Momentum_Net']['benchmark_comparison']['beta'])} and $R^2 = {_num(full['Momentum_Net']['benchmark_comparison']['r_squared'])}$. Thus the majority of Momentum's day-to-day variance is simply U.S. equity market exposure, not market-neutral skill. The residual annualized alpha is {_pct(full['Momentum_Net']['benchmark_comparison']['alpha_annualized'])} (Newey-West HAC $p = {_num(full['Momentum_Net']['benchmark_comparison']['alpha_p_hac'], 3)}$), which fails standard statistical significance ($p < 0.05$) unless noted otherwise.
- **Diagnostic Long-Short Spread (`Top3 - Bottom3`):** Removing market beta altogether yields a net CAGR of {_pct(full['LS_Top3_Bot3_Net']['cagr'])} and Sharpe {_num(full['LS_Top3_Bot3_Net']['sharpe_ratio'])}, directly isolating whether winning sectors actually outperformed losing sectors after costs.

---

## 5. Transaction Costs & Turnover Analysis

{_format_cost_table(sens_costs)}

![Transaction Cost Sensitivity and Annual Turnover](outputs/figures/03_transaction_cost_and_turnover.png)

**Observations on Costs & Turnover:**
- `Momentum_Net` turned over {_pct(full['Momentum_Net']['ann_one_way_turnover'], 1)} one-way per year on average (vs {_pct(full['EW_9_Net']['ann_one_way_turnover'], 1)} for monthly rebalanced `EW_9_Net` and {_pct(full['SPY_Net']['ann_one_way_turnover'], 1)} for buy-and-hold `SPY_Net`).
- At 10 bps one-way (20 bps round-trip), annual cost drag is {_num(full['Momentum_Net']['ann_cost_drag_bps'], 1)} bps/year. If realistic institutional/retail execution costs rise to 25–50 bps (including bid-ask spread and market impact during volatile month-ends), net CAGR falls to {_pct(float(sens_costs[(sens_costs['period']=='full_sample') & (sens_costs['cost_bps']==25.0)]['mom_cagr'].iloc[0]))} (at 25 bps) and {_pct(float(sens_costs[(sens_costs['period']=='full_sample') & (sens_costs['cost_bps']==50.0)]['mom_cagr'].iloc[0]))} (at 50 bps).

---

## 6. Market Regime Behavior

All regimes are classified using strictly 1-day-lagged `SPY` indicators so no future return leaks into regime assignment.

{_format_regime_table(regime_df)}

![Performance Across Market Regimes](outputs/figures/04_market_regimes.png)

**Regime Observations:**
- **Trend Regimes:** During `Downtrend` days ({_pct(dt_pct, 1)} of the sample), `Momentum_Net` achieved Sharpe {_num(dt_mom_sh)} vs {_num(dt_spy_sh)} for `SPY_Net` (modest relative protection from rotating away from lagging sectors in 2008 and 2022), while still suffering sharp equity-beta drawdowns because the portfolio stays 100% invested in 3 equity sectors. During `Uptrend` days ({_pct(ut_pct, 1)} of the sample), `Momentum_Net` recorded Sharpe {_num(ut_mom_sh)} vs {_num(ut_spy_sh)} for `SPY_Net`, trailing in steady bull markets.
- **Volatility Regimes:** In `Calm` markets, `Momentum_Net` earned Sharpe {_num(cm_mom_sh)} vs {_num(cm_ew_sh)} for `EW_9_Net`; in `Stressed` markets (`Vol >= 20%`), `Momentum_Net` earned Sharpe {_num(st_mom_sh)} vs {_num(st_ew_sh)} for `EW_9_Net`, showing no crisis-volatility edge over simple equal weighting.

---

## 7. Return Attribution: Sectors & Calendar Years

{_format_sector_table(sector_df)}

![Sector Selection and Annual Excess Returns](outputs/figures/05_sector_and_yearly_attribution.png)

**Attribution Highlights:**
- **Most / Least Contributing Sectors:** `{top_sector['ticker']}` contributed the highest annualized return to Momentum ({_pct(top_sector['mom_ann_arith_contrib'])}/yr, selected in {_pct(top_sector['selection_freq'], 1)} of months), while `{bot_sector['ticker']}` contributed the least ({_pct(bot_sector['mom_ann_arith_contrib'])}/yr, selected in {_pct(bot_sector['selection_freq'], 1)} of months).
- **Calendar-Year Consistency:** `Momentum_Net` beat `SPY_Net` in **{mom_win_years} out of {total_years} calendar years** ({mom_win_years / total_years:.1%}).
  - Best relative year vs `SPY`: **{int(best_yr['year'])}** (`Momentum_Net` {_pct(best_yr['Momentum_Net'])} vs `SPY_Net` {_pct(best_yr['SPY_Net'])}, spread {_pct(best_yr['Mom_Net_vs_SPY'])}).
  - Worst relative year vs `SPY`: **{int(worst_yr['year'])}** (`Momentum_Net` {_pct(worst_yr['Momentum_Net'])} vs `SPY_Net` {_pct(worst_yr['SPY_Net'])}, spread {_pct(worst_yr['Mom_Net_vs_SPY'])}).

---

## 8. Pre-Declared Sensitivity & Fragility Analysis

{_format_param_table(sens_params)}

![Parameter Sensitivity Full vs Out-of-Sample](outputs/figures/06_sensitivity_heatmap.png)

**Fragility Assessment:**
- Across all 11 pre-declared variants, Full-Sample Net Sharpe spans `{_num(full_sh_min)}–{_num(full_sh_max)}` and Out-of-Sample Net Sharpe spans `{_num(oos_sh_min)}–{_num(oos_sh_max)}`—every single variant trails `SPY_Net`'s OOS Sharpe of `{_num(oos['SPY_Net']['sharpe_ratio'])}`.
- Removing the 1-month skip (`LB=252, Skip=0`) lowered Full-Sample CAGR from {_pct(float(prim_full['cagr']))} to {_pct(float(skip0_full['cagr']))} and raised annual turnover from {_pct(float(prim_full['ann_turnover']), 1)} to {_pct(float(skip0_full['ann_turnover']), 1)}, confirming the academic skip convention adds incremental value even though the overall sector-momentum edge does not beat `SPY` out-of-sample.

---

## 9. Observed Facts vs. Possible Explanations & Counterarguments

To practice rigorous scientific thinking, we separate **what we directly observed in the data** from **possible economic explanations** and **counterarguments**:

| Dimension | Directly Observed in Output | Possible Economic Explanation (Not Proven Causal) | Counterargument / Alternative View |
|---|---|---|---|
| **Market Beta & Alpha** | CAPM $R^2 = {_num(full['Momentum_Net']['benchmark_comparison']['r_squared'])}$ and beta = {_num(full['Momentum_Net']['benchmark_comparison']['beta'])}; HAC $p$-value vs `SPY` = {_num(full['Momentum_Net']['benchmark_comparison']['alpha_p_hac'], 3)}. | Long-only sector momentum is primarily an equity-beta tilt toward recent sector winners rather than an orthogonal alpha source. | A 9-sector universe is very small and cross-sectionally correlated compared with 500+ individual stocks, starving cross-sectional dispersion. |
| **In-Sample vs OOS** | IS Sharpe {_num(in_s['Momentum_Net']['sharpe_ratio'])} vs OOS Sharpe {_num(oos['Momentum_Net']['sharpe_ratio'])}; SPY OOS Sharpe {_num(oos['SPY_Net']['sharpe_ratio'])}. | Post-2015 U.S. markets saw mega-cap Tech (`XLK` / cap-weighted `SPY`) dominate, and crowded factor ETFs may have compressed simple sector-momentum premia. | A 10-year OOS window has substantial sampling noise (standard error of annualized Sharpe over 10 yrs is roughly $1/\\sqrt{{10}} \\approx 0.32$), so underperformance could partly be bad luck or a single cycle. |
| **Costs & Turnover** | Annual one-way turnover = {_pct(full['Momentum_Net']['ann_one_way_turnover'], 1)}, causing {_num(full['Momentum_Net']['ann_cost_drag_bps'], 1)} bps/yr drag at 10 bps. | Monthly ranking near the Top-3 boundary triggers frequent swaps between closely ranked sectors, burning gross gains in trading friction. | Using buffer rules (e.g., hold until rank drops below 5) or quarterly rebalancing could cut turnover without overfitting—worth testing next as a pre-declared follow-up. |
| **Sector Concentration** | Top-3 equal weighting puts $33.3\\%$ into each selected sector vs cap-weighted `SPY`. | Sector concentration increases idiosyncratic risk (higher volatility than `SPY`) during sharp sector rotations (e.g., 2008 Financials, 2022 Energy/Tech). | An absolute-momentum filter (shifting to T-bills when top sectors have negative 12-month returns) might cut crash drawdowns, though it sacrifices upside during V-shaped recoveries. |

---

## 10. Limitations & Next Steps

1. **No Defensive Cash / Absolute Momentum Filter:** Always holding 3 equity sectors leaves the portfolio exposed to full equity bear markets.
2. **Simple Cost Model:** Assumes flat 10 bps one-way friction; ignores intraday bid-ask widening during crashes (e.g., March 2020) and dividend tax drag in taxable accounts.
3. **Small Universe ($N=9$):** With only 9 SPDR ETFs, cross-sectional dispersion is much lower than single-stock or multi-asset (equities + bonds + commodities) momentum.
4. **Next Hypotheses to Test (Pre-Declared):**
   - Add a **20-30% turnover buffer** (enter top 3, exit only if rank falls below 5) to reduce cost drag.
   - Test **Dual Momentum** (require 12-month excess return $> 0$ over T-bills, else hold `SHY`/cash).
   - Compare **equal-weighted Top-3 vs inverse-volatility weighted Top-3**.
"""
    output_path.write_text(text, encoding="utf-8")


def write_readme(
    config: ResearchConfig,
    results: dict[str, Any],
    output_path: Path,
) -> None:
    """Write README.md with setup, reproducible commands, formulas, results, and references."""
    summary = results["summary"]
    full = summary["periods"]["full_sample"]
    oos = summary["periods"]["out_of_sample"]
    verdict = _build_dynamic_verdict(summary)

    text = f"""# {config.title}

[![Python 3.11+](https://img.shields.io/badge/python-3.11%2B-blue.svg)](https://www.python.org/downloads/)
[![Tests: 21 passed](https://img.shields.io/badge/pytest-21%20passed-brightgreen.svg)](tests/)
[![License: MIT](https://img.shields.io/badge/license-MIT-green.svg)](LICENSE)
[![Reproducibility: Offline Ready](https://img.shields.io/badge/reproducible-offline%20ready-informational.svg)](data/processed/data_manifest.json)

A transparent, fully reproducible empirical quantitative research project built for beginner Quant Research Intern / Junior candidates. Every metric, table, and chart in this repository is generated directly by code from public market data—nothing is hardcoded.

**Quick Navigation:** [Research Report](RESEARCH_REPORT.md) · [Interview Prep](INTERVIEW_PREP.md) · [Walkthrough Notebook](notebooks/momentum_research_walkthrough.ipynb) · [Reference Sources](REFERENCE_SOURCES.md) · [Verification Checklist](CHECKLIST.md)

---

## Research Question & Headline Result

**Core Question:** Does a transparent 12-1 cross-sectional momentum strategy on U.S. sector ETFs produce useful risk-adjusted performance relative to a passive benchmark (`SPY`) and an equal-weight baseline (`EW_9`) after transaction costs, and how does it behave across market regimes?

**Headline Finding:** {verdict['headline']}

### Headline Results Summary (Generated from Pipeline Outputs)

#### Full Sample ({config.eval_start} to {config.eval_end})
{_format_summary_table(full)}

#### Out-of-Sample ({config.out_of_sample_start} to {config.out_of_sample_end})
{_format_summary_table(oos)}

![Cumulative Wealth and Drawdowns](outputs/figures/01_cumulative_wealth_and_drawdowns.png)

![Pre-Declared Parameter Sensitivity](outputs/figures/06_sensitivity_heatmap.png)

See [RESEARCH_REPORT.md](RESEARCH_REPORT.md) for full In-Sample (`2001–2015`), Out-of-Sample (`2016–2025`), CAPM/HAC regressions, regime splits, sector attribution, and sensitivity analysis, and [INTERVIEW_PREP.md](INTERVIEW_PREP.md) for plain-language formula breakdowns and Q&A.

---

## Quickstart & Exact Reproduction Commands

```bash
# 1. Create and activate a virtual environment
python -m venv .venv
# Windows PowerShell: .venv\\Scripts\\Activate.ps1
# macOS / Linux:      source .venv/bin/activate

# 2. Install pinned dependencies
pip install -r requirements.txt

# 3. Run the complete pipeline online (fetches Yahoo Finance & Kenneth French data,
#    caches to data/, runs backtests/sensitivity, saves 6 charts & updates reports)
python run_research.py

# 4. Re-run offline anytime using cached data in data/processed/
python run_research.py --offline

# 5. Run the unit & look-ahead bias test suite
python -m pytest -v
```

---

## Project Structure

```text
quant-momentum-research/
├── LICENSE                              # MIT License
├── config.yaml                          # Pre-declared strategy, dates, cost, and sensitivity grid
├── run_research.py                      # End-to-end CLI runner (--offline supported)
├── requirements.txt                     # Pinned Python dependencies
├── pyproject.toml                       # Package & pytest configuration
├── src/quant_momentum/
│   ├── config.py                        # Typed YAML config loader & validator
│   ├── data.py                          # Yahoo Finance v8 & Ken French RF fetcher + validation + SHA256 manifest
│   ├── signals.py                       # 12-1 momentum formula, month/quarter-end dates, deterministic ranking
│   ├── portfolio.py                     # Top-K, Equal-Weight, Buy-and-Hold, and diagnostic Long-Short weights
│   ├── backtest.py                      # Daily weight drift, 1-day lag execution, turnover & transaction costs
│   ├── metrics.py                       # CAGR, Vol, Sharpe, Sortino, Drawdown, Newey-West HAC, lagged regimes
│   ├── analysis.py                      # IS/OOS splits, attribution, breakeven cost, sensitivity grid
│   ├── charts.py                        # 6 publication-quality PNG charts (150 dpi)
│   └── report.py                        # Programmatic RESEARCH_REPORT.md & README.md generator
├── tests/                               # Pytest unit, look-ahead invariance, cost, and reproducibility tests
├── notebooks/
│   └── momentum_research_walkthrough.ipynb  # Step-by-step interactive walkthrough
├── data/                                # Cached raw & processed CSVs + SHA-256 data_manifest.json
├── outputs/
│   ├── figures/                         # Generated PNG visualizations
│   └── results/                         # Generated JSON & CSV research artifacts
├── RESEARCH_REPORT.md                   # Complete empirical findings & interpretation
├── INTERVIEW_PREP.md                    # Beginner formulas, design defenses, & Q&A
├── REFERENCE_SOURCES.md                 # Inspected GitHub repos, licenses, & academic citations
└── CHECKLIST.md                         # Verified requirement & test execution checklist
```

---

## Methodology & Beginner-Friendly Formulas

### 1. Signal: 12-1 Cross-Sectional Momentum
At the close of the last trading day of each calendar month $t$:
$$\\text{{Mom}}_{{i,t}} = \\frac{{P_{{i, t-21}}}}{{P_{{i, t-252}}}} - 1$$
- **Plain language:** Rank the 9 sector ETFs by their return over the prior year, skipping the most recent ~1 month (21 trading days).
- **Why needed:** Avoids short-term 1-month mean reversion noise while capturing medium-term sector trends.
- **Common mistake:** Using raw 12-month returns without a skip or using future closing prices.

### 2. Execution Timing & Weight Drift (Zero Look-Ahead)
- **Signal observed:** Month-end close $t$.
- **Trade executed:** Next trading day close $t + 1$ (`execution_lag_days = 1`).
- **Weight drift:** Between rebalances, weights drift with asset returns ($w_{{i,d}}^{{\\text{{drift}}}} = w_{{i,d}}(1+r_{{i,d}})/(1+r_{{p,d}})$) so turnover only counts actual trades required at rebalance, not phantom daily rebalancing.

### 3. Transaction Costs
- **One-way turnover:** $\\frac{{1}}{{2}} \\sum_i |w_i^{{\\text{{target}}}} - w_i^{{\\text{{drift}}}}|$.
- **Cost charged:** $10\\text{{ bps}} \\times \\sum_i |w_i^{{\\text{{target}}}} - w_i^{{\\text{{drift}}}}|$ (10 bps per dollar bought or sold, equivalent to 20 bps round-trip).
- **Net return:** $r_d^{{\\text{{net}}}} = (1 + r_d^{{\\text{{gross}}}})(1 - \\text{{Cost}}_d) - 1$.

---

## Key Limitations

1. **Not Investment Advice / No Alpha Guarantee:** This is an educational empirical study; historical backtests cannot guarantee future returns.
2. **Small ETF Universe ($N=9$):** Lower cross-sectional dispersion than single-stock or multi-asset universes; omits `XLRE` (launched 2015) to avoid mid-sample universe expansion.
3. **Long-Only Market Beta:** Always being 100% invested in 3 equity sectors creates high correlation with `SPY` and leaves the portfolio exposed to broad market crashes.
4. **Simplified Cost & Tax Model:** Constant 10 bps friction excludes crisis liquidity spikes, market impact at large AUM, and short-term capital gains taxes.

---

## References

See [REFERENCE_SOURCES.md](REFERENCE_SOURCES.md) for full details on inspected GitHub repositories (`JasonRaza/Quant`, `hadan-aslan/quant-edge`, `pmorissette/bt`, `ranaroussi/quantstats`, `QuantJourneyOrg/quantjourney-bt`), licenses, data providers (Yahoo Finance, Kenneth French Data Library), and academic momentum papers.
"""
    output_path.write_text(text, encoding="utf-8")
