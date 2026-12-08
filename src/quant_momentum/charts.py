"""Publication-quality chart generation using matplotlib and seaborn."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import matplotlib.ticker as mtick
import numpy as np
import pandas as pd
import seaborn as sns

from quant_momentum.config import ResearchConfig

PALETTE = {
    "Momentum_Gross": "#4C72B0",
    "Momentum_Net": "#004488",
    "EW_9_Net": "#DD8452",
    "SPY_Net": "#2CA02C",
}


def _apply_style() -> None:
    sns.set_theme(style="whitegrid", context="notebook")
    plt.rcParams.update(
        {
            "figure.dpi": 150,
            "savefig.dpi": 150,
            "axes.titleweight": "bold",
            "axes.titlesize": 12,
            "axes.labelsize": 10,
            "legend.frameon": True,
            "legend.facecolor": "white",
            "legend.framealpha": 0.9,
        }
    )


def generate_all_charts(
    config: ResearchConfig,
    results: dict[str, Any],
) -> list[Path]:
    """Generate all 6 research figures from computed results and save as PNGs."""
    _apply_style()
    config.figures_dir.mkdir(parents=True, exist_ok=True)
    saved: list[Path] = []

    equity_df: pd.DataFrame = results["equity"]
    dd_df: pd.DataFrame = results["drawdowns"]
    daily_df: pd.DataFrame = results["daily_strategies"]
    summary: dict[str, Any] = results["summary"]
    regime_df: pd.DataFrame = results["regime_metrics"]
    sector_df: pd.DataFrame = results["sector_attribution"]
    annual_df: pd.DataFrame = results["annual_returns"]
    sens_costs: pd.DataFrame = results["sensitivity_costs"]
    sens_params: pd.DataFrame = results["sensitivity_params"]

    oos_start = pd.Timestamp(config.out_of_sample_start)

    # 1. Cumulative Wealth (log scale) and Underwater Drawdowns
    fig, (ax1, ax2) = plt.subplots(
        2, 1, figsize=(11, 7.5), sharex=True, gridspec_kw={"height_ratios": [1.5, 1.0]}
    )
    for col, label in [
        ("Momentum_Gross", "Momentum (Gross, 0 bps)"),
        ("Momentum_Net", "Momentum (Net, 10 bps)"),
        ("EW_9_Net", "Equal-Weight 9 Sectors (Net)"),
        ("SPY_Net", "SPY Buy & Hold (Net)"),
    ]:
        ls = "--" if col == "Momentum_Gross" else "-"
        ax1.plot(equity_df.index, equity_df[col], label=label, color=PALETTE[col], linestyle=ls, linewidth=1.8)
    ax1.axvline(oos_start, color="black", linestyle=":", linewidth=1.3, label="OOS Start (2016-01-04)")
    ax1.set_yscale("log")
    ax1.set_ylabel("Portfolio Value ($, Log Scale)")
    ax1.set_title("Cumulative Growth of $10,000 (2001–2025) & Underwater Drawdowns")
    ax1.yaxis.set_major_formatter(mtick.StrMethodFormatter("${x:,.0f}"))
    ax1.legend(loc="upper left", fontsize=8.5)

    for col, label in [
        ("Momentum_Net", "Momentum (Net)"),
        ("EW_9_Net", "Equal-Weight (Net)"),
        ("SPY_Net", "SPY (Net)"),
    ]:
        ax2.plot(dd_df.index, dd_df[col] * 100.0, label=label, color=PALETTE[col], linewidth=1.4)
    ax2.axvline(oos_start, color="black", linestyle=":", linewidth=1.3)
    ax2.set_ylabel("Drawdown (%)")
    ax2.set_xlabel("Date")
    ax2.yaxis.set_major_formatter(mtick.PercentFormatter())
    ax2.legend(loc="lower left", fontsize=8.5)
    ax2.xaxis.set_major_locator(mdates.YearLocator(2))
    ax2.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
    fig.tight_layout()
    p1 = config.figures_dir / "01_cumulative_wealth_and_drawdowns.png"
    fig.savefig(p1)
    plt.close(fig)
    saved.append(p1)

    # 2. In-Sample vs Out-of-Sample Comparison
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.6))
    periods_order = [("in_sample", "In-Sample (2001–2015)"), ("out_of_sample", "Out-of-Sample (2016–2025)")]
    strats_order = [("Momentum_Gross", "Mom Gross"), ("Momentum_Net", "Mom Net"), ("EW_9_Net", "EW-9 Net"), ("SPY_Net", "SPY Net")]
    x = np.arange(len(periods_order))
    width = 0.19

    for i, (s_key, s_lbl) in enumerate(strats_order):
        cagrs = [summary["periods"][p_k][s_key]["cagr"] * 100.0 for p_k, _ in periods_order]
        sharpes = [summary["periods"][p_k][s_key]["sharpe_ratio"] for p_k, _ in periods_order]
        b1 = axes[0].bar(x + (i - 1.5) * width, cagrs, width, label=s_lbl, color=PALETTE[s_key])
        b2 = axes[1].bar(x + (i - 1.5) * width, sharpes, width, label=s_lbl, color=PALETTE[s_key])
        axes[0].bar_label(b1, fmt="%.1f%%", fontsize=7.5, padding=2)
        axes[1].bar_label(b2, fmt="%.2f", fontsize=7.5, padding=2)

    for ax, ylabel, title in [
        (axes[0], "Annualized Return / CAGR (%)", "CAGR: In-Sample vs Out-of-Sample"),
        (axes[1], "Excess Sharpe Ratio", "Sharpe Ratio: In-Sample vs Out-of-Sample"),
    ]:
        ax.set_xticks(x)
        ax.set_xticklabels([lbl for _, lbl in periods_order])
        ax.set_ylabel(ylabel)
        ax.set_title(title)
        ax.legend(fontsize=8)
    axes[0].yaxis.set_major_formatter(mtick.PercentFormatter())
    fig.suptitle("Chronological Sub-Period Comparison", fontsize=13, fontweight="bold", y=1.02)
    fig.tight_layout()
    p2 = config.figures_dir / "02_is_vs_oos_comparison.png"
    fig.savefig(p2, bbox_inches="tight")
    plt.close(fig)
    saved.append(p2)

    # 3. Transaction Cost Sweep & Annual Turnover
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.5, 4.6))
    for p_key, p_lbl, color in [
        ("full_sample", "Full Sample (2001–2025)", "#004488"),
        ("in_sample", "In-Sample (2001–2015)", "#2CA02C"),
        ("out_of_sample", "Out-of-Sample (2016–2025)", "#D62728"),
    ]:
        sub = sens_costs[sens_costs["period"] == p_key].sort_values("cost_bps")
        ax1.plot(sub["cost_bps"], sub["mom_cagr"] * 100.0, marker="o", label=f"Mom Net ({p_lbl})", color=color, linewidth=1.8)
    spy_full = summary["periods"]["full_sample"]["SPY_Net"]["cagr"] * 100.0
    ew_full = summary["periods"]["full_sample"]["EW_9_Net"]["cagr"] * 100.0
    ax1.axhline(spy_full, color=PALETTE["SPY_Net"], linestyle="--", linewidth=1.3, label=f"SPY Full CAGR ({spy_full:.2f}%)")
    ax1.axhline(ew_full, color=PALETTE["EW_9_Net"], linestyle=":", linewidth=1.5, label=f"EW-9 Full CAGR ({ew_full:.2f}%)")
    ax1.set_xlabel("One-Way Transaction Cost (bps)")
    ax1.set_ylabel("Net CAGR (%)")
    ax1.set_title("Net CAGR Decay Across Transaction Cost Levels")
    ax1.yaxis.set_major_formatter(mtick.PercentFormatter())
    ax1.legend(fontsize=7.5)

    ann_turn = daily_df["Mom_OneWay_Turnover"].groupby(daily_df.index.year).sum() * 100.0
    ew_turn = daily_df["EW9_OneWay_Turnover"].groupby(daily_df.index.year).sum() * 100.0
    yrs = ann_turn.index.to_numpy()
    ax2.bar(yrs - 0.18, ann_turn.to_numpy(), width=0.36, label="Momentum One-Way Turnover", color="#004488")
    ax2.bar(yrs + 0.18, ew_turn.to_numpy(), width=0.36, label="EW-9 Rebalance Turnover", color="#DD8452")
    ax2.set_xlabel("Calendar Year")
    ax2.set_ylabel("Annual One-Way Turnover (%)")
    ax2.set_title("Annual Portfolio Turnover: Momentum vs Equal-Weight")
    ax2.yaxis.set_major_formatter(mtick.PercentFormatter())
    ax2.legend(fontsize=8)
    fig.tight_layout()
    p3 = config.figures_dir / "03_transaction_cost_and_turnover.png"
    fig.savefig(p3)
    plt.close(fig)
    saved.append(p3)

    # 4. Market Regimes
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.5, 4.8))
    for ax, dim, title in [
        (ax1, "Trend", "Sharpe Ratio by Trend Regime (Lagged SPY vs SMA200)"),
        (ax2, "Volatility", "Sharpe Ratio by Volatility Regime (Lagged 63d Vol)"),
    ]:
        sub = regime_df[(regime_df["dimension"] == dim) & (regime_df["strategy"].isin(["Momentum_Net", "EW_9_Net", "SPY_Net"]))]
        piv = sub.pivot(index="regime", columns="strategy", values="sharpe_ratio")[["Momentum_Net", "EW_9_Net", "SPY_Net"]]
        piv.plot(kind="bar", ax=ax, color=[PALETTE["Momentum_Net"], PALETTE["EW_9_Net"], PALETTE["SPY_Net"]], rot=12)
        ax.axhline(0.0, color="black", linewidth=0.8)
        ax.set_ylabel("Annualized Sharpe Ratio")
        ax.set_xlabel("")
        ax.set_title(title)
        ax.legend(title="Strategy", fontsize=8)
        for container in ax.containers:
            ax.bar_label(container, fmt="%.2f", fontsize=7.5, padding=2)
    fig.tight_layout()
    p4 = config.figures_dir / "04_market_regimes.png"
    fig.savefig(p4)
    plt.close(fig)
    saved.append(p4)

    # 5. Sector Selection & Calendar-Year Active Returns
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4.8))
    sec_sorted = sector_df.sort_values("selection_freq", ascending=True)
    ax1.barh(sec_sorted["ticker"], sec_sorted["selection_freq"] * 100.0, color="#4C72B0")
    ax1.axvline(100.0 / 3.0, color="black", linestyle="--", linewidth=1.1, label="Uniform Selection (33.3%)")
    ax1.set_xlabel("Months Selected in Top-3 (%)")
    ax1.set_title("Sector Selection Frequency (2001–2025)")
    ax1.xaxis.set_major_formatter(mtick.PercentFormatter())
    ax1.legend(fontsize=8)

    colors_yr = ["#2CA02C" if v >= 0 else "#D62728" for v in annual_df["Mom_Net_vs_SPY"]]
    ax2.bar(annual_df["year"], annual_df["Mom_Net_vs_SPY"] * 100.0, color=colors_yr)
    ax2.axhline(0.0, color="black", linewidth=0.9)
    ax2.set_xlabel("Calendar Year")
    ax2.set_ylabel("Momentum Net minus SPY (%)")
    ax2.set_title("Calendar-Year Excess Return vs SPY")
    ax2.yaxis.set_major_formatter(mtick.PercentFormatter())
    fig.tight_layout()
    p5 = config.figures_dir / "05_sector_and_yearly_attribution.png"
    fig.savefig(p5)
    plt.close(fig)
    saved.append(p5)

    # 6. Pre-Declared Parameter Sensitivity Comparison
    full_params = sens_params[sens_params["period"] == "full_sample"].copy()
    oos_params = sens_params[sens_params["period"] == "out_of_sample"].copy()
    merged_p = full_params[["variant", "sharpe", "cagr"]].merge(
        oos_params[["variant", "sharpe", "cagr"]],
        on="variant",
        suffixes=("_full", "_oos"),
    )
    fig, ax = plt.subplots(figsize=(10.5, 5.2))
    y_pos = np.arange(len(merged_p))
    h = 0.36
    b_full = ax.barh(y_pos - h / 2, merged_p["sharpe_full"], height=h, label="Full Sample (2001–2025)", color="#004488")
    b_oos = ax.barh(y_pos + h / 2, merged_p["sharpe_oos"], height=h, label="Out-of-Sample (2016–2025)", color="#DD8452")
    ax.set_yticks(y_pos)
    ax.set_yticklabels(merged_p["variant"])
    ax.invert_yaxis()
    spy_full_sh = summary["periods"]["full_sample"]["SPY_Net"]["sharpe_ratio"]
    spy_oos_sh = summary["periods"]["out_of_sample"]["SPY_Net"]["sharpe_ratio"]
    ax.axvline(spy_full_sh, color=PALETTE["SPY_Net"], linestyle="--", linewidth=1.3, label="SPY Full Sharpe")
    ax.axvline(spy_oos_sh, color=PALETTE["SPY_Net"], linestyle=":", linewidth=1.5, label="SPY OOS Sharpe")
    ax.bar_label(b_full, fmt="%.2f", fontsize=7.5, padding=3)
    ax.bar_label(b_oos, fmt="%.2f", fontsize=7.5, padding=3)
    ax.set_xlim(0.0, max(0.85, spy_oos_sh + 0.12))
    ax.set_xlabel("Net Excess Sharpe Ratio (at 10 bps)")
    ax.set_title("Pre-Declared Parameter Sensitivity: Full Sample vs Out-of-Sample Sharpe")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.14), ncol=4, fontsize=8)
    fig.tight_layout()
    p6 = config.figures_dir / "06_sensitivity_heatmap.png"
    fig.savefig(p6, bbox_inches="tight")
    plt.close(fig)
    saved.append(p6)

    return saved
