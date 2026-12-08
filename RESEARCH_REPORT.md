# Empirical Research Report: Does Momentum Survive Transaction Costs and Out-of-Sample Testing?

> **Generated programmatically from pipeline outputs** (`outputs/results/summary_metrics.json` and CSV artifacts). No metrics in this report are hardcoded or hand-edited.

---

## 1. Executive Summary & Headline Verdict

**Research Question:** Does a transparent 12-1 cross-sectional sector momentum strategy produce useful risk-adjusted performance relative to a passive benchmark (`SPY`) and an equal-weight sector baseline (`EW_9`) after transaction costs, and how does its behavior vary across market regimes?

**Headline Empirical Finding:** Momentum generated a higher nominal return than SPY over the full sample, but **statistically indistinguishable risk-adjusted alpha** (HAC p >= 0.05) once market beta, transaction costs, and out-of-sample decay are accounted for.

- **Full Sample (2001–2025):** Over the full sample, Momentum Gross returned 9.82% CAGR while Momentum Net (10 bps one-way) returned 9.24% CAGR—a cost drag of 53.0 bps/year driven by 265.2% annual one-way turnover.
- **In-Sample (2001–2015):** In-sample (2001–2015), Momentum Net achieved 7.23% CAGR (Sharpe 0.39) vs 4.97% (Sharpe 0.27) for SPY and 6.44% (Sharpe 0.35) for EW-9.
- **Out-of-Sample (2016–2025):** Out-of-sample (2016–2025), Momentum Net achieved 12.31% CAGR (Sharpe 0.61) vs 14.75% (Sharpe 0.73) for SPY and 12.72% (Sharpe 0.66) for EW-9 (HAC alpha vs SPY = -0.92%, p = 0.707).
- **Factor / Market Exposure:** Regressed on SPY excess returns over 2001–2025, Momentum Net exhibits beta = 0.87 (R² = 0.78) and annualized CAPM alpha = 1.50% (Newey-West HAC t = 0.94, p = 0.345). Against EW-9, alpha is 1.00% (HAC t = 0.68, p = 0.495).
- **Breakeven One-Way Cost (Full Sample CAGR parity):** vs SPY = `17.92 bps`; vs EW-9 = `15.65 bps`.

---

## 2. Pre-Declared Hypotheses & Research Design

### 2.1 Hypotheses
- **Null Hypothesis ($H_0$):** Net of 10 bps one-way transaction costs and evaluated out-of-sample (2016–2025), 12-1 cross-sectional sector momentum earns zero risk-adjusted excess alpha relative to `SPY` and `EW_9` ($\alpha_{\text{HAC}} = 0$, net Sharpe $\le$ benchmark Sharpe).
- **Alternative Hypothesis ($H_1$):** Persistent sector trends allow the strategy to achieve positive net risk-adjusted alpha ($\alpha_{\text{HAC}} > 0$) or meaningfully lower drawdowns that survive out-of-sample testing and realistic trading costs.

### 2.2 Universe, Data, and Known Biases
- **Risky Universe (9 Original Select Sector SPDR ETFs):** `XLB, XLE, XLF, XLI, XLK, XLP, XLU, XLV, XLY`
- **Passive Benchmark:** `SPY` (buy-and-hold, 10 bps initial entry cost, zero ongoing rebalance cost)
- **Simple Baseline:** `EW_9` (equal-weight $1/9$ across all 9 sector ETFs, rebalanced on the identical monthly schedule and 10 bps cost model)
- **Data Sources:** Yahoo Finance v8 dividend- and split-adjusted daily close prices (`1999-12-01` to `2025-12-31`, `6561` trading days) and Kenneth R. French Data Library daily 1-month U.S. Treasury Bill rate (`RF`).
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
> - **Small numerical example:** Suppose `XLK` closes at \$100 on Dec 29 (triggering a buy) and jumps +2% to \$102 on Jan 2. A buggy 0-day-lag backtest pretends you bought at \$100 and pocketed the +2% jump; a realistic 1-day-lag backtest earns the prior portfolio on Jan 2 and enters `XLK` at \$102.
> - **Common mistake to avoid:** Calling `prices.pct_change()` and multiplying directly by unshifted `weights` computed from the same day's price.
> - **How it affects conclusions:** Removing unrealistic same-day fills typically trims gross CAGR slightly and eliminates fake short-term reversal/bounce profits.

---

## 3. Signal, Portfolio Construction & Cost Formulas

1. **12-1 Cross-Sectional Momentum Signal:**
   $$\text{Mom}_{i,t} = \frac{P_{i, t-21}}{P_{i, t-252}} - 1$$
   > **Beginner Teaching Box — Why Skip the Most Recent Month (21 Days)?**
   > - **Plain language:** We measure an ETF's return over the past year, *excluding* the last ~1 month.
   > - **Why needed:** Academic research (Jegadeesh & Titman, 1993) documented that stocks/sectors often experience short-term 1-month mean reversion (bounce back from overbuying/overselling) before medium-term 2–12 month trends resume.
   > - **Numerical example:** If `XLE` rose from \$50 (252 days ago) to \$65 (21 days ago) and sits at \$64 today, 12-1 momentum is $65/50 - 1 = +30.0\%$ (ignoring the recent $-1.5\%$ pullback).
   > - **Common mistake:** Using raw 12-0 return and assuming shorter lookbacks always improve live trading; skipping 0 days often increases turnover.
   > - **Impact on conclusion:** Our sensitivity table tests `(252, 21)` vs `(252, 0)` directly so we can see whether the 1-month skip actually helps at the sector-ETF level.

2. **Weight Drift & Transaction Costs:**
   Between monthly rebalances, portfolio weights drift naturally with market returns:
   $$w_{i,d}^{\text{drift}} = \frac{w_{i,d} (1 + r_{i,d})}{1 + \sum_j w_{j,d} r_{j,d}}$$
   On execution day $d$:
   $$\text{TwoWayTurnover}_d = \sum_i |w_{i,d}^{\text{target}} - w_{i,d}^{\text{drift}}|, \quad \text{OneWayTurnover}_d = \frac{1}{2} \text{TwoWayTurnover}_d$$
   $$\text{Cost}_d = \frac{\text{cost\_bps}}{10000} \times \text{TwoWayTurnover}_d, \quad r_{p,d}^{\text{net}} = (1 + r_{p,d}^{\text{gross}})(1 - \text{Cost}_d) - 1$$
   Note: On `eval_start` (`2001-01-02`), entering from 100% cash incurs initial buy cost on $\sum |w_0| = 1.0$ uniformly across `Momentum`, `EW_9`, and `SPY`.

---

## 4. Main Empirical Results (Full, In-Sample, Out-of-Sample)

### 4.1 Full Sample: 2001-01-02 to 2025-12-31
| Strategy | Cum. Return | Ending $10k | CAGR | Ann. Vol | Sharpe | Sortino | Max DD | Max DD Dur (TD) | Turnover/yr | Cost Drag |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Momentum (Gross, 0 bps) | 934.26% | $103,426 | 9.82% | 18.81% | 0.50 | 0.70 | -45.75% | 697 | 265.2% | 0.0 bps |
| Momentum (Net, 10 bps) | 806.04% | $90,604 | 9.24% | 18.81% | 0.47 | 0.66 | -45.91% | 709 | 265.2% | 53.0 bps |
| Equal-Weight 9 (Net, 10 bps) | 740.68% | $84,068 | 8.91% | 18.28% | 0.46 | 0.65 | -53.30% | 890 | 16.9% | 3.4 bps |
| SPY Buy & Hold (Net, 10 bps entry) | 715.76% | $81,576 | 8.78% | 19.19% | 0.44 | 0.63 | -55.19% | 1235 | 2.0% | 0.4 bps |
| Long-Short Top3-Bot3 Spread (Diagnostic) | -40.02% | $5,998 | -2.03% | 15.55% | -0.17 | -0.22 | -55.73% | 5096 | 564.0% | 112.8 bps |

### 4.2 In-Sample: 2001-01-02 to 2015-12-31
| Strategy | Cum. Return | Ending $10k | CAGR | Ann. Vol | Sharpe | Sortino | Max DD | Max DD Dur (TD) | Turnover/yr | Cost Drag |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Momentum (Gross, 0 bps) | 208.15% | $30,815 | 7.81% | 19.19% | 0.41 | 0.58 | -45.75% | 697 | 265.8% | 0.0 bps |
| Momentum (Net, 10 bps) | 184.57% | $28,457 | 7.23% | 19.18% | 0.39 | 0.54 | -45.91% | 709 | 265.8% | 53.2 bps |
| Equal-Weight 9 (Net, 10 bps) | 154.55% | $25,455 | 6.44% | 19.03% | 0.35 | 0.49 | -53.30% | 890 | 17.8% | 3.6 bps |
| SPY Buy & Hold (Net, 10 bps entry) | 106.70% | $20,670 | 4.97% | 19.94% | 0.27 | 0.38 | -55.19% | 1235 | 3.3% | 0.7 bps |
| Long-Short Top3-Bot3 Spread (Diagnostic) | -17.99% | $8,201 | -1.32% | 15.80% | -0.10 | -0.13 | -42.65% | 2582 | 574.1% | 114.8 bps |

### 4.3 Out-of-Sample: 2016-01-04 to 2025-12-31
| Strategy | Cum. Return | Ending $10k | CAGR | Ann. Vol | Sharpe | Sortino | Max DD | Max DD Dur (TD) | Turnover/yr | Cost Drag |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Momentum (Gross, 0 bps) | 235.64% | $33,564 | 12.90% | 18.23% | 0.64 | 0.90 | -30.26% | 179 | 264.2% | 0.0 bps |
| Momentum (Net, 10 bps) | 218.39% | $31,839 | 12.31% | 18.23% | 0.61 | 0.86 | -30.26% | 358 | 264.2% | 52.8 bps |
| Equal-Weight 9 (Net, 10 bps) | 230.26% | $33,026 | 12.72% | 17.11% | 0.66 | 0.92 | -36.72% | 321 | 15.6% | 3.1 bps |
| SPY Buy & Hold (Net, 10 bps entry) | 294.66% | $39,466 | 14.75% | 18.01% | 0.73 | 1.03 | -33.72% | 488 | 0.0% | 0.0 bps |
| Long-Short Top3-Bot3 Spread (Diagnostic) | -26.86% | $7,314 | -3.09% | 15.16% | -0.28 | -0.38 | -34.79% | 2499 | 548.8% | 109.8 bps |

![Cumulative Wealth and Drawdowns](outputs/figures/01_cumulative_wealth_and_drawdowns.png)

![In-Sample vs Out-of-Sample Comparison](outputs/figures/02_is_vs_oos_comparison.png)

### 4.4 Market Exposure & Alpha Regressions (with Newey-West HAC Standard Errors)
| Period | Comparison | Ann. Alpha | Beta | R² | OLS t-stat (p) | HAC t-stat (p) | Info Ratio |
|---|---|---:|---:|---:|---:|---:|---:|
| Full (2001–2025) | Mom Net vs SPY Net | 1.50% | 0.87 | 0.78 | 0.85 (0.398) | 0.94 (0.345) | 0.04 |
| Full (2001–2025) | Mom Net vs EW-9 Net | 1.00% | 0.93 | 0.82 | 0.62 (0.537) | 0.68 (0.495) | 0.05 |
| In-Sample (2001–2015) | Mom Net vs SPY Net | 2.85% | 0.84 | 0.77 | 1.18 (0.236) | 1.35 (0.178) | 0.20 |
| In-Sample (2001–2015) | Mom Net vs EW-9 Net | 1.37% | 0.91 | 0.81 | 0.64 (0.521) | 0.71 (0.475) | 0.09 |
| Out-of-Sample (2016–2025) | Mom Net vs SPY Net | -0.92% | 0.91 | 0.81 | -0.36 (0.718) | -0.38 (0.707) | -0.26 |
| Out-of-Sample (2016–2025) | Mom Net vs EW-9 Net | 0.24% | 0.96 | 0.82 | 0.10 (0.923) | 0.10 (0.919) | -0.02 |

**Interpretation of Main & OOS Results:**
- **Gross vs Net:** Over the full 25-year window, `Momentum_Gross` delivered 9.82% CAGR (Sharpe 0.50), which dropped to 9.24% CAGR (Sharpe 0.47) at 10 bps one-way cost.
- **Drawdowns & Volatility:** `Momentum_Net` recorded annualized volatility of 18.81% and a maximum drawdown of -45.91% (peak `2008-05-20`, trough `2009-03-09`, recovery `2011-02-17`), compared with `SPY_Net` volatility 19.19% and max drawdown -55.19%.
- **Is it real alpha or market beta?** The CAPM regression against `SPY_Net` shows beta = 0.87 and $R^2 = 0.78$. Thus the majority of Momentum's day-to-day variance is simply U.S. equity market exposure, not market-neutral skill. The residual annualized alpha is 1.50% (Newey-West HAC $p = 0.345$), which fails standard statistical significance ($p < 0.05$) unless noted otherwise.
- **Diagnostic Long-Short Spread (`Top3 - Bottom3`):** Removing market beta altogether yields a net CAGR of -2.03% and Sharpe -0.17, directly isolating whether winning sectors actually outperformed losing sectors after costs.

---

## 5. Transaction Costs & Turnover Analysis

| One-Way Cost (bps) | Mom Net CAGR | Mom Net Sharpe | Mom Max DD | Annual Cost Drag | EW-9 Net CAGR | Mom minus EW-9 |
|---:|---:|---:|---:|---:|---:|---:|
| 0 bps | 9.82% | 0.50 | -45.75% | 0.0 bps | 8.95% | 0.87% |
| 5 bps | 9.53% | 0.49 | -45.83% | 26.5 bps | 8.93% | 0.60% |
| 10 bps | 9.24% | 0.47 | -45.91% | 53.0 bps | 8.91% | 0.33% |
| 25 bps | 8.37% | 0.43 | -46.16% | 132.6 bps | 8.85% | -0.48% |
| 50 bps | 6.94% | 0.36 | -46.56% | 265.2 bps | 8.76% | -1.82% |

![Transaction Cost Sensitivity and Annual Turnover](outputs/figures/03_transaction_cost_and_turnover.png)

**Observations on Costs & Turnover:**
- `Momentum_Net` turned over 265.2% one-way per year on average (vs 16.9% for monthly rebalanced `EW_9_Net` and 2.0% for buy-and-hold `SPY_Net`).
- At 10 bps one-way (20 bps round-trip), annual cost drag is 53.0 bps/year. If realistic institutional/retail execution costs rise to 25–50 bps (including bid-ask spread and market impact during volatile month-ends), net CAGR falls to 8.37% (at 25 bps) and 6.94% (at 50 bps).

---

## 6. Market Regime Behavior

All regimes are classified using strictly 1-day-lagged `SPY` indicators so no future return leaks into regime assignment.

| Dimension | Regime | % of Days | Strategy | Ann. Return | Ann. Vol | Sharpe |
|---|---|---:|---|---:|---:|---:|
| Trend | Downtrend (SPY < SMA200) | 26.1% | Momentum_Net | 7.54% | 27.90% | 0.33 |
| Trend | Downtrend (SPY < SMA200) | 26.1% | EW_9_Net | 6.08% | 29.11% | 0.28 |
| Trend | Downtrend (SPY < SMA200) | 26.1% | SPY_Net | 4.53% | 30.69% | 0.24 |
| Trend | Uptrend (SPY >= SMA200) | 73.9% | Momentum_Net | 9.84% | 14.29% | 0.61 |
| Trend | Uptrend (SPY >= SMA200) | 73.9% | EW_9_Net | 9.92% | 12.40% | 0.69 |
| Trend | Uptrend (SPY >= SMA200) | 73.9% | SPY_Net | 10.31% | 12.90% | 0.69 |
| Volatility | Stressed (Vol >= 20%) | 24.8% | Momentum_Net | 9.43% | 26.81% | 0.41 |
| Volatility | Stressed (Vol >= 20%) | 24.8% | EW_9_Net | 9.89% | 28.74% | 0.42 |
| Volatility | Stressed (Vol >= 20%) | 24.8% | SPY_Net | 9.57% | 30.00% | 0.40 |
| Volatility | Calm (Vol < 20%) | 75.2% | Momentum_Net | 9.17% | 15.29% | 0.53 |
| Volatility | Calm (Vol < 20%) | 75.2% | EW_9_Net | 8.59% | 13.14% | 0.56 |
| Volatility | Calm (Vol < 20%) | 75.2% | SPY_Net | 8.52% | 13.90% | 0.53 |

![Performance Across Market Regimes](outputs/figures/04_market_regimes.png)

**Regime Observations:**
- **Trend Regimes:** During `Downtrend` days (26.1% of the sample), `Momentum_Net` achieved Sharpe 0.33 vs 0.24 for `SPY_Net` (modest relative protection from rotating away from lagging sectors in 2008 and 2022), while still suffering sharp equity-beta drawdowns because the portfolio stays 100% invested in 3 equity sectors. During `Uptrend` days (73.9% of the sample), `Momentum_Net` recorded Sharpe 0.61 vs 0.69 for `SPY_Net`, trailing in steady bull markets.
- **Volatility Regimes:** In `Calm` markets, `Momentum_Net` earned Sharpe 0.53 vs 0.56 for `EW_9_Net`; in `Stressed` markets (`Vol >= 20%`), `Momentum_Net` earned Sharpe 0.41 vs 0.42 for `EW_9_Net`, showing no crisis-volatility edge over simple equal weighting.

---

## 7. Return Attribution: Sectors & Calendar Years

| Ticker | Months in Top-3 | Avg Daily Weight | Mom Ann. Contrib | EW-9 Ann. Contrib | Active Contrib | Buy & Hold CAGR |
|---|---:|---:|---:|---:|---:|---:|
| XLY | 41.5% | 13.8% | 2.26% | 1.40% | 0.86% | 10.64% |
| XLK | 40.9% | 13.7% | 2.05% | 1.46% | 0.60% | 10.60% |
| XLI | 28.6% | 9.6% | 1.42% | 1.17% | 0.25% | 8.59% |
| XLE | 31.2% | 10.3% | 1.40% | 1.16% | 0.25% | 6.88% |
| XLV | 31.6% | 10.6% | 1.27% | 1.11% | 0.17% | 8.90% |
| XLF | 30.2% | 10.0% | 1.08% | 0.98% | 0.10% | 5.45% |
| XLB | 32.6% | 10.8% | 0.69% | 1.17% | -0.47% | 8.29% |
| XLU | 36.9% | 12.1% | 0.55% | 0.98% | -0.43% | 7.53% |
| XLP | 26.6% | 8.9% | 0.41% | 0.83% | -0.42% | 6.67% |

![Sector Selection and Annual Excess Returns](outputs/figures/05_sector_and_yearly_attribution.png)

**Attribution Highlights:**
- **Most / Least Contributing Sectors:** `XLY` contributed the highest annualized return to Momentum (2.26%/yr, selected in 41.5% of months), while `XLP` contributed the least (0.41%/yr, selected in 26.6% of months).
- **Calendar-Year Consistency:** `Momentum_Net` beat `SPY_Net` in **11 out of 25 calendar years** (44.0%).
  - Best relative year vs `SPY`: **2022** (`Momentum_Net` 8.41% vs `SPY_Net` -18.18%, spread 26.59%).
  - Worst relative year vs `SPY`: **2023** (`Momentum_Net` 11.15% vs `SPY_Net` 26.18%, spread -15.03%).

---

## 8. Pre-Declared Sensitivity & Fragility Analysis

| Parameter Group | Variant | Full CAGR | Full Sharpe | Full Turnover | OOS CAGR | OOS Sharpe |
|---|---|---:|---:|---:|---:|---:|
| lookback_skip | LB=252, Skip=21 | 9.24% | 0.47 | 265.2% | 12.31% | 0.61 |
| lookback_skip | LB=252, Skip=0 | 7.83% | 0.41 | 286.2% | 11.66% | 0.58 |
| lookback_skip | LB=189, Skip=21 | 8.06% | 0.41 | 313.0% | 12.13% | 0.59 |
| lookback_skip | LB=126, Skip=21 | 7.77% | 0.40 | 366.4% | 11.28% | 0.55 |
| top_k | Top-K=2 | 8.54% | 0.42 | 312.5% | 10.30% | 0.48 |
| top_k | Top-K=3 | 9.24% | 0.47 | 265.2% | 12.31% | 0.61 |
| top_k | Top-K=4 | 8.11% | 0.42 | 195.8% | 11.40% | 0.58 |
| top_k | Top-K=5 | 8.22% | 0.43 | 159.2% | 10.92% | 0.56 |
| rebalance_lag | Freq=M, Lag=1d | 9.24% | 0.47 | 265.2% | 12.31% | 0.61 |
| rebalance_lag | Freq=M, Lag=0d | 9.45% | 0.48 | 264.6% | 12.25% | 0.60 |
| rebalance_lag | Freq=Q, Lag=1d | 8.68% | 0.44 | 141.6% | 10.44% | 0.51 |

![Parameter Sensitivity Full vs Out-of-Sample](outputs/figures/06_sensitivity_heatmap.png)

**Fragility Assessment:**
- Across all 11 pre-declared variants, Full-Sample Net Sharpe spans `0.40–0.48` and Out-of-Sample Net Sharpe spans `0.48–0.61`—every single variant trails `SPY_Net`'s OOS Sharpe of `0.73`.
- Removing the 1-month skip (`LB=252, Skip=0`) lowered Full-Sample CAGR from 9.24% to 7.83% and raised annual turnover from 265.2% to 286.2%, confirming the academic skip convention adds incremental value even though the overall sector-momentum edge does not beat `SPY` out-of-sample.

---

## 9. Observed Facts vs. Possible Explanations & Counterarguments

To practice rigorous scientific thinking, we separate **what we directly observed in the data** from **possible economic explanations** and **counterarguments**:

| Dimension | Directly Observed in Output | Possible Economic Explanation (Not Proven Causal) | Counterargument / Alternative View |
|---|---|---|---|
| **Market Beta & Alpha** | CAPM $R^2 = 0.78$ and beta = 0.87; HAC $p$-value vs `SPY` = 0.345. | Long-only sector momentum is primarily an equity-beta tilt toward recent sector winners rather than an orthogonal alpha source. | A 9-sector universe is very small and cross-sectionally correlated compared with 500+ individual stocks, starving cross-sectional dispersion. |
| **In-Sample vs OOS** | IS Sharpe 0.39 vs OOS Sharpe 0.61; SPY OOS Sharpe 0.73. | Post-2015 U.S. markets saw mega-cap Tech (`XLK` / cap-weighted `SPY`) dominate, and crowded factor ETFs may have compressed simple sector-momentum premia. | A 10-year OOS window has substantial sampling noise (standard error of annualized Sharpe over 10 yrs is roughly $1/\sqrt{10} \approx 0.32$), so underperformance could partly be bad luck or a single cycle. |
| **Costs & Turnover** | Annual one-way turnover = 265.2%, causing 53.0 bps/yr drag at 10 bps. | Monthly ranking near the Top-3 boundary triggers frequent swaps between closely ranked sectors, burning gross gains in trading friction. | Using buffer rules (e.g., hold until rank drops below 5) or quarterly rebalancing could cut turnover without overfitting—worth testing next as a pre-declared follow-up. |
| **Sector Concentration** | Top-3 equal weighting puts $33.3\%$ into each selected sector vs cap-weighted `SPY`. | Sector concentration increases idiosyncratic risk (higher volatility than `SPY`) during sharp sector rotations (e.g., 2008 Financials, 2022 Energy/Tech). | An absolute-momentum filter (shifting to T-bills when top sectors have negative 12-month returns) might cut crash drawdowns, though it sacrifices upside during V-shaped recoveries. |

---

## 10. Limitations & Next Steps

1. **No Defensive Cash / Absolute Momentum Filter:** Always holding 3 equity sectors leaves the portfolio exposed to full equity bear markets.
2. **Simple Cost Model:** Assumes flat 10 bps one-way friction; ignores intraday bid-ask widening during crashes (e.g., March 2020) and dividend tax drag in taxable accounts.
3. **Small Universe ($N=9$):** With only 9 SPDR ETFs, cross-sectional dispersion is much lower than single-stock or multi-asset (equities + bonds + commodities) momentum.
4. **Next Hypotheses to Test (Pre-Declared):**
   - Add a **20-30% turnover buffer** (enter top 3, exit only if rank falls below 5) to reduce cost drag.
   - Test **Dual Momentum** (require 12-month excess return $> 0$ over T-bills, else hold `SHY`/cash).
   - Compare **equal-weighted Top-3 vs inverse-volatility weighted Top-3**.
