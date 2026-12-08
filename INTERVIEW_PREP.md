# Quant Research Interview Preparation Guide

This guide prepares you to defend every design choice, mathematical formula, empirical result, and limitation of **"Does Momentum Survive Transaction Costs and Out-of-Sample Testing?"** in a Quant Research Intern or Junior Researcher interview.

---

## 1. Key Research Decisions (And How to Defend Them)

| Decision | What We Chose | Why (Defensible Rationale) | What Happens If You Do It Wrong |
|---|---|---|---|
| **Universe** | 9 original Select Sector SPDR ETFs (`XLB, XLE, XLF, XLI, XLK, XLP, XLU, XLV, XLY`) | Liquid, low-fee, continuous history since Dec 1998; avoids penny stocks, delisting survivorship gaps, and mid-sample additions like `XLRE` (launched 2015). | Adding `XLRE` mid-backtest or cherry-picking winning thematic ETFs creates survivorship / hindsight bias. |
| **Benchmark & Baseline** | `SPY` (passive cap-weighted market) + `EW_9` (monthly equal-weight 1/9 across the 9 sectors) | `SPY` tests whether you beat the broad market; `EW_9` isolates whether **momentum ranking** adds value over naive equal-weighting of the same 9 ETFs. | Comparing a concentrated sector portfolio only to `SPY` confuses equal-weight rebalancing effects with momentum skill. |
| **Chronological Split** | Warm-up: `1999-12-01` to `2000-12-29`; IS: `2001–2015`; OOS: `2016–2025` | Prevents post-hoc parameter selection; 15-year IS includes Dot-com bust + 2008 GFC, and 10-year OOS includes COVID-19 + 2022 inflation shock + 2023–2025 AI rally. | Optimizing parameters on 2001–2025 and calling it a "backtest" overstates Sharpe via multiple testing. |
| **Execution Timing** | Observe signal at month-end close $t$; execute at next trading day close $t+1$ (`execution_lag_days = 1`) | Ensures all closing prices needed to rank sectors are strictly known before orders are placed. | Executing at day $t$'s close introduces look-ahead bias and artificially inflates returns (`Lag=0d` raises full-sample Sharpe from `0.47` to `0.48` and IS CAGR from `7.23%` to `7.62%`). |
| **Weight Drift** | Daily drift $w_{i,d}^{\text{drift}} = w_{i,d}(1+r_{i,d})/(1+r_{p,d})$ | Only rebalances back to $1/3$ once a month; accurately tracks intra-month exposure and true turnover at rebalance. | Re-setting target weights daily without charging daily turnover hides massive trading costs. |
| **Statistical Inference** | CAPM excess-return regression with Newey-West (1987) HAC standard errors | Financial returns exhibit volatility clustering and mild autocorrelation; HAC prevents overstated $t$-statistics. | Reporting unadjusted Sharpe differences without testing market-beta exposure (`R² = 0.78`) mistakes beta for alpha. |

---

## 2. Core Formulas Explained for Beginners (With Numerical Examples)

### A. 12-1 Cross-Sectional Momentum Signal
$$\text{Mom}_{i,t} = \frac{P_{i, t-21}}{P_{i, t-252}} - 1$$
- **Plain language:** How much an ETF rose over the past year, ignoring the last ~1 month (21 trading days).
- **Why needed:** Captures medium-term sector trends while skipping short-term 1-month bounce/reversal noise.
- **Numerical example:** If `XLK` was \$100 exactly 252 trading days ago, \$120 at 21 trading days ago, and \$118 today, $\text{Mom} = 120/100 - 1 = +20.0\%$ (we ignore the recent drop from \$120 to \$118).
- **Common mistake:** Using $P_t / P_{t-252} - 1$ (`Skip=0`). In our sensitivity check, removing the 1-month skip cut full-sample Net CAGR from **9.24%** to **7.83%** and increased turnover from **265.2%** to **286.2%/yr**.
- **Effect on conclusion:** Even with the optimal `252/21` lookback/skip convention, sector momentum still lacked statistically significant alpha after costs and out-of-sample.

### B. One-Way vs. Two-Way Turnover and Transaction Costs
$$\text{TwoWay}_d = \sum_i |w_{i,d}^{\text{target}} - w_{i,d}^{\text{drift}}|, \quad \text{OneWay}_d = \frac{1}{2}\text{TwoWay}_d, \quad \text{Cost}_d = \frac{\text{bps}}{10{,}000} \times \text{TwoWay}_d$$
- **Plain language:** Whenever you sell \$1 of one ETF and buy \$1 of another, two-way volume is \$2 (one-way turnover is 100% of portfolio value, and you pay 10 bps on the sell + 10 bps on the buy = 20 bps round-trip).
- **Why needed:** Gross backtests ignore trading friction; high-turnover signals often vanish net of spreads and commissions.
- **Numerical example:** Suppose your \$10,000 portfolio holds 33.3% each in `XLK, XLY, XLI` (ignoring tiny drift) and swaps `XLI` for `XLE`. You sell 33.3% of `XLI` and buy 33.3% of `XLE`. Two-way trade = $|0 - 0.333| + |0.333 - 0| = 0.667$ (66.7%), one-way turnover = **33.3%**, and at 10 bps per dollar traded, $\text{Cost} = 0.001 \times 0.667 = 0.0667\%$ (**6.67 bps** of portfolio value).
- **Common mistake:** Charging 10 bps on *one-way* turnover (half-counting the round-trip) or forgetting initial portfolio entry cost.
- **Effect on conclusion:** Over 25 years, **265.2%/yr** one-way turnover generated **53.0 bps/yr** cost drag, trimming CAGR from **9.82%** (gross) to **9.24%** (net) and turning \$103,426 gross ending wealth into \$90,604 net.

### C. Excess Sharpe Ratio & Compound Annual Growth Rate (CAGR)
$$\text{CAGR} = (1 + R_{\text{cum}})^{252 / N_{\text{days}}} - 1, \qquad \text{Sharpe} = \frac{\overline{r_p - r_f} \times 252}{\sigma(r_p - r_f) \times \sqrt{252}}$$
- **Plain language:** CAGR is your smoothed annual compound growth rate; Sharpe measures annual return *above T-bills* per unit of annual volatility.
- **Why needed:** Arithmetic average return ignores volatility drag (compounding math), and raw returns ignore how much risk or risk-free yield was available.
- **Numerical example:** Earning +50% in Year 1 and -50% in Year 2 gives an arithmetic mean of 0%, yet \$100 becomes \$150 then \$75—a cumulative loss of -25% ($\text{CAGR} = 0.75^{0.5} - 1 = -13.4\%$).
- **Common mistake:** Computing Sharpe without subtracting `RF` (`sharpe_zero_rf`), which overstates Sharpe in higher-rate periods like 2022–2025 when T-bills yielded 4–5%.
- **Effect on conclusion:** `Momentum_Net` achieved a full-sample excess Sharpe of **0.47** vs `EW_9_Net` (**0.46**) and `SPY_Net` (**0.44**)—virtually identical risk-adjusted performance, and **lower** out-of-sample (**0.61** vs `SPY` **0.73**).

### D. CAPM Alpha, Beta, and Newey-West HAC $t$-Statistic
$$r_{p,t} - r_{f,t} = \alpha + \beta (r_{m,t} - r_{f,t}) + \varepsilon_t$$
- **Plain language:** Splits strategy returns into two pieces: $\beta$ (how much it moves simply because the stock market `SPY` moved) and $\alpha$ (the annualized leftover return that `SPY` cannot explain).
- **Why needed:** To distinguish true selection skill from passive equity market exposure.
- **Numerical example:** If `SPY` rises +10% above T-bills and your strategy has $\beta = 0.87$, you would expect $+8.7\%$ just from market exposure; if your strategy earned $+10.2\%$ above T-bills, $\alpha = +1.5\%$.
- **Common mistake:** Assuming positive $\alpha$ means skill without checking the $t$-statistic / $p$-value. With 25 years of volatile equity returns ($\text{tracking error} \approx 9.2\%$), a $+1.5\%$ annualized alpha has a standard error near $9.2\% / \sqrt{25} \approx 1.8\%$, giving $t < 1.0$.
- **Effect on conclusion:** Full-sample CAPM alpha vs `SPY` is **+1.50%/yr** with **HAC $t = 0.94$ ($p = 0.345$)**, and OOS alpha is **-0.92%/yr** ($p = 0.707$). We cannot reject the null hypothesis of zero skill.

---

## 3. Likely Quant Interview Questions & Defensible Answers

1. **"Did your momentum strategy beat the market? Should a fund trade it?"**
   - *Answer:* **No, not as a standalone strategy.** While `Momentum_Net` compounded slightly higher nominally over 2001–2025 (**9.24%** vs `SPY` **8.78%** and `EW_9` **8.91%**), its risk-adjusted Sharpe was virtually indistinguishable (**0.47** vs **0.44** `SPY` / **0.46** `EW_9`), its CAPM alpha vs `SPY` was statistically zero (**+1.50%/yr**, HAC $p = 0.345$), and in the 10-year **out-of-sample** window (2016–2025) it underperformed both `SPY` (**12.31%** vs **14.75%**, Sharpe **0.61** vs **0.73**) and `EW_9` (**12.72%**, Sharpe **0.66**). A diagnostic market-neutral `Top3 - Bottom3` spread actually lost **-2.03%/yr** net.

2. **"Why did it look decent in 2001–2015 and then underperform in 2016–2025?"**
   - *Answer:* In 2001–2015, `Momentum_Net` beat `SPY` (**7.23%** vs **4.97%**) largely because it rotated out of Financials during 2008, trimming max drawdown from **-55.19%** (`SPY`) to **-45.91%**. In 2016–2025, market leadership became highly concentrated in mega-cap Tech (driving cap-weighted `SPY` to **14.75%** CAGR) while sharp factor/rate rotations (e.g., 2022 Energy surge followed by 2023 AI Tech rebound) whipsawed a lagging 12-1 monthly rotation—`Momentum_Net` beat `SPY` in only **1 of 10** OOS years (2022, `+26.59%` spread) and trailed in the other 9.

3. **"How do you know your code has zero look-ahead bias?"**
   - *Answer:* Three safeguards: (1) signals use strictly lagged prices `shift(21) / shift(252) - 1`; (2) `execution_lag_days = 1` shifts execution to the close of the *next* trading day; (3) we wrote an automated `pytest` invariance test (`test_strict_no_lookahead_invariance`) that multiplies all prices strictly after signal date $t$ by 3.7x (and crushes `XLE` by 0.1x) and asserts that scores on $\le t$, target weights on $t$, and portfolio weights through $t+1$ remain bit-for-bit identical.

4. **"Why is your long-short spread (`Top3 - Bottom3`) negative (-2.03%/yr) when academic papers find positive momentum?"**
   - *Answer:* Academic Jegadeesh-Titman momentum uses **hundreds of individual stocks** (high cross-sectional dispersion) and typically ignores real-world transaction costs. On just **9 broad sector ETFs**, cross-sectional correlation is high, dispersion is low, and monthly turnover on a 6-leg long-short portfolio explodes to **564%/yr** (**112.8 bps/yr** cost drag at 10 bps). Moreover, individual sectors mean-revert faster after sharp macro shocks than diversified stock deciles.

5. **"Why include `EW_9` in addition to `SPY`?"**
   - *Answer:* `SPY` is cap-weighted (currently ~30%+ Technology), whereas our Momentum strategy is equal-weighted across 3 sectors. Comparing `Momentum_Net` against `EW_9_Net` (equal-weighted 1/9 across the same 9 sectors) removes the cap-weight vs equal-weight structural difference. Full-sample `Momentum_Net` beat `EW_9_Net` by only **+0.33%/yr** CAGR (HAC alpha $p = 0.495$) and trailed `EW_9_Net` OOS (**12.31%** vs **12.72%**).

6. **"How sensitive is your conclusion to transaction cost assumptions?"**
   - *Answer:* At **0 bps** (gross), Momentum beats `SPY` by +1.04%/yr CAGR over 25 years. Breakeven one-way cost for full-sample CAGR parity is **17.92 bps vs SPY** and **15.65 bps vs EW-9**. Above 18 bps one-way—or in the 2016–2025 OOS period even at **0 bps** (`12.90%` gross vs `SPY 14.75%`)—Momentum loses.

7. **"How does the strategy behave across market regimes?"**
   - *Answer:* Using strictly 1-day-lagged `SPY` regimes: in **Downtrends (`SPY < SMA200`, 26.1% of days)**, `Momentum_Net` achieved Sharpe **0.33** vs `SPY` **0.24** (modest defensive rotation benefit, e.g., 2008 and 2022). In **Uptrends (`SPY >= SMA200`, 73.9% of days)**, `Momentum_Net` achieved Sharpe **0.61** vs `SPY` **0.69** (lagging because equal-weight sector rotation trails cap-weighted bull markets and suffers whipsaws). Across **Calm (`Vol < 20%`)** vs **Stressed (`Vol >= 20%`)**, Sharpe differences vs `EW_9_Net` were small (`0.53 vs 0.56` in Calm; `0.41 vs 0.42` in Stressed).

8. **"Why did you use Newey-West HAC standard errors instead of plain OLS?"**
   - *Answer:* Equity excess returns have heteroskedasticity (volatility clustering in 2008, 2020) and mild serial correlation. Classical OLS assumes i.i.d. residuals; Newey-West HAC corrects standard errors for autocorrelation up to automatic lag $L = \lfloor 4(T/100)^{2/9} \rfloor$ (`10` lags full-sample, `8` lags IS/OOS).

9. **"Did you test other parameters to see if your result is fragile?"**
   - *Answer:* Yes—we pre-declared 11 variants in `config.yaml` before running the backtest: lookback/skip `(252,21), (252,0), (189,21), (126,21)`, `Top-K = 2, 3, 4, 5`, and `Monthly/Quarterly` + `0d/1d lag`. Every single variant in the grid produced OOS Sharpe between **0.48 and 0.61**, never coming close to `SPY`'s OOS Sharpe of **0.73**. That rules out the excuse that "we just picked the wrong lookback."

10. **"What would you test next if you had another two weeks?"**
    - *Answer:* Three clean, pre-declared extensions: (a) **Dual Momentum** (add an absolute trend filter shifting to `SHY`/T-bills when top sectors have negative 12-month excess return); (b) **Rank Hysteresis / Buffer** (buy Top-3, hold until rank drops below 5 to cut turnover below 150%/yr); (c) **Expanded Multi-Asset or Single-Stock Universe** (adding fixed income, commodities, international equities, or Russell 1000 stocks where cross-sectional dispersion is much higher).

---

## 4. Honest Limitations to State Proactively

- **Educational 9-ETF universe:** Small $N=9$ limits dispersion and omits `XLRE` (launched 2015).
- **No tax or crisis-liquidity modeling:** Taxes on 265%/yr turnover in a taxable account would severely worsen net returns compared to buy-and-hold `SPY`.
- **Single historical realization:** 25 years is long for ETFs, yet still only one macroeconomic path (and 10-year OOS Sharpe has a standard error of roughly $1/\sqrt{10} \approx 0.32$).
