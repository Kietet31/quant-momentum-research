# Does Momentum Survive Transaction Costs and Out-of-Sample Testing?

[![Python 3.11+](https://img.shields.io/badge/python-3.11%2B-blue.svg)](https://www.python.org/downloads/)
[![Tests: 21 passed](https://img.shields.io/badge/pytest-21%20passed-brightgreen.svg)](tests/)
[![License: MIT](https://img.shields.io/badge/license-MIT-green.svg)](LICENSE)
[![Reproducibility: Offline Ready](https://img.shields.io/badge/reproducible-offline%20ready-informational.svg)](data/processed/data_manifest.json)

A transparent, fully reproducible empirical quantitative research project built for beginner Quant Research Intern / Junior candidates. Every metric, table, and chart in this repository is generated directly by code from public market data—nothing is hardcoded.

**Quick Navigation:** [Research Report](RESEARCH_REPORT.md) · [Interview Prep](INTERVIEW_PREP.md) · [Walkthrough Notebook](notebooks/momentum_research_walkthrough.ipynb) · [Reference Sources](REFERENCE_SOURCES.md) · [Verification Checklist](CHECKLIST.md)

---

## Research Question & Headline Result

**Core Question:** Does a transparent 12-1 cross-sectional momentum strategy on U.S. sector ETFs produce useful risk-adjusted performance relative to a passive benchmark (`SPY`) and an equal-weight baseline (`EW_9`) after transaction costs, and how does it behave across market regimes?

**Headline Finding:** Momentum generated a higher nominal return than SPY over the full sample, but **statistically indistinguishable risk-adjusted alpha** (HAC p >= 0.05) once market beta, transaction costs, and out-of-sample decay are accounted for.

### Headline Results Summary (Generated from Pipeline Outputs)

#### Full Sample (2001-01-02 to 2025-12-31)
| Strategy | Cum. Return | Ending $10k | CAGR | Ann. Vol | Sharpe | Sortino | Max DD | Max DD Dur (TD) | Turnover/yr | Cost Drag |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Momentum (Gross, 0 bps) | 934.26% | $103,426 | 9.82% | 18.81% | 0.50 | 0.70 | -45.75% | 697 | 265.2% | 0.0 bps |
| Momentum (Net, 10 bps) | 806.04% | $90,604 | 9.24% | 18.81% | 0.47 | 0.66 | -45.91% | 709 | 265.2% | 53.0 bps |
| Equal-Weight 9 (Net, 10 bps) | 740.68% | $84,068 | 8.91% | 18.28% | 0.46 | 0.65 | -53.30% | 890 | 16.9% | 3.4 bps |
| SPY Buy & Hold (Net, 10 bps entry) | 715.76% | $81,576 | 8.78% | 19.19% | 0.44 | 0.63 | -55.19% | 1235 | 2.0% | 0.4 bps |
| Long-Short Top3-Bot3 Spread (Diagnostic) | -40.02% | $5,998 | -2.03% | 15.55% | -0.17 | -0.22 | -55.73% | 5096 | 564.0% | 112.8 bps |

#### Out-of-Sample (2016-01-04 to 2025-12-31)
| Strategy | Cum. Return | Ending $10k | CAGR | Ann. Vol | Sharpe | Sortino | Max DD | Max DD Dur (TD) | Turnover/yr | Cost Drag |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Momentum (Gross, 0 bps) | 235.64% | $33,564 | 12.90% | 18.23% | 0.64 | 0.90 | -30.26% | 179 | 264.2% | 0.0 bps |
| Momentum (Net, 10 bps) | 218.39% | $31,839 | 12.31% | 18.23% | 0.61 | 0.86 | -30.26% | 358 | 264.2% | 52.8 bps |
| Equal-Weight 9 (Net, 10 bps) | 230.26% | $33,026 | 12.72% | 17.11% | 0.66 | 0.92 | -36.72% | 321 | 15.6% | 3.1 bps |
| SPY Buy & Hold (Net, 10 bps entry) | 294.66% | $39,466 | 14.75% | 18.01% | 0.73 | 1.03 | -33.72% | 488 | 0.0% | 0.0 bps |
| Long-Short Top3-Bot3 Spread (Diagnostic) | -26.86% | $7,314 | -3.09% | 15.16% | -0.28 | -0.38 | -34.79% | 2499 | 548.8% | 109.8 bps |

![Cumulative Wealth and Drawdowns](outputs/figures/01_cumulative_wealth_and_drawdowns.png)

![Pre-Declared Parameter Sensitivity](outputs/figures/06_sensitivity_heatmap.png)

See [RESEARCH_REPORT.md](RESEARCH_REPORT.md) for full In-Sample (`2001–2015`), Out-of-Sample (`2016–2025`), CAPM/HAC regressions, regime splits, sector attribution, and sensitivity analysis, and [INTERVIEW_PREP.md](INTERVIEW_PREP.md) for plain-language formula breakdowns and Q&A.

---

## Quickstart & Exact Reproduction Commands

```bash
# 1. Create and activate a virtual environment
python -m venv .venv
# Windows PowerShell: .venv\Scripts\Activate.ps1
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
$$\text{Mom}_{i,t} = \frac{P_{i, t-21}}{P_{i, t-252}} - 1$$
- **Plain language:** Rank the 9 sector ETFs by their return over the prior year, skipping the most recent ~1 month (21 trading days).
- **Why needed:** Avoids short-term 1-month mean reversion noise while capturing medium-term sector trends.
- **Common mistake:** Using raw 12-month returns without a skip or using future closing prices.

### 2. Execution Timing & Weight Drift (Zero Look-Ahead)
- **Signal observed:** Month-end close $t$.
- **Trade executed:** Next trading day close $t + 1$ (`execution_lag_days = 1`).
- **Weight drift:** Between rebalances, weights drift with asset returns ($w_{i,d}^{\text{drift}} = w_{i,d}(1+r_{i,d})/(1+r_{p,d})$) so turnover only counts actual trades required at rebalance, not phantom daily rebalancing.

### 3. Transaction Costs
- **One-way turnover:** $\frac{1}{2} \sum_i |w_i^{\text{target}} - w_i^{\text{drift}}|$.
- **Cost charged:** $10\text{ bps} \times \sum_i |w_i^{\text{target}} - w_i^{\text{drift}}|$ (10 bps per dollar bought or sold, equivalent to 20 bps round-trip).
- **Net return:** $r_d^{\text{net}} = (1 + r_d^{\text{gross}})(1 - \text{Cost}_d) - 1$.

---

## Key Limitations

1. **Not Investment Advice / No Alpha Guarantee:** This is an educational empirical study; historical backtests cannot guarantee future returns.
2. **Small ETF Universe ($N=9$):** Lower cross-sectional dispersion than single-stock or multi-asset universes; omits `XLRE` (launched 2015) to avoid mid-sample universe expansion.
3. **Long-Only Market Beta:** Always being 100% invested in 3 equity sectors creates high correlation with `SPY` and leaves the portfolio exposed to broad market crashes.
4. **Simplified Cost & Tax Model:** Constant 10 bps friction excludes crisis liquidity spikes, market impact at large AUM, and short-term capital gains taxes.

---

## References

See [REFERENCE_SOURCES.md](REFERENCE_SOURCES.md) for full details on inspected GitHub repositories (`JasonRaza/Quant`, `hadan-aslan/quant-edge`, `pmorissette/bt`, `ranaroussi/quantstats`, `QuantJourneyOrg/quantjourney-bt`), licenses, data providers (Yahoo Finance, Kenneth French Data Library), and academic momentum papers.
