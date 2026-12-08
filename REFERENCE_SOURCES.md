# Reference Sources & Attribution

This project was written **100% independently from scratch** in `src/quant_momentum/` and `tests/`. Zero source code lines were copied from any external repository. Below is the Phase 1 inspection log of public GitHub repositories, academic literature, and public datasets that informed the research design, testing discipline, and software architecture.

---

## 1. Public GitHub Repositories Inspected (Phase 1)

| Repository | URL | License (Verified via GitHub API) | Last Pushed | Assessment & What Informed This Project | Code Reused |
|---|---|---|---|---|---|
| **`JasonRaza/Quant`** | https://github.com/JasonRaza/Quant | **MIT** (Copyright 2026 Jason) | 2026-10-11 | Multi-module beginner-to-intermediate quant learning stack (`data_pipeline`, `backtester`, `factors`, `portfolio`, `ml_alpha`, `paper_trading`, REST API, `tests`). Strong emphasis on honest testing where strategies fail under realistic validation. Too large/infra-heavy (Docker/Streamlit/FastAPI) for a focused beginner momentum portfolio project, so we kept our footprint minimal while adopting the clean separation of data, signals, backtest, metrics, and tests. | **0 lines** (architecture inspiration only) |
| **`hadan-aslan/quant-edge`** | https://github.com/hadan-aslan/quant-edge | **MIT** (Copyright 2026 Hadan Aslan) | 2026-08-30 | Focused 12-1 cross-sectional momentum backtest on the 9 original SPDR sector ETFs with explicit `test_no_lookahead.py`, minimal dependencies (`numpy`, `pandas`, `matplotlib`, `statsmodels`, `pytest`), and an explicit commitment to publishing null/inconclusive results honestly. Directly inspired our choice of the 9-SPDR sector ETF universe, our strict future-price-mutation look-ahead invariance test, and our refusal to tune parameters after seeing results. | **0 lines** (conceptual & testing design inspiration only) |
| **`pmorissette/bt`** | https://github.com/pmorissette/bt | **MIT** (Copyright 2015 Philippe Morissette) | 2026-12-07 | Mature composable backtesting library (`bt` / `ffn`). Evaluated and intentionally **not used** as a dependency because its high-level algorithm tree hides exact daily weight drift, turnover accounting, and execution-lag timing from a beginner trying to defend every calculation in an interview. | **0 lines** |
| **`ranaroussi/quantstats`** | https://github.com/ranaroussi/quantstats | **Apache-2.0** | 2026-11-02 | Widely used portfolio analytics toolkit. Inspected structure and metric conventions (252-trading-day annualization, Sharpe, Sortino, drawdown reporting). Formulas were implemented transparently from first principles in `src/quant_momentum/metrics.py` rather than importing an external black box. | **0 lines** |
| **`quantopian/empyrical`** | https://github.com/quantopian/empyrical | **Apache-2.0** | 2024-07-26 | Classic open-source risk/performance metrics reference for CAGR, downside deviation, and CAPM alpha/beta conventions. | **0 lines** |
| **`QuantJourneyOrg/quantjourney-bt`** | https://github.com/QuantJourneyOrg/quantjourney-bt | **Apache-2.0** | 2026-12-05 | Python-native portfolio backtester emphasizing auditable research packets (persisting explicit target weights, fills, and metrics artifacts). Inspired our `outputs/results/` JSON/CSV packet so `RESEARCH_REPORT.md` and `README.md` are generated programmatically from saved results. | **0 lines** |

*(Note: `diaabraham/Quantitative-Finance-Attribution-Analysis` [MIT, pushed 2026-10-25] was also checked via GitHub API for attribution/cost modeling concepts; no code was cloned or copied.)*

---

## 2. Public Market Data & Risk-Free Rate Sources

| Dataset | Provider / Endpoint | Access & Terms | Usage in Project |
|---|---|---|---|
| **Daily Adjusted ETF Prices (`SPY`, `XLB`, `XLE`, `XLF`, `XLI`, `XLK`, `XLP`, `XLU`, `XLV`, `XLY`)** | Yahoo Finance v8 Chart JSON (`query1.finance.yahoo.com/v8/finance/chart/{TICKER}`) | Public unauthenticated HTTP JSON; dividend- and split-adjusted closing prices (`adjclose`) from `1999-12-01` to `2025-12-31`. | Primary price panel (`data/raw/*.csv`, `data/processed/adj_close.csv`), cached locally with SHA-256 checksums in `data/processed/data_manifest.json` for `--offline` reproducibility. |
| **Daily Risk-Free Rate (`RF`)** | Kenneth R. French Data Library (`F-F_Research_Data_Factors_daily_CSV.zip`, CRSP / Ibbotson / ICE BofA 1-Month T-Bill) | Public academic research archive at Tuck School of Business, Dartmouth College (`Copyright Eugene F. Fama and Kenneth R. French`). | Daily risk-free return series used in excess Sharpe ratios, Sortino ratio, and excess-return CAPM regressions. |

---

## 3. Academic Literature Referenced

1. **Jegadeesh, N., & Titman, S. (1993).** *Returns to Buying Winners and Selling Losers: Implications for Stock Market Efficiency.* Journal of Finance, 48(1), 65–91. — Seminal cross-sectional momentum study motivating the 12-month lookback and 1-month skip convention to avoid short-term reversal noise.
2. **Carhart, M. M. (1997).** *On Persistence in Mutual Fund Performance.* Journal of Finance, 52(1), 57–82. — Standardized the 12-1 momentum factor (`UMD` / `MOM`) in asset pricing regressions.
3. **Moskowitz, T. J., & Grinblatt, M. (1999).** *Do Industries Explain Momentum?* Journal of Finance, 54(4), 1249–1290. — Demonstrated that industry/sector momentum is an important component of individual-stock momentum, motivating sector-ETF rotation tests.
4. **Asness, C. S., Moskowitz, T. J., & Pedersen, L. H. (2013).** *Value and Momentum Everywhere.* Journal of Finance, 68(3), 929–985. — Cross-asset and global evidence on momentum premia, turnover, and crash risk.
5. **Daniel, K., & Moskowitz, T. J. (2016).** *Momentum Crashes.* Journal of Financial Economics, 122(2), 221–247. — Explains why momentum suffers severe drawdowns during sharp market rebounds following bear markets (optionality / time-varying beta).
6. **Newey, W. K., & West, K. D. (1987).** *A Simple, Positive Semi-Definite, Heteroskedasticity and Autocorrelation Consistent Covariance Matrix.* Econometrica, 55(3), 703–708. — Basis for our HAC standard errors (`alpha_t_hac`, `alpha_p_hac`) in `src/quant_momentum/metrics.py`.
