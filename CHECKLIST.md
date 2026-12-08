# Project Verification Checklist

All items below reflect directly verified files, executed pipeline runs, and executed `pytest` tests in this repository.

## 1. Phase-by-Phase Deliverables Checklist

| Requirement | Status | Verified Artifact / Evidence |
|---|---|---|
| **Phase 1: Inspect reference GitHub repos & document licenses** | Completed | Inspected `JasonRaza/Quant` (MIT), `hadan-aslan/quant-edge` (MIT), `pmorissette/bt` (MIT), `ranaroussi/quantstats` (Apache-2.0), `quantopian/empyrical` (Apache-2.0), `QuantJourneyOrg/quantjourney-bt` (Apache-2.0) via GitHub API; 0 lines copied; documented in [REFERENCE_SOURCES.md](REFERENCE_SOURCES.md). |
| **Phase 2: Pre-declared research design** | Completed | Fixed universe (`9` SPDR ETFs + `SPY`), dates (`1999-12-01` warm-up; `2001–2015` IS; `2016–2025` OOS), 12-1 signal, 1-day lag, 10 bps cost, regimes, and sensitivity grid in [config.yaml](config.yaml) before evaluation. |
| **Phase 3: Modular Python package & reproducible setup** | Completed | Separated [data.py](src/quant_momentum/data.py), [signals.py](src/quant_momentum/signals.py), [portfolio.py](src/quant_momentum/portfolio.py), [backtest.py](src/quant_momentum/backtest.py), [metrics.py](src/quant_momentum/metrics.py), [analysis.py](src/quant_momentum/analysis.py), [charts.py](src/quant_momentum/charts.py), [report.py](src/quant_momentum/report.py), [run_research.py](run_research.py), [requirements.txt](requirements.txt), and [pyproject.toml](pyproject.toml). |
| **Phase 4: Momentum, benchmark, baseline, costs, IS/OOS, sensitivity** | Completed | Executed end-to-end via `python run_research.py` (online) and `python run_research.py --offline` (cached CSVs with SHA-256 checksums in [data_manifest.json](data/processed/data_manifest.json)). |
| **Phase 4: All required metrics reported** | Completed | Cumulative & ending wealth, CAGR, Vol, Excess Sharpe, Sortino, Calmar, Max DD & duration (trading/calendar days, peak/trough/recovery), turnover, cost drag, gross vs net, CAPM + Newey-West HAC alpha/beta, and lagged regime splits saved in [summary_metrics.json](outputs/results/summary_metrics.json) and CSVs. |
| **Phase 5: Deep causal/attribution/counterargument analysis** | Completed | Sector attribution, calendar-year attribution, diagnostic long-short spread (`Top3 - Bottom3`), sensitivity grid, and observed-vs-explanation-vs-counterargument table in [RESEARCH_REPORT.md](RESEARCH_REPORT.md). |
| **Phase 6: Deliverable 1 — Runnable Python project** | Completed | `python run_research.py --offline` exited `0` (verified after final edits). |
| **Phase 6: Deliverable 2 — Walkthrough notebook** | Completed | [momentum_research_walkthrough.ipynb](notebooks/momentum_research_walkthrough.ipynb); all 6 code cells executed sequentially in Python with `0` errors. |
| **Phase 6: Deliverable 3 — Unit tests** | Completed | `21/21` `pytest` tests executed and passed after final code edits (`python -m pytest -v`). |
| **Phase 6: Deliverable 4 — README.md** | Completed | Programmatically generated in [README.md](README.md) with setup, run commands, formulas, headline tables, limitations, and references. |
| **Phase 6: Deliverable 5 — RESEARCH_REPORT.md** | Completed | Programmatically generated in [RESEARCH_REPORT.md](RESEARCH_REPORT.md) with 6 PNG charts in `outputs/figures/`. |
| **Phase 6: Deliverable 6 — REFERENCE_SOURCES.md** | Completed | [REFERENCE_SOURCES.md](REFERENCE_SOURCES.md) with repo URLs, licenses, attribution, data sources, and 6 academic references. |
| **Phase 6: Deliverable 7 — INTERVIEW_PREP.md** | Completed | [INTERVIEW_PREP.md](INTERVIEW_PREP.md) with design defenses, 5-part beginner formula breakdowns + numerical examples, 10 interview Q&As, and next steps. |
| **Phase 6: Deliverable 8 — Final checklist** | Completed | This file ([CHECKLIST.md](CHECKLIST.md)). |
| **Teaching requirement (beginner 5-part breakdowns)** | Completed | Included in [RESEARCH_REPORT.md](RESEARCH_REPORT.md) and [INTERVIEW_PREP.md](INTERVIEW_PREP.md) (plain language, why needed, numerical example, common mistake, effect on conclusion). |

---

## 2. Executed Unit & Integrity Tests (`python -m pytest -v`)

Executed after final code edits: **21 passed, 0 failed** (`22.20s`).

| Test File | Tests Executed & Passed | What It Verifies |
|---|---:|---|
| [test_data.py](tests/test_data.py) | 6 passed | Clean matrix acceptance; rejection of NaNs, non-positive prices, unsorted/duplicate dates, and missing tickers; holiday RF alignment. |
| [test_signals_and_lookahead.py](tests/test_signals_and_lookahead.py) | 4 passed | Hand-calculated 12-1 score; strict future-price-mutation look-ahead invariance (`<= t` scores/weights and `<= t+1` portfolio weights unchanged); strictly lagged regime invariance; deterministic alphabetical tie-breaking. |
| [test_portfolio.py](tests/test_portfolio.py) | 4 passed | Top-K weight sum = 1.0 and exact cardinality; equal-weight (`1/N`) and buy-and-hold; dollar-neutral diagnostic long-short weights; exact month-end rebalance dates. |
| [test_backtest_and_costs.py](tests/test_backtest_and_costs.py) | 3 passed | Hand-calculated 4-day drift + 1-day lag + 50 bps cost accounting; 0 bps gross-equals-net identity; buy-and-hold `SPY` compounding matches exact `P_end / P_start - 1` within `1e-12`. |
| [test_metrics.py](tests/test_metrics.py) | 3 passed | Exact CAGR, vol, and Sharpe on alternating return series; drawdown peak/trough/unrecovered duration; CAPM identity (`beta=1, alpha=0`) and synthetic linear relationship (`beta=0.5, alpha=5%`). |
| [test_reproducibility.py](tests/test_reproducibility.py) | 1 passed | Two independent `run_full_analysis` runs yield bit-for-bit identical equity curves, weights, and metrics. |

---

## 3. Known Unmodeled Items & Limitations (Incomplete by Design Scope)

- **No tax drag:** Capital-gains taxes on ~265%/yr turnover vs buy-and-hold `SPY` are not modeled.
- **Flat 10 bps cost assumption:** Crisis-time bid-ask widening (e.g., March 2020) and multi-million-dollar market impact are omitted, though sensitivity from `0` to `50` bps and exact breakeven bps (`17.92 bps` vs `SPY`, `15.65 bps` vs `EW_9`) are reported.
- **No defensive cash / Dual Momentum filter:** Always staying 100% invested in 3 equity sectors leaves the portfolio exposed to broad equity bear markets (recommended as the next pre-declared test).
- **Static 9-ETF universe:** Excludes `XLRE` (launched 2015) and single-stock / multi-asset dispersion.
