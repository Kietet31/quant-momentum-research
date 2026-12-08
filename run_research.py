"""End-to-end CLI runner for the quantitative momentum research pipeline."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

# Allow running directly as `python run_research.py` without editable install
SRC_DIR = Path(__file__).resolve().parent / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from quant_momentum.analysis import run_full_analysis
from quant_momentum.charts import generate_all_charts
from quant_momentum.config import load_config
from quant_momentum.data import load_or_download_data
from quant_momentum.report import write_readme, write_research_report


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Run the reproducible 12-1 sector momentum research pipeline."
    )
    parser.add_argument(
        "--config",
        default="config.yaml",
        help="Path to YAML configuration file (default: config.yaml)",
    )
    parser.add_argument(
        "--offline",
        action="store_true",
        help="Use cached CSV data in data/processed/ instead of downloading.",
    )
    args = parser.parse_args(argv)

    root = Path(__file__).resolve().parent
    config_path = (root / args.config).resolve() if not Path(args.config).is_absolute() else Path(args.config)
    config = load_config(config_path)

    print(f"[1/4] Loading {'cached' if args.offline else 'live'} market & RF data...")
    prices, returns, rf_series, manifest = load_or_download_data(config, offline=args.offline)
    print(
        f"      Loaded {len(prices)} price rows ({prices.index[0].strftime('%Y-%m-%d')} "
        f"to {prices.index[-1].strftime('%Y-%m-%d')}) across {prices.shape[1]} tickers."
    )

    print("[2/4] Running backtest, IS/OOS splits, regimes, attribution, and sensitivity...")
    results = run_full_analysis(config, prices, returns, rf_series)

    print("[3/4] Generating charts in outputs/figures/...")
    saved_figs = generate_all_charts(config, results)
    for fig_path in saved_figs:
        print(f"      Saved {fig_path.name}")

    print("[4/4] Generating RESEARCH_REPORT.md and README.md from computed outputs...")
    write_research_report(config, results, manifest, root / "RESEARCH_REPORT.md")
    write_readme(config, results, root / "README.md")

    print("\n=== VERIFIED HEADLINE SUMMARY ===")
    for p_name in ["full_sample", "in_sample", "out_of_sample"]:
        print(f"\n--- {p_name.upper()} ---")
        p_dict = results["summary"]["periods"][p_name]
        for s_name in ["Momentum_Gross", "Momentum_Net", "EW_9_Net", "SPY_Net"]:
            m = p_dict[s_name]
            print(
                f"  {s_name:15s} | CAGR={m['cagr']*100:6.2f}% | Vol={m['annualized_vol']*100:5.2f}% | "
                f"Sharpe={m['sharpe_ratio']:5.2f} | MaxDD={m['max_drawdown']*100:6.2f}% | "
                f"Turn={m['ann_one_way_turnover']*100:5.1f}%"
            )

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
