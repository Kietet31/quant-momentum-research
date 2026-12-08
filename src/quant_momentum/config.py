"""Typed configuration loader for the momentum research pipeline."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml


@dataclass(frozen=True)
class ResearchConfig:
    """Validated research configuration matching pre-declared design rules."""

    title: str
    initial_capital: float
    sectors: list[str]
    benchmark: str
    data_start: str
    data_end: str
    eval_start: str
    eval_end: str
    in_sample_start: str
    in_sample_end: str
    out_of_sample_start: str
    out_of_sample_end: str
    lookback_days: int
    skip_days: int
    top_k: int
    rebalance_frequency: str
    execution_lag_days: int
    cost_bps: float
    sma_window: int
    vol_window: int
    vol_threshold: float
    cost_bps_grid: list[float]
    lookback_skip_grid: list[tuple[int, int]]
    top_k_grid: list[int]
    rebalance_lag_grid: list[tuple[str, int]]
    raw_dir: Path
    processed_dir: Path
    figures_dir: Path
    results_dir: Path

    @property
    def all_tickers(self) -> list[str]:
        """Return all sector tickers followed by the passive benchmark."""
        return [*self.sectors, self.benchmark]


def load_config(config_path: str | Path = "config.yaml") -> ResearchConfig:
    """Load and validate config.yaml relative to the project root."""
    path = Path(config_path).resolve()
    project_root = path.parent
    raw: dict[str, Any] = yaml.safe_load(path.read_text(encoding="utf-8"))

    sectors = list(raw["universe"]["sectors"])
    top_k = int(raw["strategy"]["top_k"])
    if not (1 <= top_k <= len(sectors)):
        raise ValueError(f"top_k={top_k} must be between 1 and {len(sectors)}")

    lookback_days = int(raw["strategy"]["lookback_days"])
    skip_days = int(raw["strategy"]["skip_days"])
    if lookback_days <= skip_days or skip_days < 0:
        raise ValueError(
            f"Invalid lookback/skip pair: lookback={lookback_days}, skip={skip_days}"
        )

    freq = str(raw["strategy"]["rebalance_frequency"]).upper()
    if freq not in {"M", "Q"}:
        raise ValueError(f"Unsupported rebalance_frequency: {freq}")

    paths = raw["paths"]
    return ResearchConfig(
        title=str(raw["project"]["title"]),
        initial_capital=float(raw["project"]["initial_capital"]),
        sectors=sectors,
        benchmark=str(raw["universe"]["benchmark"]),
        data_start=str(raw["dates"]["data_start"]),
        data_end=str(raw["dates"]["data_end"]),
        eval_start=str(raw["dates"]["eval_start"]),
        eval_end=str(raw["dates"]["eval_end"]),
        in_sample_start=str(raw["dates"]["in_sample_start"]),
        in_sample_end=str(raw["dates"]["in_sample_end"]),
        out_of_sample_start=str(raw["dates"]["out_of_sample_start"]),
        out_of_sample_end=str(raw["dates"]["out_of_sample_end"]),
        lookback_days=lookback_days,
        skip_days=skip_days,
        top_k=top_k,
        rebalance_frequency=freq,
        execution_lag_days=int(raw["strategy"]["execution_lag_days"]),
        cost_bps=float(raw["strategy"]["cost_bps"]),
        sma_window=int(raw["regimes"]["sma_window"]),
        vol_window=int(raw["regimes"]["vol_window"]),
        vol_threshold=float(raw["regimes"]["vol_threshold"]),
        cost_bps_grid=[float(x) for x in raw["sensitivity"]["cost_bps_grid"]],
        lookback_skip_grid=[
            (int(pair[0]), int(pair[1]))
            for pair in raw["sensitivity"]["lookback_skip_grid"]
        ],
        top_k_grid=[int(x) for x in raw["sensitivity"]["top_k_grid"]],
        rebalance_lag_grid=[
            (str(pair[0]).upper(), int(pair[1]))
            for pair in raw["sensitivity"]["rebalance_lag_grid"]
        ],
        raw_dir=(project_root / paths["raw_dir"]).resolve(),
        processed_dir=(project_root / paths["processed_dir"]).resolve(),
        figures_dir=(project_root / paths["figures_dir"]).resolve(),
        results_dir=(project_root / paths["results_dir"]).resolve(),
    )
