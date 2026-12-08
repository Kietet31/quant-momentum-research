"""Data acquisition, validation, and manifest creation for ETF prices and risk-free rates."""

from __future__ import annotations

import datetime as dt
import hashlib
import io
import json
import warnings
import zipfile
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import requests

from quant_momentum.config import ResearchConfig

YAHOO_CHART_URL = "https://query1.finance.yahoo.com/v8/finance/chart/{ticker}"
KEN_FRENCH_DAILY_URL = (
    "https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/ftp/"
    "F-F_Research_Data_Factors_daily_CSV.zip"
)
REQUEST_HEADERS = {"User-Agent": "Mozilla/5.0 (compatible; QuantResearch/0.1)"}


def _date_to_unix_utc(date_str: str, end_of_day: bool = False) -> int:
    """Convert YYYY-MM-DD date string to UTC epoch seconds."""
    parsed = dt.datetime.strptime(date_str, "%Y-%m-%d").replace(tzinfo=dt.timezone.utc)
    if end_of_day:
        parsed = parsed + dt.timedelta(days=1)
    return int(parsed.timestamp())


def fetch_yahoo_chart(
    ticker: str,
    start_date: str,
    end_date: str,
    timeout: int = 20,
) -> pd.DataFrame:
    """Fetch daily OHLC and adjusted close data from Yahoo Finance v8 chart JSON."""
    params = {
        "period1": _date_to_unix_utc(start_date, end_of_day=False),
        "period2": _date_to_unix_utc(end_date, end_of_day=True),
        "interval": "1d",
        "events": "div,split",
    }
    resp = requests.get(
        YAHOO_CHART_URL.format(ticker=ticker),
        params=params,
        headers=REQUEST_HEADERS,
        timeout=timeout,
    )
    resp.raise_for_status()
    payload = resp.json()

    chart = payload.get("chart", {})
    if chart.get("error"):
        raise RuntimeError(f"Yahoo Finance API error for {ticker}: {chart['error']}")
    results = chart.get("result") or []
    if not results:
        raise RuntimeError(f"Empty Yahoo Finance response for {ticker}")

    res = results[0]
    timestamps = res.get("timestamp") or []
    indicators = res.get("indicators", {})
    quote = (indicators.get("quote") or [{}])[0]
    adjclose = (indicators.get("adjclose") or [{}])[0].get("adjclose")

    if not timestamps or adjclose is None:
        raise RuntimeError(f"Missing timestamp or adjclose for {ticker}")

    # Convert market timestamps to US/Eastern calendar dates so daily bars align cleanly.
    dates = pd.to_datetime(timestamps, unit="s", utc=True).tz_convert("America/New_York").normalize().tz_localize(None)

    df = pd.DataFrame(
        {
            "date": dates,
            "close": quote.get("close"),
            "adj_close": adjclose,
            "volume": quote.get("volume"),
        }
    )
    df = df.dropna(subset=["adj_close"]).drop_duplicates(subset=["date"], keep="last")
    df = df.sort_values("date").set_index("date")
    df.index.name = "date"
    return df.loc[(df.index >= pd.Timestamp(start_date)) & (df.index <= pd.Timestamp(end_date))]


def fetch_ken_french_daily_rf(timeout: int = 20) -> pd.DataFrame:
    """Download and parse Kenneth French daily Fama-French factors (in decimal form)."""
    resp = requests.get(KEN_FRENCH_DAILY_URL, headers=REQUEST_HEADERS, timeout=timeout)
    resp.raise_for_status()

    with zipfile.ZipFile(io.BytesIO(resp.content)) as zf:
        csv_names = [n for n in zf.namelist() if n.lower().endswith(".csv")]
        if not csv_names:
            raise RuntimeError("No CSV found in Kenneth French daily zip archive")
        raw_text = zf.read(csv_names[0]).decode("utf-8", errors="replace")

    rows: list[tuple[pd.Timestamp, float, float, float, float]] = []
    for line in raw_text.splitlines():
        parts = [p.strip() for p in line.split(",")]
        if len(parts) == 5 and len(parts[0]) == 8 and parts[0].isdigit():
            date_val = pd.to_datetime(parts[0], format="%Y%m%d")
            # Raw values are expressed in percent (e.g. 0.01 means 0.01% = 0.0001).
            mkt_rf, smb, hml, rf = (float(parts[i]) / 100.0 for i in range(1, 5))
            rows.append((date_val, mkt_rf, smb, hml, rf))

    if not rows:
        raise RuntimeError("Failed to parse any daily factor rows from Kenneth French CSV")

    df = pd.DataFrame(rows, columns=["date", "Mkt-RF", "SMB", "HML", "RF"]).set_index("date")
    df = df.sort_index()
    return df


def validate_price_data(
    prices: pd.DataFrame,
    expected_tickers: list[str] | None = None,
    jump_warn_threshold: float = 0.50,
) -> dict[str, Any]:
    """Validate adjusted price matrix for gaps, non-positive values, duplicates, and extreme jumps."""
    if prices.empty:
        raise ValueError("Price DataFrame is empty")
    if not isinstance(prices.index, pd.DatetimeIndex):
        raise TypeError("Price DataFrame index must be a DatetimeIndex")
    if not prices.index.is_monotonic_increasing:
        raise ValueError("Price dates must be strictly increasing")
    if prices.index.has_duplicates:
        raise ValueError("Price DataFrame contains duplicate dates")

    if expected_tickers is not None:
        missing_cols = [t for t in expected_tickers if t not in prices.columns]
        if missing_cols:
            raise ValueError(f"Missing expected tickers: {missing_cols}")

    if prices.isna().any().any():
        na_counts = prices.isna().sum()
        bad = na_counts[na_counts > 0].to_dict()
        raise ValueError(f"Price DataFrame contains missing values: {bad}")

    numeric_vals = prices.to_numpy(dtype=float)
    if not np.isfinite(numeric_vals).all():
        raise ValueError("Price DataFrame contains non-finite values")
    if (numeric_vals <= 0.0).any():
        raise ValueError("Price DataFrame contains zero or negative prices")

    daily_ret = prices.pct_change().dropna()
    extreme_mask = daily_ret.abs() > jump_warn_threshold
    extreme_events: list[dict[str, Any]] = []
    if extreme_mask.any().any():
        for col in extreme_mask.columns:
            for dt_idx in extreme_mask.index[extreme_mask[col]]:
                val = float(daily_ret.loc[dt_idx, col])
                extreme_events.append(
                    {"date": dt_idx.strftime("%Y-%m-%d"), "ticker": col, "return": val}
                )
        warnings.warn(
            f"Detected {len(extreme_events)} daily return(s) exceeding +/-{jump_warn_threshold:.0%}",
            UserWarning,
            stacklevel=2,
        )

    return {
        "n_rows": int(len(prices)),
        "n_tickers": int(prices.shape[1]),
        "start_date": prices.index[0].strftime("%Y-%m-%d"),
        "end_date": prices.index[-1].strftime("%Y-%m-%d"),
        "extreme_jump_count": len(extreme_events),
        "extreme_jumps": extreme_events,
    }


def align_risk_free_rate(
    rf_df: pd.DataFrame,
    trading_dates: pd.DatetimeIndex,
) -> tuple[pd.Series, int]:
    """Align daily risk-free rate to trading_dates; forward-fill rare missing holidays if needed."""
    aligned = rf_df["RF"].reindex(trading_dates)
    missing_before = int(aligned.isna().sum())
    if missing_before > 0:
        aligned = aligned.ffill().bfill()
    if aligned.isna().any():
        raise ValueError("Unable to align risk-free rate without NaNs")
    aligned.name = "RF"
    return aligned, missing_before


def _sha256_file(path: Path) -> str:
    """Compute SHA-256 hex digest of a file for reproducibility auditing."""
    digest = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            digest.update(chunk)
    return digest.hexdigest()


def load_or_download_data(
    config: ResearchConfig,
    offline: bool = False,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.Series, dict[str, Any]]:
    """Load cached processed data or download fresh data from Yahoo Finance and Kenneth French."""
    config.raw_dir.mkdir(parents=True, exist_ok=True)
    config.processed_dir.mkdir(parents=True, exist_ok=True)

    adj_path = config.processed_dir / "adj_close.csv"
    ret_path = config.processed_dir / "daily_returns.csv"
    rf_path = config.processed_dir / "rf_daily.csv"
    manifest_path = config.processed_dir / "data_manifest.json"

    if offline:
        if not (adj_path.exists() and ret_path.exists() and rf_path.exists()):
            raise FileNotFoundError(
                "Offline mode requested, but processed CSVs do not exist in data/processed/. "
                "Run `python run_research.py` once online first."
            )
        prices = pd.read_csv(adj_path, index_col="date", parse_dates=True)
        returns = pd.read_csv(ret_path, index_col="date", parse_dates=True)
        rf_series = pd.read_csv(rf_path, index_col="date", parse_dates=True)["RF"]
        validate_price_data(prices, expected_tickers=config.all_tickers)
        manifest = (
            json.loads(manifest_path.read_text(encoding="utf-8"))
            if manifest_path.exists()
            else {}
        )
        return prices, returns, rf_series, manifest

    # Online download and raw caching
    adj_series_map: dict[str, pd.Series] = {}
    for ticker in config.all_tickers:
        df = fetch_yahoo_chart(ticker, config.data_start, config.data_end)
        df.to_csv(config.raw_dir / f"{ticker}_daily.csv")
        adj_series_map[ticker] = df["adj_close"]

    prices = pd.DataFrame(adj_series_map).sort_index()
    prices.index.name = "date"
    # Keep strict intersection of trading days across all 10 tickers
    common_before = len(prices)
    prices = prices.dropna(how="any")
    dropped_rows = common_before - len(prices)
    if dropped_rows > 0:
        warnings.warn(f"Dropped {dropped_rows} unaligned row(s) across tickers.", UserWarning)

    validation_summary = validate_price_data(prices, expected_tickers=config.all_tickers)
    returns = prices.pct_change().dropna()
    returns.index.name = "date"

    ff_df = fetch_ken_french_daily_rf()
    ff_df.to_csv(config.raw_dir / "ken_french_ff3_daily.csv")
    rf_series, rf_filled_count = align_risk_free_rate(ff_df, returns.index)

    prices.to_csv(adj_path)
    returns.to_csv(ret_path)
    rf_series.to_frame("RF").to_csv(rf_path)

    manifest = {
        "generated_utc": dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "sources": {
            "prices": "Yahoo Finance v8 chart JSON (dividend & split adjusted close)",
            "risk_free_rate": "Kenneth R. French Data Library F-F_Research_Data_Factors_daily",
        },
        "tickers": config.all_tickers,
        "validation": validation_summary,
        "dropped_unaligned_rows": dropped_rows,
        "rf_missing_dates_filled": rf_filled_count,
        "checksums_sha256": {
            "adj_close.csv": _sha256_file(adj_path),
            "daily_returns.csv": _sha256_file(ret_path),
            "rf_daily.csv": _sha256_file(rf_path),
        },
    }
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return prices, returns, rf_series, manifest
