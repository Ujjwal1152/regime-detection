"""Data ingestion layer.

Pulls all raw market and macro series needed by the regime detection
system and returns a single aligned daily DataFrame.

Sources
-------
- Yahoo Finance (yfinance): SPX prices, VIX index.
- FRED (fredapi): 2s10s yield-curve slope, US IG credit OAS.

Design notes
------------
- All fetchers cache to ``data/raw`` to avoid repeated API calls.
- Alignment uses business-day calendar with forward-fill capped at
  5 days (macro series publish with lags).
- Never silently drops data: missing-data handling is logged.
"""

from __future__ import annotations

import logging
import os
import re
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd
from dotenv import load_dotenv

logger = logging.getLogger(__name__)

DEFAULT_CACHE_DIR = Path("data/raw")
PROCESSED_PANEL_PATH = Path("data/processed/raw_panel.parquet")
FFILL_LIMIT_DAYS = 5  # macro series publish with lags

# Keyless fallback when FRED_API_KEY is unavailable (same data, official endpoint).
_FRED_CSV_URL = "https://fred.stlouisfed.org/graph/fredgraph.csv"


class DataFetchError(RuntimeError):
    """A remote source returned no usable data."""


def _fetch_fred_public(series_id: str, start: str, end: str) -> pd.Series:
    """Fetch a FRED series via the keyless fredgraph.csv endpoint.

    The endpoint 504s on multi-decade ranges, so pull in 5-year chunks.
    """
    chunks = []
    chunk_start = pd.Timestamp(start)
    end_ts = pd.Timestamp(end)
    while chunk_start <= end_ts:
        chunk_end = min(chunk_start + pd.DateOffset(years=5) - pd.Timedelta(days=1), end_ts)
        csv = pd.read_csv(
            f"{_FRED_CSV_URL}?id={series_id}"
            f"&cosd={chunk_start.date()}&coed={chunk_end.date()}",
            na_values=".",
            parse_dates=["observation_date"],
            index_col="observation_date",
        )
        chunks.append(csv.iloc[:, 0])
        chunk_start = chunk_end + pd.Timedelta(days=1)
    series = pd.concat(chunks)
    return series[~series.index.duplicated(keep="last")].sort_index()


def _resolve_end(end: str | None) -> str:
    return end or date.today().isoformat()


def _cache_file(cache_dir: Path | str, source: str, key: str, start: str, end: str) -> Path:
    safe_key = re.sub(r"[^A-Za-z0-9_.-]", "", key)
    return Path(cache_dir) / f"{source}_{safe_key}_{start}_{end}.parquet"


def _read_cache(path: Path) -> pd.DataFrame | None:
    if path.exists():
        logger.info("Cache hit: %s", path)
        return pd.read_parquet(path)
    return None


def _write_cache(path: Path, frame: pd.DataFrame) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    frame.to_parquet(path)
    logger.info("Cached %d rows to %s", len(frame), path)


def _fetch_yahoo_close(
    ticker: str, start: str, end: str | None, cache_dir: Path | str
) -> pd.Series:
    """Fetch (or load cached) daily close prices from Yahoo Finance."""
    cache = _cache_file(cache_dir, "yahoo", ticker, start, _resolve_end(end))
    raw = _read_cache(cache)
    if raw is None:
        import yfinance as yf

        raw = yf.download(ticker, start=start, end=end, auto_adjust=True, progress=False)
        if raw is None or raw.empty:
            raise DataFetchError(f"Yahoo Finance returned no data for {ticker} ({start}..{_resolve_end(end)})")
        if isinstance(raw.columns, pd.MultiIndex):
            raw.columns = raw.columns.get_level_values(0)
        raw.index = pd.to_datetime(raw.index).tz_localize(None).normalize()
        _write_cache(cache, raw)

    close = raw["Close"].copy()
    n_missing = int(close.isna().sum())
    if n_missing:
        missing_dates = [d.date().isoformat() for d in close.index[close.isna()]]
        logger.warning(
            "%s: dropping %d row(s) with missing close from Yahoo: %s",
            ticker, n_missing, missing_dates,
        )
    return close.dropna()


def fetch_equity_returns(
    ticker: str,
    start: str,
    end: str | None = None,
    cache_dir: Path | str = DEFAULT_CACHE_DIR,
) -> pd.Series:
    """Fetch daily log returns for an equity index.

    Parameters
    ----------
    ticker : str
        Yahoo Finance ticker, e.g. ``"^GSPC"``.
    start, end : str
        ISO dates. ``end=None`` means today.

    Returns
    -------
    pd.Series
        Daily log returns indexed by date, named ``"ret"``.

    Raises
    ------
    DataFetchError
        If the download returns an empty frame.
    """
    close = _fetch_yahoo_close(ticker, start, end, cache_dir)
    ret = np.log(close).diff()
    n_nan = int(ret.isna().sum())
    if n_nan:
        logger.info(
            "%s: dropping %d NaN return(s) (first observation has no prior close)",
            ticker, n_nan,
        )
    return ret.dropna().rename("ret")


def fetch_vix(
    ticker: str,
    start: str,
    end: str | None = None,
    cache_dir: Path | str = DEFAULT_CACHE_DIR,
) -> pd.Series:
    """Fetch VIX index levels (not returns).

    Returns
    -------
    pd.Series
        Daily VIX close, named ``"vix"``.
    """
    return _fetch_yahoo_close(ticker, start, end, cache_dir).rename("vix")


def fetch_fred_series(
    series_id: str,
    start: str,
    end: str | None = None,
    cache_dir: Path | str = DEFAULT_CACHE_DIR,
) -> pd.Series:
    """Fetch a single FRED series (yield curve slope, credit OAS).

    Notes
    -----
    Requires ``FRED_API_KEY`` environment variable (free at fred.stlouisfed.org).
    Loaded from ``.env`` via python-dotenv; if absent, falls back to the
    public ``fredgraph.csv`` endpoint with a logged warning.
    """
    end_resolved = _resolve_end(end)
    load_dotenv()
    api_key = os.getenv("FRED_API_KEY")
    # Separate cache namespaces: the keyless endpoint truncates some series
    # (e.g. ICE BofA OAS to ~3 trailing years), so its pulls must never be
    # mistaken for full-history API pulls.
    source = "fred" if api_key else "fred-public"
    cache = _cache_file(cache_dir, source, series_id, start, end_resolved)
    raw = _read_cache(cache)
    if raw is None:
        if api_key:
            from fredapi import Fred

            series = Fred(api_key=api_key).get_series(
                series_id, observation_start=start, observation_end=end_resolved
            )
        else:
            logger.warning(
                "FRED_API_KEY not found in environment or .env; using public "
                "fredgraph.csv endpoint for %s", series_id,
            )
            series = _fetch_fred_public(series_id, start, end_resolved)
        if series is None or series.empty:
            raise DataFetchError(f"FRED returned no data for {series_id} ({start}..{end_resolved})")
        raw = series.to_frame(series_id)
        raw.index = pd.to_datetime(raw.index).normalize()
        _write_cache(cache, raw)

    out = raw.iloc[:, 0].rename(series_id)
    if out.index.min() > pd.Timestamp(start) + pd.Timedelta(days=7):
        logger.warning(
            "%s: requested start %s but source data begins %s%s",
            series_id, start, out.index.min().date(),
            "" if api_key else (
                " (keyless fredgraph.csv truncates some series; set "
                "FRED_API_KEY in .env for full history)"
            ),
        )
    n_missing = int(out.isna().sum())
    if n_missing:
        logger.info(
            "%s: %d missing observation(s) at source (kept as NaN, forward-filled "
            "during alignment)", series_id, n_missing,
        )
    return out


def build_raw_panel(config: dict) -> pd.DataFrame:
    """Assemble the aligned raw data panel from all sources.

    Returns
    -------
    pd.DataFrame
        Business-day indexed frame with columns
        ``["ret", "vix", "yield_slope", "credit_oas"]``.
        Saved to ``data/processed/raw_panel.parquet``.
    """
    dcfg = config["data"]
    start = dcfg["start_date"]
    end = dcfg.get("end_date")
    cache_dir = dcfg.get("cache_dir", DEFAULT_CACHE_DIR)

    panel = pd.concat(
        [
            fetch_equity_returns(dcfg["equity_ticker"], start, end, cache_dir).rename("ret"),
            fetch_vix(dcfg["vix_ticker"], start, end, cache_dir).rename("vix"),
            fetch_fred_series(dcfg["fred_series"]["yield_curve"], start, end, cache_dir).rename("yield_slope"),
            fetch_fred_series(dcfg["fred_series"]["credit_spread"], start, end, cache_dir).rename("credit_oas"),
        ],
        axis=1,
    )

    # Align to business-day calendar.
    bdays = pd.bdate_range(panel.index.min(), panel.index.max())
    off_calendar = panel.index.difference(bdays)
    if len(off_calendar):
        lost = panel.loc[off_calendar].notna().sum()
        logger.warning(
            "Dropping %d non-business-day row(s) during calendar alignment; "
            "non-null values lost per column: %s", len(off_calendar), lost.to_dict(),
        )
    pre_fill = panel.reindex(bdays)

    # Forward-fill capped at 5 business days (macro publication lag).
    panel = pre_fill.ffill(limit=FFILL_LIMIT_DAYS)
    filled = (pre_fill.isna().sum() - panel.isna().sum())
    logger.info(
        "Forward-filled (limit=%d business days) per column: %s",
        FFILL_LIMIT_DAYS, filled.to_dict(),
    )

    # Trim the warm-up head where not every series has started yet.
    column_starts = {c: str(panel[c].first_valid_index().date()) for c in panel.columns}
    complete = panel.dropna()
    if complete.empty:
        raise DataFetchError("No date has data for all columns after alignment")
    first_valid = complete.index.min()
    if first_valid > panel.index[0]:
        n_head = int((panel.index < first_valid).sum())
        logger.info(
            "Trimming %d leading row(s) before %s where not all columns have data",
            n_head, first_valid.date(),
        )
        panel = panel.loc[first_valid:]

    # A panel starting long after the configured start means a source series
    # is missing history; fail loudly instead of silently shrinking the sample.
    if panel.index[0] > pd.Timestamp(start) + pd.Timedelta(days=30):
        raise DataFetchError(
            f"Aligned panel starts {panel.index[0].date()}, more than 30 days "
            f"after configured start_date {start}. A source series lacks "
            f"history (first valid date per column: {column_starts})"
        )

    remaining = panel.isna().sum()
    if remaining.any():
        logger.warning(
            "NaNs remaining after capped forward-fill (gaps > %d business days): %s",
            FFILL_LIMIT_DAYS, remaining[remaining > 0].to_dict(),
        )

    panel.index.name = "date"
    PROCESSED_PANEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    panel.to_parquet(PROCESSED_PANEL_PATH)
    logger.info(
        "Saved aligned panel (%d rows x %d cols) to %s",
        panel.shape[0], panel.shape[1], PROCESSED_PANEL_PATH,
    )
    return panel
