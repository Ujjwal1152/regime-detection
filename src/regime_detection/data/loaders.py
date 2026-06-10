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

import pandas as pd


def fetch_equity_returns(ticker: str, start: str, end: str | None = None) -> pd.Series:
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
    raise NotImplementedError


def fetch_vix(ticker: str, start: str, end: str | None = None) -> pd.Series:
    """Fetch VIX index levels (not returns).

    Returns
    -------
    pd.Series
        Daily VIX close, named ``"vix"``.
    """
    raise NotImplementedError


def fetch_fred_series(series_id: str, start: str, end: str | None = None) -> pd.Series:
    """Fetch a single FRED series (yield curve slope, credit OAS).

    Notes
    -----
    Requires ``FRED_API_KEY`` environment variable (free at fred.stlouisfed.org).
    """
    raise NotImplementedError


def build_raw_panel(config: dict) -> pd.DataFrame:
    """Assemble the aligned raw data panel from all sources.

    Returns
    -------
    pd.DataFrame
        Business-day indexed frame with columns
        ``["ret", "vix", "yield_slope", "credit_oas"]``.
        Saved to ``data/processed/raw_panel.parquet``.
    """
    raise NotImplementedError
