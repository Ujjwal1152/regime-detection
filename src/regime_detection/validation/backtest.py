"""Validation & backtesting layer.

This module is what separates a toy from a defensible model. Four checks:

1. Walk-forward out-of-sample evaluation (rolling refit, no look-ahead).
2. Regime persistence diagnostics (dwell times must be economically
   plausible -- weeks, not days).
3. Information-criterion state-count selection (BIC/AIC over 2-4 states).
4. Regime-label scoring against realized-volatility buckets and known
   crisis episodes (2008, 2011, 2015, 2020, 2022).
"""

from __future__ import annotations

import logging

import numpy as np
import pandas as pd


def walk_forward_backtest(model_factory, X: pd.DataFrame, train_years: int, refit_freq: str) -> pd.DataFrame:
    """Rolling-window out-of-sample regime prediction.

    Parameters
    ----------
    model_factory : Callable[[], BaseRegimeModel]
        Returns a fresh unfitted model (avoids state leakage across refits).
    train_years : int
        Length of each training window.
    refit_freq : str
        Pandas offset alias, e.g. ``"M"`` for monthly refits.

    Returns
    -------
    pd.DataFrame
        Out-of-sample filtered probabilities and state labels per date,
        with a ``refit_date`` column for auditability.
    """
    raise NotImplementedError


def dwell_time_diagnostics(states: np.ndarray, index: pd.DatetimeIndex) -> pd.DataFrame:
    """Average and distribution of consecutive days spent in each state.

    A median dwell below ``min_dwell_days`` signals the model is fitting
    noise rather than regimes.
    """
    raise NotImplementedError


def select_n_states(model_factory, X: np.ndarray, candidates: list[int]) -> pd.DataFrame:
    """BIC/AIC table across candidate state counts."""
    raise NotImplementedError


def score_against_crises(states: np.ndarray, index: pd.DatetimeIndex) -> pd.DataFrame:
    """Fraction of known crisis windows labeled as the high-vol state.

    Crisis calendar: GFC (2008-09), US downgrade (2011), China deval
    (2015), COVID (2020-03), inflation shock (2022).
    """
    raise NotImplementedError


def lookahead_audit(
    feature_fn,
    panel: pd.DataFrame,
    n_dates: int = 5,
    seed: int = 42,
    min_history_frac: float = 0.25,
) -> bool:
    """Verify features are point-in-time by truncation test.

    Recomputes features on data truncated at date *t* and asserts the
    value at *t* is unchanged. Returns True if no leakage detected.

    Parameters
    ----------
    feature_fn : Callable[[pd.DataFrame], pd.DataFrame]
        Feature pipeline (or single feature group) under test.
    n_dates : int
        Number of random truncation dates to test.
    seed : int
        RNG seed, fixed for reproducible audits.
    min_history_frac : float
        Skip the earliest fraction of the sample so truncation dates
        land past the burn-in region (all-NaN rows pass trivially).
    """
    logger = logging.getLogger(__name__)
    full = feature_fn(panel)
    rng = np.random.default_rng(seed)
    lo = int(len(full) * min_history_frac)
    positions = rng.choice(np.arange(lo, len(full) - 1), size=n_dates, replace=False)

    ok = True
    for pos in sorted(positions):
        t = full.index[pos]
        truncated = feature_fn(panel.loc[:t])
        if t not in truncated.index:
            logger.error("lookahead_audit FAIL at %s: date missing after truncation", t.date())
            ok = False
            continue
        a = full.loc[t].to_numpy(dtype=float)
        b = truncated.loc[t].reindex(full.columns).to_numpy(dtype=float)
        close = np.isclose(a, b, rtol=1e-7, atol=1e-12, equal_nan=True)
        if close.all():
            logger.info("lookahead_audit OK at %s (%d features identical)", t.date(), len(a))
        else:
            bad = [c for c, good in zip(full.columns, close) if not good]
            logger.error(
                "lookahead_audit FAIL at %s: %s differ (full=%s truncated=%s)",
                t.date(), bad,
                [f"{v:.10g}" for v in full.loc[t, bad]],
                [f"{v:.10g}" for v in truncated.loc[t, bad]],
            )
            ok = False
    return ok
