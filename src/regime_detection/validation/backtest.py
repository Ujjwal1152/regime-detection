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


def lookahead_audit(feature_fn, panel: pd.DataFrame) -> bool:
    """Verify features are point-in-time by truncation test.

    Recomputes features on data truncated at date *t* and asserts the
    value at *t* is unchanged. Returns True if no leakage detected.
    """
    raise NotImplementedError
