"""Regime-conditional risk analytics -- the business layer.

Converts regime output into portfolio-relevant risk numbers:
regime-conditional VaR/CVaR, regime-conditional return distributions,
expected regime durations, and a defensive-tilt alert signal.
"""

from __future__ import annotations

import numpy as np
import pandas as pd


def regime_conditional_var(returns: pd.Series, states: np.ndarray, levels: list[float]) -> pd.DataFrame:
    """Historical VaR and CVaR computed separately within each regime.

    Returns
    -------
    pd.DataFrame
        Index = state, columns = ``var_95, cvar_95, var_99, cvar_99`` etc.
        The headline comparison: crisis-regime VaR vs unconditional VaR.
    """
    raise NotImplementedError


def regime_return_distributions(returns: pd.Series, states: np.ndarray) -> pd.DataFrame:
    """Per-regime mean, vol, skew, kurtosis of daily returns (annualized
    where conventional)."""
    raise NotImplementedError


def expected_regime_durations(transmat: np.ndarray) -> pd.Series:
    """Expected dwell time per state: 1 / (1 - p_ii) in days."""
    raise NotImplementedError


def blended_forward_var(transmat: np.ndarray, current_proba: np.ndarray, regime_var: pd.DataFrame, horizon_days: int) -> pd.Series:
    """Probability-weighted forward VaR.

    Blends regime-conditional VaR using the transition-matrix-propagated
    state probabilities over the horizon -- the regime-aware analogue of
    a single unconditional VaR number.
    """
    raise NotImplementedError


def defensive_tilt_signal(current_proba: np.ndarray, crisis_state: int, threshold: float) -> bool:
    """True when filtered crisis probability exceeds the alert threshold."""
    raise NotImplementedError
