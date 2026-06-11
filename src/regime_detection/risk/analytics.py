"""Regime-conditional risk analytics -- the business layer.

Converts regime output into portfolio-relevant risk numbers:
regime-conditional VaR/CVaR, regime-conditional return distributions,
expected regime durations, and a defensive-tilt alert signal.

Labeling discipline
-------------------
All regime-conditional statistics must be computed on *out-of-sample*
walk-forward state labels (``data/processed/oos_results.parquet``),
never on in-sample full-fit labels. In-sample labeling assigns each day
with hindsight of the full sample, which overstates regime separation
and makes conditional VaR look better than anything achievable in
production.

Conventions
-----------
- VaR is reported as a **positive loss magnitude** at a **daily**
  horizon, estimated by the **historical (empirical quantile)** method:
  ``VaR_q = -quantile(returns, 1 - q)``.
- CVaR is the mean loss beyond the VaR quantile (also positive).
- Per-regime means annualize by x252, vols by xsqrt(252).
- Output columns carry units in their names (``_pct`` = percent).
"""

from __future__ import annotations

import logging

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)

UNCONDITIONAL = "unconditional"
TRADING_DAYS = 252


def _var_cvar(returns: np.ndarray, level: float) -> tuple[float, float]:
    """Positive daily loss magnitudes: (VaR, CVaR) at ``level``."""
    q = np.quantile(returns, 1.0 - level)
    return -q, -returns[returns <= q].mean()


def regime_conditional_var(
    returns: pd.Series,
    states: np.ndarray,
    levels: list[float],
    min_obs: int = 100,
    n_states: int | None = None,
) -> pd.DataFrame:
    """Historical VaR and CVaR computed separately within each regime.

    Parameters
    ----------
    returns : pd.Series
        Daily returns aligned 1:1 with ``states`` (OOS dates only).
    states : np.ndarray
        Walk-forward OOS state labels.
    levels : list[float]
        Confidence levels, e.g. ``[0.95, 0.99]``.
    min_obs : int
        Regimes with fewer OOS days get ``low_confidence=True`` -- a 99%
        quantile on 80 observations is noise.
    n_states : int, optional
        Expected number of states. Regimes absent from the OOS labels
        get an all-NaN row and a logged warning, never a silent drop.

    Returns
    -------
    pd.DataFrame
        Index = state plus ``"unconditional"``; columns
        ``var_95_pct, cvar_95_pct, ...`` (positive % daily loss),
        ``n_days`` and ``low_confidence``.
    """
    r = np.asarray(returns, dtype=float)
    s = np.asarray(states)
    if len(r) != len(s):
        raise ValueError(f"returns ({len(r)}) and states ({len(s)}) misaligned")

    state_ids = list(range(n_states)) if n_states is not None else sorted(np.unique(s).tolist())
    rows: dict = {}
    for k in state_ids:
        rk = r[s == k]
        row: dict = {"n_days": len(rk), "low_confidence": len(rk) < min_obs}
        if len(rk) == 0:
            logger.warning("regime %s has zero OOS days -- VaR/CVaR set to NaN", k)
            row.update({c: np.nan for lv in levels for c in _level_cols(lv)})
        else:
            if row["low_confidence"]:
                logger.warning(
                    "regime %s has only %d OOS days (< %d) -- tail estimates "
                    "are low-confidence", k, len(rk), min_obs,
                )
            for lv in levels:
                var, cvar = _var_cvar(rk, lv)
                row[_level_cols(lv)[0]] = 100 * var
                row[_level_cols(lv)[1]] = 100 * cvar
        rows[k] = row

    uncond: dict = {"n_days": len(r), "low_confidence": len(r) < min_obs}
    for lv in levels:
        var, cvar = _var_cvar(r, lv)
        uncond[_level_cols(lv)[0]] = 100 * var
        uncond[_level_cols(lv)[1]] = 100 * cvar
    rows[UNCONDITIONAL] = uncond

    out = pd.DataFrame(rows).T
    out.index.name = "state"
    cols = [c for lv in levels for c in _level_cols(lv)] + ["n_days", "low_confidence"]
    return out[cols]


def _level_cols(level: float) -> tuple[str, str]:
    pct = round(level * 100)
    return f"var_{pct}_pct", f"cvar_{pct}_pct"


def regime_return_distributions(returns: pd.Series, states: np.ndarray) -> pd.DataFrame:
    """Per-regime mean, vol, skew, kurtosis of daily returns (annualized
    where conventional).

    Mean is annualized x252, vol xsqrt(252); skew and excess kurtosis
    are daily-frequency (annualizing them is not conventional). Includes
    an ``"unconditional"`` row for comparison.
    """
    r = pd.Series(np.asarray(returns, dtype=float))
    s = np.asarray(states)
    if len(r) != len(s):
        raise ValueError(f"returns ({len(r)}) and states ({len(s)}) misaligned")

    def describe(x: pd.Series) -> dict:
        return {
            "ann_mean_pct": 100 * x.mean() * TRADING_DAYS,
            "ann_vol_pct": 100 * x.std() * np.sqrt(TRADING_DAYS),
            "skew_daily": x.skew(),
            "excess_kurt_daily": x.kurt(),
            "n_days": len(x),
        }

    rows = {int(k): describe(r[s == k]) for k in sorted(np.unique(s).tolist())}
    rows[UNCONDITIONAL] = describe(r)
    out = pd.DataFrame(rows).T
    out.index.name = "state"
    return out


def expected_regime_durations(transmat: np.ndarray) -> pd.Series:
    """Expected dwell time per state: 1 / (1 - p_ii) in business days."""
    diag = np.asarray(transmat).diagonal()
    with np.errstate(divide="ignore"):
        durations = np.where(diag < 1.0, 1.0 / (1.0 - diag), np.inf)
    return pd.Series(durations, index=range(len(diag)), name="expected_dwell_bd")


def blended_forward_var(
    transmat: np.ndarray,
    current_proba: np.ndarray,
    regime_var: pd.DataFrame,
    horizon_days: int,
) -> pd.Series:
    """Probability-weighted forward VaR.

    Propagates the current filtered state probabilities through the
    transition matrix over the horizon (``p_t @ P^h``) and weights the
    regime-conditional VaRs accordingly -- the regime-aware analogue of
    a single unconditional VaR number, which is returned alongside for
    comparison.

    Returns
    -------
    pd.Series
        ``blended_var_*_pct`` and ``unconditional_var_*_pct`` per level
        (positive % daily loss), plus ``horizon_days`` and the propagated
        ``prob_state_*``.
    """
    p_h = np.asarray(current_proba, dtype=float) @ np.linalg.matrix_power(
        np.asarray(transmat, dtype=float), horizon_days
    )
    if not np.isclose(p_h.sum(), 1.0):
        raise ValueError(f"propagated probabilities sum to {p_h.sum():.6f}, not 1")

    state_rows = regime_var.drop(index=UNCONDITIONAL)
    var_cols = [c for c in regime_var.columns if c.startswith("var_")]
    out: dict = {"horizon_days": horizon_days}
    for c in var_cols:
        regime_vars = state_rows[c].to_numpy(dtype=float)
        if np.isnan(regime_vars[p_h > 0]).any():
            logger.warning("NaN regime VaR with nonzero weight in %s -- blend is NaN", c)
        out[f"blended_{c}"] = float(p_h @ regime_vars)
        out[f"unconditional_{c}"] = float(regime_var.loc[UNCONDITIONAL, c])
    for k, p in enumerate(p_h):
        out[f"prob_state_{k}"] = float(p)
    return pd.Series(out)


def defensive_tilt_signal(current_proba: np.ndarray, crisis_state: int, threshold: float) -> bool:
    """True when filtered crisis probability exceeds the alert threshold."""
    return bool(np.asarray(current_proba, dtype=float)[crisis_state] > threshold)
