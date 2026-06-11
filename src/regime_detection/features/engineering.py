"""Feature engineering layer.

Transforms the raw panel into the multivariate observation matrix
fed to the HMMs. All features are point-in-time (no look-ahead).

Feature set
-----------
- Rolling return statistics: 5d/21d mean, 21d skewness.
- Volatility: 21d realized vol, GARCH(1,1) conditional vol, vol-of-vol.
- VIX term-structure proxy: VIX level and 5d change.
- Macro: 2s10s slope, IG OAS level and 21d change.
- Cross-asset: 60d rolling equity-bond correlation.

Critical invariant
------------------
Every feature at date *t* may only use information available at the
close of date *t*. Validation tests enforce this.
"""

from __future__ import annotations

import logging
from pathlib import Path

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)

FEATURES_PATH = Path("data/processed/features.parquet")


def add_return_features(panel: pd.DataFrame, windows: list[int]) -> pd.DataFrame:
    """Append rolling mean and skewness of returns.

    Parameters
    ----------
    panel : pd.DataFrame
        Must contain column ``"ret"``.
    windows : list[int]
        Rolling windows in business days, e.g. ``[5, 21]``.

    Notes
    -----
    Rolling mean is computed per window; skewness only for the largest
    window (short-window skew is noise). ``min_periods`` equals the
    window, so partial windows yield NaN rather than biased statistics.
    """
    out = panel.copy()
    ret = out["ret"]
    for w in windows:
        out[f"ret_mean_{w}"] = ret.rolling(w, min_periods=w).mean()
    skew_w = max(windows)
    out[f"ret_skew_{skew_w}"] = ret.rolling(skew_w, min_periods=skew_w).skew()
    burn = max(windows) - 1
    logger.info("return features: burn-in consumes %d rows", burn)
    return out


def _recursive_garch_vol(
    ret: pd.Series, p: int, q: int, refit_freq: str, min_train: int
) -> pd.Series:
    """One-step-ahead GARCH(p,q) conditional vol, fit recursively.

    Point-in-time scheme: parameters are refit each ``refit_freq`` period
    on data strictly before the period start (expanding window). Within
    a period the conditional-vol recursion is evaluated under those
    frozen parameters, so sigma_t depends only on returns through t-1
    and parameters estimated on data before the period. arch's backcast
    initialisation uses only the earliest observations, so values are
    invariant to truncation of later data.
    """
    from arch import arch_model

    r = ret.dropna() * 100.0  # arch converges poorly on raw return scale
    sigma = pd.Series(np.nan, index=r.index, name="vol_garch", dtype=float)
    if len(r) <= min_train:
        logger.warning(
            "GARCH: only %d observations (< min_train=%d); all NaN", len(r), min_train
        )
        return sigma.reindex(ret.index)

    periods = r.index.to_period(refit_freq)
    n_refits = 0
    first_pos: int | None = None
    for period in periods.unique():
        positions = np.flatnonzero(periods == period)
        start_pos, end_pos = positions[0], positions[-1]
        if start_pos < min_train:
            continue  # burn-in: not enough history to fit yet
        if first_pos is None:
            first_pos = start_pos
        spec = dict(mean="Constant", vol="GARCH", p=p, q=q, dist="normal", rescale=False)
        fit_res = arch_model(r.iloc[:start_pos], **spec).fit(disp="off", show_warning=False)
        n_refits += 1
        # Evaluate the vol recursion through this period under frozen params.
        fixed = arch_model(r.iloc[: end_pos + 1], **spec).fix(np.asarray(fit_res.params))
        cond = np.asarray(fixed.conditional_volatility)
        sigma.iloc[start_pos : end_pos + 1] = cond[start_pos : end_pos + 1]

    logger.info(
        "GARCH vol: burn-in consumes %d rows; %d recursive refits (freq=%s)",
        first_pos if first_pos is not None else len(r), n_refits, refit_freq,
    )
    return (sigma / 100.0).reindex(ret.index)


def add_volatility_features(
    panel: pd.DataFrame,
    vol_window: int,
    garch_p: int,
    garch_q: int,
    garch_refit_freq: str = "M",
    garch_min_train: int = 252,
) -> pd.DataFrame:
    """Append realized vol, GARCH(1,1) conditional vol, and vol-of-vol.

    Parameters
    ----------
    garch_refit_freq, garch_min_train :
        Recursive-refit cadence and pre-fit burn-in; supplied from
        ``config["features"]["garch"]`` by :func:`build_feature_matrix`.

    Notes
    -----
    GARCH is fit recursively (expanding window) to remain point-in-time.
    Vols are in daily-return units (z-scoring makes annualization moot).
    """
    out = panel.copy()
    ret = out["ret"]
    realized = ret.rolling(vol_window, min_periods=vol_window).std()
    out[f"vol_realized_{vol_window}"] = realized
    out["vol_garch"] = _recursive_garch_vol(
        ret, garch_p, garch_q, garch_refit_freq, garch_min_train
    )
    out[f"vol_of_vol_{vol_window}"] = realized.rolling(
        vol_window, min_periods=vol_window
    ).std()
    logger.info(
        "volatility features: realized burn-in %d rows, vol-of-vol %d rows",
        vol_window - 1, 2 * (vol_window - 1),
    )
    return out


def add_macro_features(panel: pd.DataFrame, change_window: int = 21) -> pd.DataFrame:
    """Append yield-slope and credit-spread levels and changes.

    Levels (``yield_slope``, ``credit_oas``) are already panel columns
    and enter the feature matrix as-is; this appends their
    ``change_window``-day changes (window supplied from
    ``config["features"]["macro_change_window"]``).
    """
    out = panel.copy()
    for col in ("yield_slope", "credit_oas"):
        out[f"{col}_chg_{change_window}"] = out[col].diff(change_window)
    logger.info("macro features: burn-in consumes %d rows", change_window)
    return out


def add_cross_asset_features(panel: pd.DataFrame, corr_window: int) -> pd.DataFrame:
    """Append rolling equity-bond correlation.

    The panel carries no bond *return* series, so the bond leg is
    proxied by the daily change in the 2s10s slope (the only rates
    series available): ``corr(ret, diff(yield_slope))``.
    """
    out = panel.copy()
    bond_proxy = out["yield_slope"].diff()
    out[f"eq_bond_corr_{corr_window}"] = out["ret"].rolling(
        corr_window, min_periods=corr_window
    ).corr(bond_proxy)
    logger.info("cross-asset features: burn-in consumes %d rows", corr_window)
    return out


def build_feature_matrix(panel: pd.DataFrame, config: dict, save: bool = True) -> pd.DataFrame:
    """Run the full feature pipeline and (optionally) z-score.

    Z-scoring uses an expanding-window mean/std with a burn-in of
    ``config["features"]["zscore_burnin_days"]`` observations -- never
    full-sample moments, which would leak future information.

    Returns
    -------
    pd.DataFrame
        Clean observation matrix ``X`` with no NaNs, saved to
        ``data/processed/features.parquet`` (unless ``save=False``,
        used by the look-ahead audit to avoid clobbering the artifact).
    """
    missing = {"ret", "vix", "yield_slope", "credit_oas"} - set(panel.columns)
    if missing:
        raise KeyError(f"panel is missing required columns: {sorted(missing)}")

    fcfg = config["features"]
    garch = fcfg["garch"]

    X = add_return_features(panel, fcfg["return_windows"])
    X = add_volatility_features(
        X, fcfg["vol_window"], garch["p"], garch["q"],
        garch["refit_freq"], garch["min_train_days"],
    )
    X = add_macro_features(X, fcfg["macro_change_window"])
    X = add_cross_asset_features(X, fcfg["corr_window"])

    vix_w = fcfg["vix_change_window"]
    X[f"vix_chg_{vix_w}"] = X["vix"].diff(vix_w)

    X = X.drop(columns=["ret"])  # raw daily return is not an observation feature

    if fcfg["standardize"]:
        burn = fcfg["zscore_burnin_days"]
        mean = X.expanding(min_periods=burn).mean()
        std = X.expanding(min_periods=burn).std().replace(0.0, np.nan)
        X = (X - mean) / std
        logger.info(
            "z-score: expanding window, burn-in %d observations per column", burn
        )

    n_before = len(X)
    X = X.dropna()
    logger.info(
        "feature matrix: dropped %d burn-in/NaN rows of %d; %d rows x %d features remain",
        n_before - len(X), n_before, X.shape[0], X.shape[1],
    )
    assert not X.isna().any().any(), "feature matrix contains NaNs after dropna"
    assert len(X) > 0, "feature matrix is empty"

    if save:
        FEATURES_PATH.parent.mkdir(parents=True, exist_ok=True)
        X.to_parquet(FEATURES_PATH)
        logger.info("saved feature matrix to %s", FEATURES_PATH)
    return X
