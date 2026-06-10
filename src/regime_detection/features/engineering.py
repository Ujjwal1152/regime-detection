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

import pandas as pd


def add_return_features(panel: pd.DataFrame, windows: list[int]) -> pd.DataFrame:
    """Append rolling mean and skewness of returns.

    Parameters
    ----------
    panel : pd.DataFrame
        Must contain column ``"ret"``.
    windows : list[int]
        Rolling windows in business days, e.g. ``[5, 21]``.
    """
    raise NotImplementedError


def add_volatility_features(panel: pd.DataFrame, vol_window: int, garch_p: int, garch_q: int) -> pd.DataFrame:
    """Append realized vol, GARCH(1,1) conditional vol, and vol-of-vol.

    Notes
    -----
    GARCH is fit recursively (expanding window) to remain point-in-time.
    """
    raise NotImplementedError


def add_macro_features(panel: pd.DataFrame) -> pd.DataFrame:
    """Append yield-slope and credit-spread levels and changes."""
    raise NotImplementedError


def add_cross_asset_features(panel: pd.DataFrame, corr_window: int) -> pd.DataFrame:
    """Append rolling equity-bond correlation."""
    raise NotImplementedError


def build_feature_matrix(panel: pd.DataFrame, config: dict) -> pd.DataFrame:
    """Run the full feature pipeline and (optionally) z-score.

    Returns
    -------
    pd.DataFrame
        Clean observation matrix ``X`` with no NaNs, saved to
        ``data/processed/features.parquet``.
    """
    raise NotImplementedError
