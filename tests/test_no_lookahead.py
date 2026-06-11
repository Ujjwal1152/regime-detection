"""Leakage tests -- the most important tests in the project.

Each test truncates the raw panel at a date t, rebuilds features, and
asserts feature values at t are identical to the full-sample values.

Tests run on a small synthetic panel (fast GARCH refits); the same
audit is run against the real pipeline by scripts and CI.
"""

import numpy as np
import pandas as pd
import pytest

from regime_detection.features import engineering as fe
from regime_detection.validation.backtest import lookahead_audit

N = 400

# Mirrors config/config.yaml structure with burn-ins shrunk for test speed.
CONFIG = {
    "features": {
        "return_windows": [5, 21],
        "vol_window": 21,
        "corr_window": 60,
        "vix_change_window": 5,
        "macro_change_window": 21,
        "garch": {"p": 1, "q": 1, "refit_freq": "M", "min_train_days": 100},
        "standardize": True,
        "zscore_burnin_days": 60,
    }
}


@pytest.fixture(scope="module")
def panel() -> pd.DataFrame:
    rng = np.random.default_rng(0)
    idx = pd.bdate_range("2015-01-02", periods=N)
    scale = 0.008 + 0.006 * np.sin(np.arange(N) / 40) ** 2  # mild vol clustering
    return pd.DataFrame(
        {
            "ret": rng.normal(3e-4, scale),
            "vix": 15 + 5 * np.abs(np.sin(np.arange(N) / 30)) + rng.normal(0, 1, N),
            "yield_slope": 1.0 + np.cumsum(rng.normal(0, 0.02, N)),
            "credit_oas": 1.5 + np.abs(np.cumsum(rng.normal(0, 0.01, N))),
        },
        index=idx,
    )


def test_return_features_point_in_time(panel):
    assert lookahead_audit(lambda p: fe.add_return_features(p, [5, 21]), panel, n_dates=3)


def test_volatility_features_point_in_time(panel):
    g = CONFIG["features"]["garch"]
    assert lookahead_audit(
        lambda p: fe.add_volatility_features(p, 21, g["p"], g["q"], g["refit_freq"], g["min_train_days"]),
        panel,
        n_dates=3,
    )


def test_macro_features_point_in_time(panel):
    assert lookahead_audit(lambda p: fe.add_macro_features(p, 21), panel, n_dates=3)


def test_cross_asset_features_point_in_time(panel):
    assert lookahead_audit(lambda p: fe.add_cross_asset_features(p, 60), panel, n_dates=3)


def test_full_pipeline_point_in_time(panel):
    assert lookahead_audit(
        lambda p: fe.build_feature_matrix(p, CONFIG, save=False), panel, n_dates=3
    )


def test_feature_matrix_is_clean(panel):
    X = fe.build_feature_matrix(panel, CONFIG, save=False)
    assert len(X) > 0
    assert not X.isna().any().any()
    assert "ret" not in X.columns


def test_audit_catches_full_sample_zscore(panel):
    """Negative control: a deliberately leaky pipeline must fail the audit."""

    def leaky(p: pd.DataFrame) -> pd.DataFrame:
        X = fe.add_return_features(p, [5, 21])
        return (X - X.mean()) / X.std()  # full-sample moments = look-ahead

    assert not lookahead_audit(leaky, panel, n_dates=3)
