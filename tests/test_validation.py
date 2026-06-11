"""Validation-layer contract tests.

- walk_forward_backtest: no training slice past the refit date, audit
  columns present, filtered probabilities valid.
- dwell_time_diagnostics: exact run-length accounting.
- score_against_crises: known toy answer for window share and lag.
- select_n_states: table over candidates.
"""

import numpy as np
import pandas as pd
import pytest

from regime_detection.models.regime_models import GaussianRegimeHMM
from regime_detection.validation.backtest import (
    calibrate_thresholds,
    dwell_time_diagnostics,
    score_against_crises,
    select_n_states,
    walk_forward_backtest,
)

T = 700


@pytest.fixture(scope="module")
def X() -> pd.DataFrame:
    """Two persistent simulated regimes on a business-day index."""
    rng = np.random.default_rng(11)
    trans = np.array([[0.97, 0.03], [0.05, 0.95]])
    means = [np.array([0.3, 0.0, -0.1]), np.array([-0.5, 1.5, 0.8])]
    covs = [np.diag([0.3, 0.4, 0.3]), np.diag([2.0, 1.5, 1.2])]
    out, s = np.empty((T, 3)), 0
    for t in range(T):
        out[t] = rng.multivariate_normal(means[s], covs[s])
        s = rng.choice(2, p=trans[s])
    return pd.DataFrame(out, index=pd.bdate_range("2020-01-01", periods=T))


def factory(n_states: int = 2, seed: int = 0) -> GaussianRegimeHMM:
    return GaussianRegimeHMM(
        n_states=n_states, ret_feature=0, n_iter=200, n_restarts=2, random_state=seed
    )


def test_walk_forward_contract(X):
    oos = walk_forward_backtest(factory, X, train_years=1, refit_freq="M", save=False)

    for col in ("prob_0", "prob_1", "state", "refit_date", "train_start", "train_end", "converged"):
        assert col in oos.columns
    assert (oos["train_end"] < oos["refit_date"]).all(), "training data leaked past refit date"
    assert (oos["refit_date"] <= oos.index).all(), "prediction before its refit date"

    proba = oos[["prob_0", "prob_1"]].to_numpy()
    assert np.allclose(proba.sum(axis=1), 1.0, atol=1e-10)
    assert ((proba >= 0) & (proba <= 1)).all()
    # one refit per calendar month after the first full training window
    assert oos["refit_date"].nunique() > 12
    # OOS dates never overlap any of their own training window
    assert (oos.index > oos["train_end"]).all()


def test_dwell_time_diagnostics_exact():
    states = np.array([0, 0, 1, 1, 1, 0, 2])
    d = dwell_time_diagnostics(states, pd.bdate_range("2024-01-01", periods=len(states)))
    assert d.loc[0, "n_spells"] == 2 and d.loc[0, "mean_dwell"] == 1.5
    assert d.loc[1, "n_spells"] == 1 and d.loc[1, "max_dwell"] == 3
    assert d.loc[2, "n_spells"] == 1 and d.loc[2, "median_dwell"] == 1


def test_score_against_crises_toy():
    idx = pd.bdate_range("2008-08-01", "2009-04-30")
    states = pd.Series(0, index=idx)
    window = idx[(idx >= "2008-09-01") & (idx <= "2009-03-31")]
    states.loc[window[3]:window[-1]] = 2  # crisis state from the 4th window day
    prob = (states == 2).astype(float) * 0.9

    table = score_against_crises(states.values, idx, crisis_prob=prob)
    gfc = table.loc["GFC"]
    assert gfc["n_days"] == len(window)
    assert gfc["pct_crisis_state"] == pytest.approx(100 * (len(window) - 3) / len(window))
    assert gfc["detection_lag_bd"] == 3
    assert np.isnan(table.loc["COVID", "pct_crisis_state"]) or table.loc["COVID", "n_days"] == 0


def test_calibrate_thresholds_meets_budget():
    rng = np.random.default_rng(5)
    stress = np.zeros(2000, dtype=bool)
    stress[:200] = True
    probs = {"gaussian": rng.beta(0.3, 0.3, 2000), "student_t": rng.beta(2, 5, 2000)}
    thresholds = calibrate_thresholds(probs, stress, fa_budget=0.10)
    for name, p in probs.items():
        fa = (p[~stress] > thresholds[name]).mean()
        assert fa <= 0.10 + 1e-9, f"{name}: false-alarm rate {fa:.3f} over budget"
        assert fa > 0.05, f"{name}: threshold absurdly conservative"


def test_calibrate_thresholds_validates_inputs():
    stress = np.zeros(10, dtype=bool)
    with pytest.raises(ValueError, match="fa_budget"):
        calibrate_thresholds({"m": np.ones(10)}, stress, fa_budget=1.5)
    with pytest.raises(ValueError, match="stress labels"):
        calibrate_thresholds({"m": np.ones(5)}, stress)
    with pytest.raises(ValueError, match="non-stress"):
        calibrate_thresholds({"m": np.ones(10)}, ~stress)


def test_select_n_states_table(X):
    table = select_n_states(lambda k: factory(k), X.values, [2, 3])
    assert list(table.index) == [2, 3]
    assert np.isfinite(table[["loglik", "bic", "aic"]].to_numpy()).all()
    assert table["converged"].dtype == bool
