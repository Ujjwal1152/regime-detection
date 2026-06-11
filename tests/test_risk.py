"""Risk-analytics contract tests on constructed data with known answers."""

import numpy as np
import pandas as pd
import pytest

from regime_detection.risk.analytics import (
    blended_forward_var,
    defensive_tilt_signal,
    expected_regime_durations,
    regime_conditional_var,
    regime_return_distributions,
)

LEVELS = [0.95, 0.99]


@pytest.fixture(scope="module")
def sample():
    rng = np.random.default_rng(3)
    calm = rng.normal(0.0005, 0.006, 1000)
    crisis = rng.normal(-0.002, 0.025, 300)
    returns = pd.Series(np.concatenate([calm, crisis]))
    states = np.concatenate([np.zeros(1000, dtype=int), np.ones(300, dtype=int)])
    return returns, states


def test_var_positive_and_cvar_dominates(sample):
    returns, states = sample
    table = regime_conditional_var(returns, states, LEVELS, min_obs=100, n_states=2)
    for lv in LEVELS:
        pct = round(lv * 100)
        assert (table[f"var_{pct}_pct"] > 0).all()
        assert (table[f"cvar_{pct}_pct"] >= table[f"var_{pct}_pct"]).all()
    assert table.loc[1, "var_95_pct"] > table.loc[0, "var_95_pct"]
    assert "unconditional" in table.index
    assert not table["low_confidence"].any()


def test_low_confidence_flag_and_empty_regime(sample):
    returns, states = sample
    table = regime_conditional_var(returns, states, LEVELS, min_obs=400, n_states=3)
    assert not table.loc[0, "low_confidence"]          # 1000 days
    assert table.loc[1, "low_confidence"]              # 300 < 400
    assert np.isfinite(table.loc[1, "var_99_pct"])     # still computed
    assert table.loc[2, "n_days"] == 0                 # absent regime: explicit NaN row
    assert np.isnan(table.loc[2, "var_95_pct"])


def test_return_distributions_annualization(sample):
    returns, states = sample
    dist = regime_return_distributions(returns, states)
    calm = returns[states == 0]
    assert dist.loc[0, "ann_mean_pct"] == pytest.approx(100 * calm.mean() * 252)
    assert dist.loc[0, "ann_vol_pct"] == pytest.approx(100 * calm.std() * np.sqrt(252))
    assert dist.loc["unconditional", "n_days"] == len(returns)


def test_expected_regime_durations():
    transmat = np.array([[0.99, 0.01], [0.05, 0.95]])
    d = expected_regime_durations(transmat)
    assert d[0] == pytest.approx(100.0)
    assert d[1] == pytest.approx(20.0)
    assert np.isinf(expected_regime_durations(np.eye(2))[0])


def test_blended_forward_var_known_answer(sample):
    returns, states = sample
    table = regime_conditional_var(returns, states, LEVELS, min_obs=100, n_states=2)
    v0, v1 = table.loc[0, "var_95_pct"], table.loc[1, "var_95_pct"]

    # Identity transitions: blend is exactly the probability-weighted average.
    blended = blended_forward_var(np.eye(2), np.array([0.5, 0.5]), table, horizon_days=5)
    assert blended["blended_var_95_pct"] == pytest.approx(0.5 * (v0 + v1))
    assert blended["unconditional_var_95_pct"] == pytest.approx(
        table.loc["unconditional", "var_95_pct"]
    )

    # Certain calm state stays calm under identity transitions.
    pinned = blended_forward_var(np.eye(2), np.array([1.0, 0.0]), table, horizon_days=10)
    assert pinned["blended_var_95_pct"] == pytest.approx(v0)

    # Blend always lies within the regime VaR range.
    transmat = np.array([[0.9, 0.1], [0.2, 0.8]])
    b = blended_forward_var(transmat, np.array([0.3, 0.7]), table, horizon_days=21)
    assert min(v0, v1) <= b["blended_var_95_pct"] <= max(v0, v1)


def test_defensive_tilt_max_rule_fires_on_any_crossing():
    thresholds = {"gaussian": 0.95, "student_t": 0.90}
    assert defensive_tilt_signal({"gaussian": 0.97, "student_t": 0.20}, thresholds) is True
    assert defensive_tilt_signal({"gaussian": 0.10, "student_t": 0.91}, thresholds) is True
    assert defensive_tilt_signal({"gaussian": 0.95, "student_t": 0.90}, thresholds) is False


def test_defensive_tilt_single_mode_uses_named_model():
    proba = {"gaussian": 0.97, "student_t": 0.20}
    thresholds = {"gaussian": 0.95, "student_t": 0.90}
    assert defensive_tilt_signal(proba, thresholds, mode="single", model="gaussian") is True
    assert defensive_tilt_signal(proba, thresholds, mode="single", model="student_t") is False


def test_defensive_tilt_rejects_bad_inputs():
    proba = {"gaussian": 0.5}
    with pytest.raises(ValueError, match="mode"):
        defensive_tilt_signal(proba, {"gaussian": 0.9}, mode="median_rule")
    with pytest.raises(KeyError):
        defensive_tilt_signal(proba, {"gaussian": 0.9, "student_t": 0.9})
    with pytest.raises(KeyError):
        defensive_tilt_signal(proba, {"gaussian": 0.9}, mode="single", model="student_t")
