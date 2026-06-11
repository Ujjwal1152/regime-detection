"""RegimeEnsemble contract tests: alignment, averaging, disagreement."""

import logging

import numpy as np
import pytest

from regime_detection.models.regime_models import (
    GaussianRegimeHMM,
    RegimeEnsemble,
    StudentTRegimeHMM,
)

T = 800


@pytest.fixture(scope="module")
def sim() -> np.ndarray:
    rng = np.random.default_rng(7)
    trans = np.array([[0.97, 0.03], [0.05, 0.95]])
    means = [np.array([0.3, 0.0, -0.1]), np.array([-0.5, 1.5, 0.8])]
    covs = [np.diag([0.3, 0.4, 0.3]), np.diag([2.0, 1.5, 1.2])]
    X, s = np.empty((T, 3)), 0
    for t in range(T):
        X[t] = rng.multivariate_normal(means[s], covs[s])
        s = rng.choice(2, p=trans[s])
    return X


@pytest.fixture(scope="module")
def components(sim):
    g = GaussianRegimeHMM(n_states=2, ret_feature=0, n_iter=300, n_restarts=2, random_state=0).fit(sim)
    t = StudentTRegimeHMM(n_states=2, ret_feature=0, n_iter=300, n_restarts=2, random_state=0).fit(sim)
    return g, t


@pytest.fixture(scope="module")
def ensemble(components, sim):
    return RegimeEnsemble(list(components)).fit(sim)


class _LabelSwapped:
    """Fake component whose state labels are deliberately permuted."""

    def __init__(self, base):
        self._base = base
        self.n_states = base.n_states
        self.converged_ = base.converged_

    def predict_proba(self, X):
        return self._base.predict_proba(X)[:, ::-1]


def test_alignment_diagonal_dominates(ensemble):
    (corr,) = ensemble.alignment_corr_
    for i in range(2):
        off_row = np.delete(corr[i], i)
        off_col = np.delete(corr[:, i], i)
        assert corr[i, i] > off_row.max()
        assert corr[i, i] > off_col.max()


def test_misalignment_warns(components, sim, caplog):
    g, _ = components
    bad = RegimeEnsemble([g, _LabelSwapped(g)])
    with caplog.at_level(logging.WARNING, logger="regime_detection.models.regime_models"):
        bad.fit(sim)
    assert any("alignment" in r.message for r in caplog.records), "no misalignment warning"


def test_proba_is_renormalized_equal_weight_average(ensemble, components, sim):
    proba = ensemble.predict_proba(sim)
    g, t = components
    expected = (g.predict_proba(sim) + t.predict_proba(sim)) / 2.0
    expected /= expected.sum(axis=1, keepdims=True)
    assert np.allclose(proba, expected, atol=1e-12)
    assert np.allclose(proba.sum(axis=1), 1.0, atol=1e-10)


def test_component_proba_and_disagreement(ensemble, components, sim):
    proba_g = components[0].predict_proba(sim)
    proba_t = components[1].predict_proba(sim)
    ensemble.predict_proba(sim)

    assert set(ensemble.component_proba_) == {"GaussianRegimeHMM", "StudentTRegimeHMM"}
    assert np.allclose(ensemble.component_proba_["GaussianRegimeHMM"], proba_g)

    expected_tv = 0.5 * np.abs(proba_g - proba_t).sum(axis=1)
    assert np.allclose(ensemble.disagreement_, expected_tv)
    assert (ensemble.disagreement_ >= 0).all() and (ensemble.disagreement_ <= 1).all()


def test_states_are_filtered_argmax(ensemble, sim):
    assert np.array_equal(ensemble.predict_states(sim), ensemble.predict_proba(sim).argmax(axis=1))


def test_transition_matrix_is_weighted_average(ensemble, components):
    g, t = components
    expected = 0.5 * (g.transition_matrix() + t.transition_matrix())
    assert np.allclose(ensemble.transition_matrix(), expected)
    assert np.allclose(ensemble.transition_matrix().sum(axis=1), 1.0)
    assert set(ensemble.component_transition_matrices()) == {
        "GaussianRegimeHMM", "StudentTRegimeHMM",
    }


def test_n_states_mismatch_rejected(components, sim):
    g, _ = components
    g3 = GaussianRegimeHMM(n_states=3, ret_feature=0, n_iter=100, n_restarts=1, random_state=0)
    with pytest.raises(ValueError, match="n_states"):
        RegimeEnsemble([g, g3.fit(sim)])
