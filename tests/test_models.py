"""Model contract tests, parameterized over every implemented model class.

- Transition matrix rows sum to 1.
- Filtered probabilities sum to 1 per date.
- State relabeling by emission vol is stable across refits.
- Student-t dof estimates stay in (2, 200].

Runs on data simulated from a known 2-state regime process so the
contracts are checked against ground truth, fast.
"""

import numpy as np
import pytest

from regime_detection.models.regime_models import GaussianRegimeHMM, StudentTRegimeHMM

T = 800
RET_FEATURE = 0  # simulated column 0 plays the role of the return feature


@pytest.fixture(scope="module")
def sim() -> np.ndarray:
    """Two persistent regimes: calm (low vol) and crisis (high vol)."""
    rng = np.random.default_rng(7)
    trans = np.array([[0.97, 0.03], [0.05, 0.95]])
    means = [np.array([0.3, 0.0, -0.1]), np.array([-0.5, 1.5, 0.8])]
    covs = [np.diag([0.3, 0.4, 0.3]), np.diag([2.0, 1.5, 1.2])]
    X, s = np.empty((T, 3)), 0
    for t in range(T):
        X[t] = rng.multivariate_normal(means[s], covs[s])
        s = rng.choice(2, p=trans[s])
    return X


def fit_model(cls, X: np.ndarray, seed: int):
    return cls(
        n_states=2, ret_feature=RET_FEATURE, n_iter=300, n_restarts=3, random_state=seed
    ).fit(X)


@pytest.fixture(scope="module", params=[GaussianRegimeHMM, StudentTRegimeHMM],
                ids=lambda c: c.__name__)
def model_cls(request):
    return request.param


@pytest.fixture(scope="module")
def model(model_cls, sim):
    return fit_model(model_cls, sim, seed=0)


def test_transition_rows_sum_to_one(model):
    rows = model.transition_matrix().sum(axis=1)
    assert np.allclose(rows, 1.0, atol=1e-10)


def test_filtered_probabilities_sum_to_one(model, sim):
    proba = model.predict_proba(sim)
    assert proba.shape == (T, 2)
    assert np.all(proba >= 0.0) and np.all(proba <= 1.0)
    assert np.allclose(proba.sum(axis=1), 1.0, atol=1e-10)


def test_filtered_probabilities_are_point_in_time(model, sim):
    """Truncating the sample must not change earlier filtered probs.

    This is the filtered-vs-smoothed distinction: smoothed probabilities
    condition on the full sample and would fail this test.
    """
    full = model.predict_proba(sim)
    for cut in (300, 550):
        truncated = model.predict_proba(sim[:cut])
        assert np.allclose(truncated, full[:cut], atol=1e-12)


def test_relabeling_stable_across_seeded_fits(model_cls, sim):
    m1, m2 = fit_model(model_cls, sim, seed=0), fit_model(model_cls, sim, seed=1234)
    for m in (m1, m2):
        vols = m.emission_vols()
        assert np.all(np.diff(vols) > 0), "states not sorted by emission vol"
    agreement = np.mean(m1.predict_states(sim) == m2.predict_states(sim))
    assert agreement > 0.9, f"state paths agree on only {agreement:.1%} of dates"


def test_information_criteria_parameter_count(model, model_cls, sim):
    """BIC/AIC use k(d + d(d+1)/2) + k(k-1) + (k-1), plus k dofs for the t."""
    k, d = 2, 3
    n_params = k * (d + d * (d + 1) // 2) + k * (k - 1) + (k - 1)
    if model_cls is StudentTRegimeHMM:
        n_params += k
    ll = model.score(sim)
    assert np.isclose(model.bic(sim), n_params * np.log(T) - 2 * ll)
    assert np.isclose(model.aic(sim), 2 * n_params - 2 * ll)


def test_converged_flag_is_set(model):
    assert model.converged_ is True


def test_student_t_dofs_in_bounds(sim):
    m = fit_model(StudentTRegimeHMM, sim, seed=0)
    assert np.all(m.dofs_ > 2.0) and np.all(m.dofs_ <= m.dof_cap)
