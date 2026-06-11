"""Student-t HMM parameter-recovery test on simulated ground truth.

Simulates a known 3-state multivariate t-HMM (nu = 4, 8, 30; distinct
means/scales; sticky 0.97-diagonal transitions), fits StudentTRegimeHMM,
and checks recovery. Tolerances are deliberately loose for CI:
transition matrix and means recover closely; nu is hard to pin down --
within a factor of ~1.5 of truth for the low-nu states is acceptable,
and the high-nu (near-Gaussian) state only needs to be identified as
clearly light-tailed.
"""

import numpy as np
import pytest

from regime_detection.models.regime_models import StudentTRegimeHMM

T = 5000
TRUE_NU = np.array([4.0, 8.0, 30.0])
TRUE_MEANS = np.array(
    [[-1.0, 0.0, 0.5],
     [0.8, 1.0, -0.5],
     [0.0, -1.5, 1.2]]
)
TRUE_SCALES = np.array(
    [[[0.50, 0.10, 0.00], [0.10, 0.60, 0.05], [0.00, 0.05, 0.40]],
     [[1.00, 0.20, 0.00], [0.20, 0.80, 0.10], [0.00, 0.10, 1.20]],
     [[2.00, -0.30, 0.00], [-0.30, 1.50, 0.20], [0.00, 0.20, 1.00]]]
)
TRUE_TRANS = np.array(
    [[0.97, 0.015, 0.015],
     [0.015, 0.97, 0.015],
     [0.015, 0.015, 0.97]]
)


@pytest.fixture(scope="module")
def sim():
    rng = np.random.default_rng(123)
    chols = [np.linalg.cholesky(s) for s in TRUE_SCALES]
    X, states, s = np.empty((T, 3)), np.empty(T, dtype=int), 0
    for t in range(T):
        states[t] = s
        u = rng.gamma(shape=TRUE_NU[s] / 2.0, scale=2.0 / TRUE_NU[s])
        X[t] = TRUE_MEANS[s] + chols[s] @ rng.standard_normal(3) / np.sqrt(u)
        s = rng.choice(3, p=TRUE_TRANS[s])
    return X, states


@pytest.fixture(scope="module")
def fitted(sim):
    X, _ = sim
    return StudentTRegimeHMM(
        n_states=3, ret_feature=0, n_iter=200, n_restarts=3, random_state=0
    ).fit(X)


@pytest.fixture(scope="module")
def alignment(fitted):
    """Map true state -> fitted state by nearest mean. Must be a bijection."""
    perm = np.array(
        [np.linalg.norm(fitted.means_ - mu, axis=1).argmin() for mu in TRUE_MEANS]
    )
    assert sorted(perm.tolist()) == [0, 1, 2], "fitted states do not separate the truth"
    return perm


def test_means_recovered(fitted, alignment):
    err = np.abs(fitted.means_[alignment] - TRUE_MEANS).max()
    assert err < 0.15, f"max mean error {err:.3f}"


def test_transition_matrix_recovered(fitted, alignment):
    recovered = fitted.transmat_[np.ix_(alignment, alignment)]
    assert np.abs(np.diag(recovered) - 0.97).max() < 0.02
    assert np.abs(recovered - TRUE_TRANS).max() < 0.03


def test_scales_recovered(fitted, alignment):
    for k in range(3):
        rel = (
            np.linalg.norm(fitted.scales_[alignment[k]] - TRUE_SCALES[k])
            / np.linalg.norm(TRUE_SCALES[k])
        )
        assert rel < 0.35, f"state {k} scale relative error {rel:.2f}"


def test_dof_recovered_within_factor(fitted, alignment):
    recovered = fitted.dofs_[alignment]
    # Low-nu states: within a factor of ~1.5 of truth (nu is hard to pin down).
    for k in (0, 1):
        assert TRUE_NU[k] / 1.5 <= recovered[k] <= TRUE_NU[k] * 1.5, (
            f"state {k}: recovered nu {recovered[k]:.1f} vs true {TRUE_NU[k]}"
        )
    # High-nu state: only needs to be identified as clearly light-tailed.
    assert recovered[2] > 12.0


def test_state_path_accuracy(sim, fitted, alignment):
    X, true_states = sim
    accuracy = np.mean(fitted.predict_states(X) == alignment[true_states])
    assert accuracy > 0.90, f"Viterbi path accuracy {accuracy:.1%}"


def test_recovery_report(sim, fitted, alignment, capsys):
    """Print recovered vs true parameters (visible with pytest -s)."""
    with capsys.disabled():
        print("\n--- Student-t HMM recovery: recovered (true) ---")
        recovered_nu = fitted.dofs_[alignment]
        for k in range(3):
            j = alignment[k]
            print(
                f"state {k}: nu = {recovered_nu[k]:6.1f} ({TRUE_NU[k]:.0f})   "
                f"mean = {np.round(fitted.means_[j], 2).tolist()} "
                f"({np.round(TRUE_MEANS[k], 2).tolist()})   "
                f"p_stay = {fitted.transmat_[j, j]:.3f} (0.970)"
            )
        print("note: nu is hard to pin down -- factor-1.5 tolerance on low-nu states.")
