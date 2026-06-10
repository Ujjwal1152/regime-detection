"""Regime models.

Three model families plus an ensemble:

1. ``GaussianRegimeHMM`` -- baseline, wraps hmmlearn.GaussianHMM.
2. ``StudentTRegimeHMM`` -- custom EM with Student-t emissions (fat tails).
3. ``SwitchingGARCH``    -- Markov-switching GARCH via the ``arch`` toolkit
   and custom filtering.
4. ``RegimeEnsemble``    -- probability averaging across models with
   state alignment (states are label-matched by sorting on emission vol).

All models expose the same interface so validation and risk layers are
model-agnostic:

    fit(X) -> self
    predict_states(X) -> np.ndarray            # Viterbi path
    predict_proba(X) -> np.ndarray             # filtered probabilities
    transition_matrix() -> np.ndarray
    score(X) -> float                          # log-likelihood
    bic(X) / aic(X) -> float
"""

from __future__ import annotations

import numpy as np


class BaseRegimeModel:
    """Abstract interface every regime model must implement.

    State-labeling convention
    -------------------------
    After fitting, states are re-ordered by ascending emission volatility
    so that state 0 = calm/bull, highest state = crisis. This makes
    states comparable across models and refits.
    """

    def fit(self, X: np.ndarray) -> "BaseRegimeModel":
        """Estimate parameters via EM. Must set ``converged_`` flag."""
        raise NotImplementedError

    def predict_states(self, X: np.ndarray) -> np.ndarray:
        """Most-likely historical state path (Viterbi decoding)."""
        raise NotImplementedError

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        """Filtered state probabilities P(s_t | x_1..x_t) -- real-time view.

        Notes
        -----
        Filtered (not smoothed) probabilities are the production output:
        smoothed probabilities use future data and would leak look-ahead
        into any backtest.
        """
        raise NotImplementedError

    def transition_matrix(self) -> np.ndarray:
        """Markov transition matrix, rows sum to 1."""
        raise NotImplementedError

    def bic(self, X: np.ndarray) -> float:
        """Bayesian information criterion for state-count selection."""
        raise NotImplementedError


class GaussianRegimeHMM(BaseRegimeModel):
    """Baseline multivariate Gaussian HMM (hmmlearn wrapper).

    Known limitation: Gaussian tails underweight crisis observations,
    biasing crisis-state probabilities downward. Kept as benchmark.
    """


class StudentTRegimeHMM(BaseRegimeModel):
    """HMM with multivariate Student-t emissions.

    Implements EM where the M-step estimates location, scale matrix, and
    degrees of freedom per state (dof via Newton root of the digamma
    equation). Heavier tails materially improve crisis-state detection.
    """


class SwitchingGARCH(BaseRegimeModel):
    """Markov-switching GARCH(1,1) on the return series.

    Captures volatility clustering *within* regimes that constant-
    covariance HMMs miss. Univariate on returns; combined with the
    multivariate HMMs through the ensemble.
    """


class RegimeEnsemble(BaseRegimeModel):
    """Probability-averaging ensemble over fitted regime models.

    Handles state alignment across models before averaging and exposes
    per-model diagnostics for the validation layer.
    """
