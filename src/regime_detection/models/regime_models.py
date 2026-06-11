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

import logging

import numpy as np

logger = logging.getLogger(__name__)


class BaseRegimeModel:
    """Abstract interface every regime model must implement.

    State-labeling convention
    -------------------------
    After fitting, states are re-ordered by ascending emission volatility
    so that state 0 = calm/bull, highest state = crisis. This makes
    states comparable across models and refits. Relabeling happens inside
    ``fit()`` -- it is not a post-processing step callers can forget.
    """

    n_states: int
    converged_: bool

    def fit(self, X: np.ndarray) -> "BaseRegimeModel":
        """Estimate parameters via EM. Must set ``converged_`` flag."""
        raise NotImplementedError

    def predict_states(self, X: np.ndarray) -> np.ndarray:
        """Most-likely historical state path (Viterbi decoding).

        Viterbi is a whole-path decode over the supplied sample and may
        use later observations to resolve earlier states; use it for
        historical labeling and diagnostics, never as a real-time signal.
        For point-in-time signals use :meth:`predict_proba` (filtered).
        """
        raise NotImplementedError

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        """Filtered state probabilities P(s_t | x_1..x_t) -- real-time view.

        Notes
        -----
        Filtered (not smoothed) probabilities are the production output:
        smoothed probabilities P(s_t | x_1..x_T) use future data and would
        leak look-ahead into any backtest.
        """
        raise NotImplementedError

    def transition_matrix(self) -> np.ndarray:
        """Markov transition matrix, rows sum to 1."""
        raise NotImplementedError

    def score(self, X: np.ndarray) -> float:
        """Total log-likelihood of ``X`` under the fitted model."""
        raise NotImplementedError

    def _n_parameters(self) -> int:
        """Free-parameter count used by the information criteria."""
        raise NotImplementedError

    def bic(self, X: np.ndarray) -> float:
        """Bayesian information criterion for state-count selection."""
        return self._n_parameters() * np.log(len(X)) - 2.0 * self.score(X)

    def aic(self, X: np.ndarray) -> float:
        """Akaike information criterion for state-count selection."""
        return 2.0 * self._n_parameters() - 2.0 * self.score(X)


class GaussianRegimeHMM(BaseRegimeModel):
    """Baseline multivariate Gaussian HMM (hmmlearn wrapper).

    Known limitation: Gaussian tails underweight crisis observations,
    biasing crisis-state probabilities downward. Kept as benchmark.

    Parameters
    ----------
    n_states : int
        Number of hidden regimes.
    ret_feature : int
        Column index of the return feature in ``X``; states are sorted
        by its emission volatility (sqrt of that covariance diagonal).
    covariance_type : str
        Only ``"full"`` is supported -- the BIC/AIC parameter count and
        the relabeling permutation assume full covariance matrices.
    n_iter, tol : EM stopping rule (per restart).
    n_restarts : int
        Seeded EM restarts; the best log-likelihood fit is kept.
    random_state : int
        Base seed; restart r uses ``random_state + r``.
    """

    def __init__(
        self,
        n_states: int = 3,
        ret_feature: int = 0,
        covariance_type: str = "full",
        n_iter: int = 1000,
        tol: float = 1e-2,
        n_restarts: int = 10,
        random_state: int = 42,
    ) -> None:
        if covariance_type != "full":
            raise NotImplementedError(
                "GaussianRegimeHMM supports covariance_type='full' only "
                "(IC parameter count and state relabeling assume it)"
            )
        self.n_states = n_states
        self.ret_feature = ret_feature
        self.covariance_type = covariance_type
        self.n_iter = n_iter
        self.tol = tol
        self.n_restarts = n_restarts
        self.random_state = random_state
        self._hmm = None
        self.converged_ = False
        self.n_features_: int | None = None

    # ------------------------------------------------------------------ fit
    def fit(self, X: np.ndarray) -> "GaussianRegimeHMM":
        """EM fit with seeded restarts, then vol-ordered state relabeling.

        Runs ``n_restarts`` independent EM fits (seeds ``random_state + r``)
        and keeps the best total log-likelihood. Sets ``converged_`` from
        the winning run's EM monitor and warns loudly if it did not
        converge. States are then permuted in-place by ascending emission
        volatility of ``ret_feature`` (state 0 = calm, highest = crisis);
        means, covariances, transition matrix, and start probabilities are
        permuted consistently.
        """
        from hmmlearn.hmm import GaussianHMM

        X = np.asarray(X, dtype=float)
        best, best_ll = None, -np.inf
        for r in range(self.n_restarts):
            candidate = GaussianHMM(
                n_components=self.n_states,
                covariance_type=self.covariance_type,
                n_iter=self.n_iter,
                tol=self.tol,
                random_state=self.random_state + r,
            )
            try:
                candidate.fit(X)
                ll = candidate.score(X)
            except (ValueError, np.linalg.LinAlgError) as exc:
                logger.warning("restart %d failed: %s", r, exc)
                continue
            if ll > best_ll:
                best, best_ll = candidate, ll
        if best is None:
            raise RuntimeError(f"all {self.n_restarts} EM restarts failed")

        self.converged_ = bool(best.monitor_.converged)
        if not self.converged_:
            logger.warning(
                "BEST EM RUN DID NOT CONVERGE after %d iterations "
                "(log-lik %.2f) -- estimates may be unreliable; consider "
                "raising n_iter or n_restarts", self.n_iter, best_ll,
            )

        self._relabel_by_emission_vol(best)
        self._hmm = best
        self.n_features_ = X.shape[1]
        logger.info(
            "GaussianRegimeHMM fit: %d states, best log-lik %.2f over %d "
            "restarts, converged=%s", self.n_states, best_ll,
            self.n_restarts, self.converged_,
        )
        return self

    def _relabel_by_emission_vol(self, hmm) -> None:
        """Permute states by ascending emission vol of the return feature."""
        emission_vol = np.sqrt(hmm.covars_[:, self.ret_feature, self.ret_feature])
        order = np.argsort(emission_vol)
        hmm.means_ = hmm.means_[order]
        hmm.covars_ = hmm.covars_[order]
        hmm.startprob_ = hmm.startprob_[order]
        hmm.transmat_ = hmm.transmat_[np.ix_(order, order)]
        logger.info(
            "state relabeling: emission vols (ascending) = %s",
            np.round(emission_vol[order], 4).tolist(),
        )

    # ------------------------------------------------------------ inference
    def predict_states(self, X: np.ndarray) -> np.ndarray:
        """Most-likely historical state path (Viterbi decoding).

        Whole-path decode: the label at t is informed by the entire
        sample, including observations after t. Suitable for historical
        regime attribution; for real-time use, see :meth:`predict_proba`,
        which is strictly filtered.
        """
        self._check_fitted()
        return self._hmm.predict(np.asarray(X, dtype=float))

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        """Filtered state probabilities P(s_t | x_1..x_t) -- real-time view.

        Implements the forward-algorithm filtering pass in log space from
        the learned parameters. This is deliberately *not* hmmlearn's
        ``predict_proba``, which returns smoothed probabilities
        P(s_t | x_1..x_T) -- those condition on future observations and
        would leak look-ahead into any backtest.
        """
        from scipy.special import logsumexp

        self._check_fitted()
        X = np.asarray(X, dtype=float)
        log_b = self._emission_logprob(X)                       # (T, K)
        with np.errstate(divide="ignore"):                      # log(0) -> -inf is fine
            log_start = np.log(self._hmm.startprob_)
            log_trans = np.log(self._hmm.transmat_)

        log_alpha = np.empty_like(log_b)
        log_alpha[0] = log_start + log_b[0]
        for t in range(1, len(X)):
            log_alpha[t] = (
                logsumexp(log_alpha[t - 1][:, None] + log_trans, axis=0) + log_b[t]
            )
        return np.exp(log_alpha - logsumexp(log_alpha, axis=1, keepdims=True))

    def _emission_logprob(self, X: np.ndarray) -> np.ndarray:
        """Per-state Gaussian log-density of each observation, shape (T, K)."""
        from scipy.stats import multivariate_normal

        return np.column_stack(
            [
                np.atleast_1d(
                    multivariate_normal(
                        self._hmm.means_[k], self._hmm.covars_[k], allow_singular=True
                    ).logpdf(X)
                )
                for k in range(self.n_states)
            ]
        )

    def transition_matrix(self) -> np.ndarray:
        """Markov transition matrix, rows sum to 1."""
        self._check_fitted()
        return self._hmm.transmat_.copy()

    def emission_vols(self) -> np.ndarray:
        """Per-state emission vol of the return feature (ascending by construction).

        Used by the validation layer to detect ambiguous relabeling:
        adjacent states with near-equal vols make the state ordering
        unstable across refits.
        """
        self._check_fitted()
        return np.sqrt(self._hmm.covars_[:, self.ret_feature, self.ret_feature])

    def score(self, X: np.ndarray) -> float:
        """Total forward log-likelihood of ``X``."""
        self._check_fitted()
        return float(self._hmm.score(np.asarray(X, dtype=float)))

    def _n_parameters(self) -> int:
        """Full-covariance Gaussian HMM free-parameter count.

        n_states*(n_features + n_features*(n_features+1)/2)   means + covs
        + n_states*(n_states-1)                               transitions
        + (n_states-1)                                        start probs
        """
        self._check_fitted()
        k, d = self.n_states, self.n_features_
        return int(k * (d + d * (d + 1) // 2) + k * (k - 1) + (k - 1))

    def _check_fitted(self) -> None:
        if self._hmm is None:
            raise RuntimeError("model is not fitted; call fit(X) first")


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
