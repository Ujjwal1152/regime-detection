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
    """HMM with multivariate Student-t emissions (custom EM).

    Emission model: conditional on state k, x_t is multivariate t with
    location ``mu_k``, scale matrix ``Sigma_k`` and per-state dof
    ``nu_k``. EM uses the normal/inverse-gamma representation
    x_t | u_t ~ N(mu_k, Sigma_k / u_t), u_t ~ Gamma(nu_k/2, nu_k/2):

    - E-step: state responsibilities gamma_t(k) from log-space
      forward-backward, plus expected precision weights
      E[u_t | x_t, k] = (nu_k + d) / (nu_k + delta_tk) where delta_tk is
      the squared Mahalanobis distance (vectorized via Cholesky solves).
    - M-step: mu_k, Sigma_k are weight-adjusted (responsibility x
      u-weight); nu_k solves the standard digamma equation via brentq,
      bracketed in [dof_floor, dof_cap] = [2.1, 200]. A binding cap is
      logged: nu -> 200 means the state is effectively Gaussian, which
      is itself informative. Transition matrix and start probabilities
      update exactly as in standard Baum-Welch.
    - Sigma_k regularized with ``reg`` on the diagonal; all
      forward-backward and Viterbi computations are in log space.

    Interface contract matches :class:`GaussianRegimeHMM` exactly:
    relabeling by ascending emission vol inside ``fit()``, seeded
    restarts keeping the best log-likelihood, filtered
    ``predict_proba``, BIC/AIC (with the K extra nu parameters counted).
    For the t-distribution the emission vol used for relabeling is the
    *actual* per-state std of the return feature,
    ``sqrt(Sigma_k[r, r] * nu_k / (nu_k - 2))``.
    """

    def __init__(
        self,
        n_states: int = 3,
        ret_feature: int = 0,
        n_iter: int = 300,
        tol: float = 1e-2,
        n_restarts: int = 10,
        random_state: int = 42,
        dof_init: float = 5.0,
        dof_floor: float = 2.1,
        dof_cap: float = 200.0,
        reg: float = 1e-6,
    ) -> None:
        self.n_states = n_states
        self.ret_feature = ret_feature
        self.n_iter = n_iter
        self.tol = tol
        self.n_restarts = n_restarts
        self.random_state = random_state
        self.dof_init = dof_init
        self.dof_floor = dof_floor
        self.dof_cap = dof_cap
        self.reg = reg
        self.means_: np.ndarray | None = None
        self.scales_: np.ndarray | None = None
        self.dofs_: np.ndarray | None = None
        self.startprob_: np.ndarray | None = None
        self.transmat_: np.ndarray | None = None
        self.converged_ = False
        self.n_features_: int | None = None

    # ----------------------------------------------------------- densities
    def _log_t_and_maha(
        self, X: np.ndarray, means: np.ndarray, scales: np.ndarray, dofs: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray]:
        """Per-state log t-density and squared Mahalanobis, shapes (T, K)."""
        from scipy.linalg import solve_triangular
        from scipy.special import gammaln

        T, d = X.shape
        log_b = np.empty((T, self.n_states))
        delta = np.empty((T, self.n_states))
        for k in range(self.n_states):
            L = np.linalg.cholesky(scales[k])
            z = solve_triangular(L, (X - means[k]).T, lower=True)
            dk = np.einsum("it,it->t", z, z)
            nu = dofs[k]
            delta[:, k] = dk
            log_b[:, k] = (
                gammaln((nu + d) / 2.0)
                - gammaln(nu / 2.0)
                - 0.5 * d * np.log(nu * np.pi)
                - np.log(np.diag(L)).sum()
                - 0.5 * (nu + d) * np.log1p(dk / nu)
            )
        return log_b, delta

    def _forward(self, log_b: np.ndarray, log_start: np.ndarray, log_trans: np.ndarray) -> np.ndarray:
        from scipy.special import logsumexp

        log_alpha = np.empty_like(log_b)
        log_alpha[0] = log_start + log_b[0]
        for t in range(1, len(log_b)):
            log_alpha[t] = logsumexp(log_alpha[t - 1][:, None] + log_trans, axis=0) + log_b[t]
        return log_alpha

    def _backward(self, log_b: np.ndarray, log_trans: np.ndarray) -> np.ndarray:
        from scipy.special import logsumexp

        log_beta = np.zeros_like(log_b)
        for t in range(len(log_b) - 2, -1, -1):
            log_beta[t] = logsumexp(log_trans + (log_b[t + 1] + log_beta[t + 1])[None, :], axis=1)
        return log_beta

    # ------------------------------------------------------------------ EM
    def _solve_dof(self, gamma_k: np.ndarray, u_k: np.ndarray, nu_old: float, n_k: float, d: int) -> float:
        """New nu_k from the digamma equation, bracketed in [floor, cap]."""
        from scipy.optimize import brentq
        from scipy.special import digamma

        e_log_u = digamma((nu_old + d) / 2.0) - np.log((nu_old + d) / 2.0) + np.log(u_k)
        c = 1.0 + (gamma_k @ (e_log_u - u_k)) / n_k

        def f(nu: float) -> float:
            return -digamma(nu / 2.0) + np.log(nu / 2.0) + c

        if f(self.dof_floor) < 0:        # f is decreasing: root below the floor
            logger.debug("dof floor %.1f binds", self.dof_floor)
            return self.dof_floor
        if f(self.dof_cap) > 0:          # root above the cap: ~Gaussian state
            logger.debug("dof cap %.0f binds (state ~Gaussian)", self.dof_cap)
            return self.dof_cap
        return brentq(f, self.dof_floor, self.dof_cap)

    def _fit_once(self, X: np.ndarray, seed: int) -> dict:
        """One EM run from a seeded initialization."""
        from sklearn.cluster import KMeans

        rng = np.random.default_rng(seed)
        T, d = X.shape
        K = self.n_states
        eye = self.reg * np.eye(d)

        means = KMeans(n_clusters=K, n_init=1, random_state=seed).fit(X).cluster_centers_
        means = means + rng.normal(0.0, 0.05, means.shape) * X.std(axis=0)
        scales = np.tile(np.cov(X.T) + eye, (K, 1, 1))
        dofs = np.full(K, self.dof_init)
        transmat = np.full((K, K), 0.1 / max(K - 1, 1))
        np.fill_diagonal(transmat, 0.9)
        transmat += rng.uniform(0.0, 0.02, (K, K))
        transmat /= transmat.sum(axis=1, keepdims=True)
        startprob = np.full(K, 1.0 / K)

        from scipy.special import logsumexp

        prev_ll, converged = -np.inf, False
        for _ in range(self.n_iter):
            log_b, delta = self._log_t_and_maha(X, means, scales, dofs)
            with np.errstate(divide="ignore"):
                log_start, log_trans = np.log(startprob), np.log(transmat)
            log_alpha = self._forward(log_b, log_start, log_trans)
            ll = float(logsumexp(log_alpha[-1]))
            if not np.isfinite(ll):
                raise ValueError("log-likelihood diverged")
            if ll - prev_ll < self.tol:
                converged = True
                break
            prev_ll = ll

            log_beta = self._backward(log_b, log_trans)
            gamma = np.exp(log_alpha + log_beta - ll)
            xi_sum = np.exp(
                log_alpha[:-1, :, None] + log_trans[None]
                + (log_b + log_beta)[1:, None, :] - ll
            ).sum(axis=0)

            startprob = gamma[0] / gamma[0].sum()
            transmat = xi_sum / xi_sum.sum(axis=1, keepdims=True)
            u = (dofs + d) / (dofs + delta)                       # (T, K)
            n_k = gamma.sum(axis=0)
            if (n_k < d + 2).any():
                raise ValueError(f"degenerate state occupancy {np.round(n_k, 1)}")
            w = gamma * u
            for k in range(K):
                mu = (w[:, k] @ X) / w[:, k].sum()
                diff = X - mu
                means[k] = mu
                scales[k] = (diff * w[:, k, None]).T @ diff / n_k[k] + eye
                dofs[k] = self._solve_dof(gamma[:, k], u[:, k], dofs[k], n_k[k], d)

        return {
            "means": means, "scales": scales, "dofs": dofs,
            "startprob": startprob, "transmat": transmat,
            "loglik": ll, "converged": converged,
        }

    def fit(self, X: np.ndarray) -> "StudentTRegimeHMM":
        """EM fit with seeded restarts, then vol-ordered state relabeling.

        Same protocol as the Gaussian class: ``n_restarts`` independent
        EM runs (seeds ``random_state + r``), best log-likelihood kept,
        ``converged_`` set with a loud warning on non-convergence, and
        states permuted inside ``fit()`` by ascending emission vol of
        ``ret_feature`` (variance-adjusted: sqrt(Sigma_rr * nu/(nu-2))).
        """
        X = np.asarray(X, dtype=float)
        best, best_ll = None, -np.inf
        for r in range(self.n_restarts):
            try:
                run = self._fit_once(X, self.random_state + r)
            except (ValueError, np.linalg.LinAlgError) as exc:
                logger.warning("restart %d failed: %s", r, exc)
                continue
            if run["loglik"] > best_ll:
                best, best_ll = run, run["loglik"]
        if best is None:
            raise RuntimeError(f"all {self.n_restarts} EM restarts failed")

        self.converged_ = bool(best["converged"])
        if not self.converged_:
            logger.warning(
                "BEST EM RUN DID NOT CONVERGE after %d iterations "
                "(log-lik %.2f) -- estimates may be unreliable", self.n_iter, best_ll,
            )

        vols = np.sqrt(
            best["scales"][:, self.ret_feature, self.ret_feature]
            * best["dofs"] / (best["dofs"] - 2.0)
        )
        order = np.argsort(vols)
        self.means_ = best["means"][order]
        self.scales_ = best["scales"][order]
        self.dofs_ = best["dofs"][order]
        self.startprob_ = best["startprob"][order]
        self.transmat_ = best["transmat"][np.ix_(order, order)]
        self.n_features_ = X.shape[1]

        if (self.dofs_ >= self.dof_cap).any():
            logger.warning(
                "dof cap %.0f binds for state(s) %s -- effectively Gaussian emissions",
                self.dof_cap, np.flatnonzero(self.dofs_ >= self.dof_cap).tolist(),
            )
        logger.info(
            "StudentTRegimeHMM fit: %d states, best log-lik %.2f over %d restarts, "
            "converged=%s, dofs=%s, emission vols=%s",
            self.n_states, best_ll, self.n_restarts, self.converged_,
            np.round(self.dofs_, 2).tolist(), np.round(vols[order], 4).tolist(),
        )
        return self

    # ------------------------------------------------------------ inference
    def predict_states(self, X: np.ndarray) -> np.ndarray:
        """Most-likely historical state path (log-space Viterbi).

        Whole-path decode (uses observations after t to resolve the
        label at t); for real-time signals use :meth:`predict_proba`.
        """
        self._check_fitted()
        X = np.asarray(X, dtype=float)
        log_b, _ = self._log_t_and_maha(X, self.means_, self.scales_, self.dofs_)
        with np.errstate(divide="ignore"):
            log_start, log_trans = np.log(self.startprob_), np.log(self.transmat_)

        T = len(X)
        ptr = np.zeros((T, self.n_states), dtype=int)
        dp = log_start + log_b[0]
        for t in range(1, T):
            cand = dp[:, None] + log_trans
            ptr[t] = cand.argmax(axis=0)
            dp = cand.max(axis=0) + log_b[t]
        path = np.empty(T, dtype=int)
        path[-1] = int(dp.argmax())
        for t in range(T - 2, -1, -1):
            path[t] = ptr[t + 1, path[t + 1]]
        return path

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        """Filtered state probabilities P(s_t | x_1..x_t) -- real-time view.

        Log-space forward pass only -- never smoothed: smoothed
        probabilities P(s_t | x_1..x_T) condition on future observations
        and would leak look-ahead into any backtest.
        """
        from scipy.special import logsumexp

        self._check_fitted()
        X = np.asarray(X, dtype=float)
        log_b, _ = self._log_t_and_maha(X, self.means_, self.scales_, self.dofs_)
        with np.errstate(divide="ignore"):
            log_alpha = self._forward(log_b, np.log(self.startprob_), np.log(self.transmat_))
        return np.exp(log_alpha - logsumexp(log_alpha, axis=1, keepdims=True))

    def transition_matrix(self) -> np.ndarray:
        """Markov transition matrix, rows sum to 1."""
        self._check_fitted()
        return self.transmat_.copy()

    def emission_vols(self) -> np.ndarray:
        """Per-state emission std of the return feature (ascending).

        Variance-adjusted for the t-distribution:
        ``sqrt(Sigma[r, r] * nu / (nu - 2))``.
        """
        self._check_fitted()
        return np.sqrt(
            self.scales_[:, self.ret_feature, self.ret_feature]
            * self.dofs_ / (self.dofs_ - 2.0)
        )

    def score(self, X: np.ndarray) -> float:
        """Total forward log-likelihood of ``X``."""
        from scipy.special import logsumexp

        self._check_fitted()
        X = np.asarray(X, dtype=float)
        log_b, _ = self._log_t_and_maha(X, self.means_, self.scales_, self.dofs_)
        with np.errstate(divide="ignore"):
            log_alpha = self._forward(log_b, np.log(self.startprob_), np.log(self.transmat_))
        return float(logsumexp(log_alpha[-1]))

    def _n_parameters(self) -> int:
        """Gaussian full-covariance count plus the K per-state dofs."""
        self._check_fitted()
        k, d = self.n_states, self.n_features_
        return int(k * (d + d * (d + 1) // 2) + k * (k - 1) + (k - 1) + k)

    def _check_fitted(self) -> None:
        if self.means_ is None:
            raise RuntimeError("model is not fitted; call fit(X) first")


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
