"""Validation & backtesting layer.

This module is what separates a toy from a defensible model. Four checks:

1. Walk-forward out-of-sample evaluation (rolling refit, no look-ahead).
2. Regime persistence diagnostics (dwell times must be economically
   plausible -- weeks, not days).
3. Information-criterion state-count selection (BIC/AIC over 2-4 states).
4. Regime-label scoring against realized-volatility buckets and known
   crisis episodes (2008, 2011, 2015, 2020, 2022).
"""

from __future__ import annotations

import logging
from itertools import groupby
from pathlib import Path

import numpy as np
import pandas as pd


OOS_RESULTS_PATH = Path("data/processed/oos_results.parquet")

#: Exact crisis calendar used by :func:`score_against_crises`.
CRISIS_WINDOWS: dict[str, tuple[str, str]] = {
    "GFC": ("2008-09-01", "2009-03-31"),
    "US downgrade": ("2011-07-25", "2011-10-10"),
    "China deval": ("2015-08-17", "2015-09-30"),
    "COVID": ("2020-02-20", "2020-04-15"),
    "Inflation shock": ("2022-01-03", "2022-10-14"),
}


def walk_forward_backtest(
    model_factory,
    X: pd.DataFrame,
    train_years: int,
    refit_freq: str,
    vol_gap_warn: float = 0.10,
    save: bool = True,
) -> pd.DataFrame:
    """Rolling-window out-of-sample regime prediction.

    At each refit date the model trains only on the trailing
    ``train_years`` of features ending strictly before the refit date
    (asserted). Between refits, predictions are filtered probabilities
    computed with parameters frozen at the last refit; the forward pass
    is seeded from the start of the training window so the filter state
    is warm, but each P(s_t | .) conditions only on data through t.

    A *fresh* model comes from ``model_factory`` at every refit -- never
    warm-started from the previous window's parameters, because
    warm-starting would propagate one bad local optimum through the
    whole backtest instead of letting each window's restarts escape it.

    Parameters
    ----------
    model_factory : Callable[[], BaseRegimeModel]
        Returns a fresh unfitted model (avoids state leakage across refits).
    train_years : int
        Length of each training window.
    refit_freq : str
        Pandas period alias, e.g. ``"M"`` for monthly refits.
    vol_gap_warn : float
        Warn when adjacent per-state emission vols at a refit differ by
        less than this relative gap (ambiguous state relabeling).
    save : bool
        Persist the result frame to ``data/processed/oos_results.parquet``.

    Returns
    -------
    pd.DataFrame
        Per OOS date: filtered probabilities ``prob_*``, ``state``
        (argmax of filtered probs -- the real-time label), plus
        ``refit_date``, ``train_start``, ``train_end`` and ``converged``
        for auditability.
    """
    from tqdm import tqdm

    logger = logging.getLogger(__name__)
    periods = X.index.to_period(refit_freq)
    refit_dates = [X.index[periods == p][0] for p in periods.unique()]
    blocks_end = {r: e for r, e in zip(refit_dates, refit_dates[1:] + [None])}

    chunks = []
    n_refits = n_converged = 0
    for refit_date in tqdm(refit_dates, desc="walk-forward refits", unit="refit"):
        train_start = refit_date - pd.DateOffset(years=train_years)
        if train_start < X.index[0]:
            continue  # not enough history for a full training window yet
        train = X.loc[(X.index >= train_start) & (X.index < refit_date)]
        assert train.index.max() < refit_date, "training slice extends past refit date"
        assert train.index.min() >= train_start, "training slice precedes window start"

        model = model_factory().fit(train.values)  # fresh model, no warm start
        n_refits += 1
        n_converged += int(model.converged_)

        vols = model.emission_vols()
        rel_gaps = np.diff(vols) / vols[:-1]
        if rel_gaps.min() < vol_gap_warn:
            logger.warning(
                "refit %s: ambiguous relabeling, emission vols %s (min gap %.1f%%)",
                refit_date.date(), np.round(vols, 4).tolist(), 100 * rel_gaps.min(),
            )
        else:
            logger.debug("refit %s: emission vols %s", refit_date.date(), np.round(vols, 4).tolist())

        end = blocks_end[refit_date]
        block_mask = (X.index >= refit_date) & ((X.index < end) if end is not None else True)
        block = X.loc[block_mask]
        if block.empty:
            continue
        # Filter over [train_start, block_end] with frozen params; keep block rows.
        context = pd.concat([train, block])
        proba = model.predict_proba(context.values)[-len(block):]

        chunk = pd.DataFrame(
            proba, index=block.index,
            columns=[f"prob_{k}" for k in range(model.n_states)],
        )
        chunk["state"] = proba.argmax(axis=1)
        chunk["refit_date"] = refit_date
        chunk["train_start"] = train.index.min()
        chunk["train_end"] = train.index.max()
        chunk["converged"] = model.converged_
        chunks.append(chunk)

    if not chunks:
        raise ValueError("no refit window had enough history; check train_years vs sample")
    results = pd.concat(chunks)
    results.index.name = "date"
    logger.info(
        "walk-forward: %d refits (%d converged, %.1f%%), %d OOS days",
        n_refits, n_converged, 100 * n_converged / n_refits, len(results),
    )
    if save:
        OOS_RESULTS_PATH.parent.mkdir(parents=True, exist_ok=True)
        results.to_parquet(OOS_RESULTS_PATH)
        logger.info("saved OOS results to %s", OOS_RESULTS_PATH)
    return results


def dwell_time_diagnostics(states: np.ndarray, index: pd.DatetimeIndex) -> pd.DataFrame:
    """Average and distribution of consecutive days spent in each state.

    A median dwell below ``min_dwell_days`` signals the model is fitting
    noise rather than regimes.
    """
    states = np.asarray(states)
    rows = {}
    for s in np.unique(states):
        runs = [len(list(g)) for k, g in groupby(states) if k == s]
        rows[int(s)] = {
            "n_spells": len(runs),
            "mean_dwell": float(np.mean(runs)),
            "median_dwell": float(np.median(runs)),
            "min_dwell": int(min(runs)),
            "max_dwell": int(max(runs)),
        }
    out = pd.DataFrame(rows).T
    out.index.name = "state"
    return out


def select_n_states(model_factory, X: np.ndarray, candidates: list[int]) -> pd.DataFrame:
    """BIC/AIC table across candidate state counts.

    ``model_factory`` is called as ``model_factory(k)`` for each
    candidate state count ``k`` (it must parameterize ``n_states``).
    """
    rows = []
    for k in candidates:
        model = model_factory(k).fit(X)
        rows.append(
            {
                "n_states": k,
                "loglik": model.score(X),
                "bic": model.bic(X),
                "aic": model.aic(X),
                "converged": model.converged_,
            }
        )
    return pd.DataFrame(rows).set_index("n_states")


def score_against_crises(
    states: np.ndarray,
    index: pd.DatetimeIndex,
    crisis_prob: pd.Series | None = None,
    prob_threshold: float = 0.5,
) -> pd.DataFrame:
    """Fraction of known crisis windows labeled as the high-vol state.

    Crisis calendar (:data:`CRISIS_WINDOWS`): GFC, US downgrade (2011),
    China deval (2015), COVID (2020), inflation shock (2022).

    Parameters
    ----------
    states, index :
        State labels and their dates. The highest label is taken as the
        crisis state.
    crisis_prob : pd.Series, optional
        Filtered probability of the highest-vol state, indexed like
        ``index``. When given, also reports the detection lag: business
        days from crisis start until the first day the probability
        exceeds ``prob_threshold`` (NaN if never during the window).

    Returns
    -------
    pd.DataFrame
        Per crisis: window, days observed, % of days in the crisis
        state, and ``detection_lag_bd``.
    """
    labels = pd.Series(np.asarray(states), index=index)
    crisis_state = int(labels.max())
    rows = []
    for name, (start, end) in CRISIS_WINDOWS.items():
        window = labels.loc[start:end]
        row = {
            "crisis": name, "start": start, "end": end,
            "n_days": len(window),
            "pct_crisis_state": 100 * (window == crisis_state).mean() if len(window) else np.nan,
            "detection_lag_bd": np.nan,
        }
        if crisis_prob is not None and len(window):
            prob_window = crisis_prob.loc[start:end]
            detected = prob_window[prob_window > prob_threshold]
            if not detected.empty:
                row["detection_lag_bd"] = int(
                    prob_window.index.get_loc(detected.index[0])
                )
        rows.append(row)
    return pd.DataFrame(rows).set_index("crisis")


def lookahead_audit(
    feature_fn,
    panel: pd.DataFrame,
    n_dates: int = 5,
    seed: int = 42,
    min_history_frac: float = 0.25,
) -> bool:
    """Verify features are point-in-time by truncation test.

    Recomputes features on data truncated at date *t* and asserts the
    value at *t* is unchanged. Returns True if no leakage detected.

    Parameters
    ----------
    feature_fn : Callable[[pd.DataFrame], pd.DataFrame]
        Feature pipeline (or single feature group) under test.
    n_dates : int
        Number of random truncation dates to test.
    seed : int
        RNG seed, fixed for reproducible audits.
    min_history_frac : float
        Skip the earliest fraction of the sample so truncation dates
        land past the burn-in region (all-NaN rows pass trivially).
    """
    logger = logging.getLogger(__name__)
    full = feature_fn(panel)
    rng = np.random.default_rng(seed)
    lo = int(len(full) * min_history_frac)
    positions = rng.choice(np.arange(lo, len(full) - 1), size=n_dates, replace=False)

    ok = True
    for pos in sorted(positions):
        t = full.index[pos]
        truncated = feature_fn(panel.loc[:t])
        if t not in truncated.index:
            logger.error("lookahead_audit FAIL at %s: date missing after truncation", t.date())
            ok = False
            continue
        a = full.loc[t].to_numpy(dtype=float)
        b = truncated.loc[t].reindex(full.columns).to_numpy(dtype=float)
        close = np.isclose(a, b, rtol=1e-7, atol=1e-12, equal_nan=True)
        if close.all():
            logger.info("lookahead_audit OK at %s (%d features identical)", t.date(), len(a))
        else:
            bad = [c for c, good in zip(full.columns, close) if not good]
            logger.error(
                "lookahead_audit FAIL at %s: %s differ (full=%s truncated=%s)",
                t.date(), bad,
                [f"{v:.10g}" for v in full.loc[t, bad]],
                [f"{v:.10g}" for v in truncated.loc[t, bad]],
            )
            ok = False
    return ok
