"""Sanity check for GaussianRegimeHMM on the full feature matrix.

Prints transition matrix, per-state SPX stats, dwell times, state
shares, crisis-window labeling (GFC, COVID), and BIC/AIC by state count.
"""

import logging
import sys
from itertools import groupby
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

from regime_detection.models.regime_models import GaussianRegimeHMM  # noqa: E402

TRADING_DAYS = 252
CRISIS_WINDOWS = {"GFC": ("2008-09", "2009-06"), "COVID": ("2020-02", "2020-04")}


def make_model(mcfg: dict, n_states: int, ret_feature: int) -> GaussianRegimeHMM:
    return GaussianRegimeHMM(
        n_states=n_states,
        ret_feature=ret_feature,
        covariance_type=mcfg["covariance_type"],
        n_iter=mcfg["n_iter"],
        n_restarts=mcfg["n_restarts"],
        random_state=mcfg["random_state"],
    )


def dwell_stats(states: np.ndarray, n_states: int) -> pd.DataFrame:
    rows = {}
    for s in range(n_states):
        runs = [len(list(g)) for k, g in groupby(states) if k == s]
        rows[s] = {
            "n_spells": len(runs),
            "mean_dwell": np.mean(runs) if runs else np.nan,
            "median_dwell": np.median(runs) if runs else np.nan,
            "max_dwell": max(runs) if runs else np.nan,
        }
    return pd.DataFrame(rows).T


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    config = yaml.safe_load((REPO_ROOT / "config" / "config.yaml").read_text())
    mcfg = config["model"]

    X = pd.read_parquet(REPO_ROOT / "data" / "processed" / "features.parquet")
    ret = (
        pd.read_parquet(REPO_ROOT / "data" / "processed" / "raw_panel.parquet")["ret"]
        .reindex(X.index)
    )
    ret_feature = X.columns.get_loc("ret_mean_5")

    model = make_model(mcfg, mcfg["n_states"], ret_feature).fit(X.values)
    states = pd.Series(model.predict_states(X.values), index=X.index, name="state")
    n = mcfg["n_states"]

    print("\n(1) Transition matrix (rows = from-state):")
    tm = pd.DataFrame(model.transition_matrix()).round(4)
    tm["row_sum"] = tm.sum(axis=1).round(6)
    print(tm.to_string())

    print("\n(2) Per-state annualized SPX return stats (Viterbi labeling):")
    per_state = pd.DataFrame(
        {
            "ann_ret": ret.groupby(states).mean() * TRADING_DAYS,
            "ann_vol": ret.groupby(states).std() * np.sqrt(TRADING_DAYS),
            "n_days": ret.groupby(states).size(),
        }
    ).round(4)
    print(per_state.to_string())

    print("\n(3) Dwell-time stats per state (days):")
    dwell = dwell_stats(states.values, n).round(2)
    print(dwell.to_string())
    floor = config["validation"]["min_dwell_days"]
    short = dwell[dwell["median_dwell"] < floor]
    if not short.empty:
        print(f"WARNING: states {list(short.index)} have median dwell < {floor} days")

    print("\n(4) % of days in each state:")
    print((states.value_counts(normalize=True).sort_index() * 100).round(2).to_string())

    print("\n(5) Crisis-window state shares (%):")
    for name, (a, b) in CRISIS_WINDOWS.items():
        share = states.loc[a:b].value_counts(normalize=True).sort_index() * 100
        dominant = share.idxmax()
        flag = "OK" if dominant == n - 1 else "** NOT the highest-vol state **"
        print(f"  {name} ({a}..{b}): dominant state = {dominant} {flag}")
        print("    " + ", ".join(f"state {s}: {v:.1f}%" for s, v in share.items()))

    print("\n(6) BIC/AIC by state count:")
    rows = []
    for k in mcfg["candidate_states"]:
        m = model if k == mcfg["n_states"] else make_model(mcfg, k, ret_feature).fit(X.values)
        rows.append(
            {"n_states": k, "bic": m.bic(X.values), "aic": m.aic(X.values),
             "loglik": m.score(X.values), "converged": m.converged_}
        )
    print(pd.DataFrame(rows).round(1).to_string(index=False))


if __name__ == "__main__":
    main()
