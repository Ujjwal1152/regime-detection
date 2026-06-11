"""Three-way OOS comparison: Gaussian vs Student-t vs ensemble.

The ensemble OOS series is the date-wise equal-weight average of the
two walk-forward probability frames -- since averaging is per-date,
this is exactly what an ensemble walk-forward would produce. All three
columns are computed on the intersection of the saved OOS frames
(the full-span t-model file is preferred when present).

Also: state-alignment correlation check between the two OOS prob sets,
the 10 highest model-disagreement days with market context, and the
headline VaR table rerun on ensemble labels.
"""

import logging
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

from regime_detection.risk.analytics import (  # noqa: E402
    blended_forward_var,
    regime_conditional_var,
)
from regime_detection.validation.backtest import score_against_crises  # noqa: E402

ENSEMBLE_OOS_PATH = REPO_ROOT / "data" / "processed" / "oos_results_ensemble.parquet"


def empirical_transmat(states: np.ndarray, n_states: int) -> np.ndarray:
    counts = np.zeros((n_states, n_states))
    np.add.at(counts, (states[:-1], states[1:]), 1)
    return counts / counts.sum(axis=1, keepdims=True)


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    config = yaml.safe_load((REPO_ROOT / "config" / "config.yaml").read_text())
    n = config["model"]["n_states"]
    rcfg = config["risk"]
    prob_cols = [f"prob_{k}" for k in range(n)]
    crisis_col = prob_cols[-1]

    g_oos = pd.read_parquet(REPO_ROOT / "data" / "processed" / "oos_results.parquet")
    t_path = REPO_ROOT / "data" / "processed" / "oos_results_t_fullspan.parquet"
    if not t_path.exists():
        t_path = REPO_ROOT / "data" / "processed" / "oos_results_t.parquet"
    t_oos = pd.read_parquet(t_path)
    print(f"Student-t OOS source: {t_path.name}")
    common = g_oos.index.intersection(t_oos.index)
    gp, tp = g_oos.loc[common, prob_cols].to_numpy(), t_oos.loc[common, prob_cols].to_numpy()
    print(f"Common OOS span (intersection of model OOS frames): {common.min().date()} -> "
          f"{common.max().date()} ({len(common)} days)")

    # ----------------------------------------------------- alignment check
    corr = np.corrcoef(gp.T, tp.T)[:n, n:]
    print("\nState-alignment correlations, Gaussian (rows) x Student-t (cols):")
    print(pd.DataFrame(corr).round(3).to_string())
    off = corr - np.diag(np.full(n, np.inf))
    aligned = not ((np.diag(corr) < off.max(axis=1)).any() or (np.diag(corr) < off.max(axis=0)).any())
    print(f"Diagonal pairing dominates: {aligned}")
    assert aligned, "label mismatch between the two OOS probability sets"

    # ------------------------------------------------------------ ensemble
    ens_p = (gp + tp) / 2.0
    ens_p /= ens_p.sum(axis=1, keepdims=True)
    ens_states = ens_p.argmax(axis=1)
    tv = pd.Series(0.5 * np.abs(gp - tp).sum(axis=1), index=common, name="tv_disagreement")

    ens = pd.DataFrame(ens_p, index=common, columns=prob_cols)
    ens["state"] = ens_states
    ens["tv_disagreement"] = tv
    ens.to_parquet(ENSEMBLE_OOS_PATH)
    print(f"\nSaved ensemble OOS (probs, states, disagreement) to {ENSEMBLE_OOS_PATH.name}")

    # -------------------------------------------------- crisis table x 3
    tables = {
        "Gaussian": score_against_crises(
            g_oos.loc[common, "state"].values, common, g_oos.loc[common, crisis_col]
        ),
        "Student-t": score_against_crises(
            t_oos.loc[common, "state"].values, common, t_oos.loc[common, crisis_col]
        ),
        "Ensemble": score_against_crises(ens_states, common, ens[crisis_col]),
    }
    side = pd.concat(
        {k: v[["pct_crisis_state", "detection_lag_bd"]] for k, v in tables.items()}, axis=1
    ).round(1)
    print("\nCrisis detection, three ways (common OOS span; crises outside "
          "it have no OOS days):")
    print(side.to_string())

    # False alarms: crisis-state days outside any crisis window.
    from regime_detection.validation.backtest import CRISIS_WINDOWS
    in_crisis = pd.Series(False, index=common)
    for start, end in CRISIS_WINDOWS.values():
        in_crisis.loc[start:end] = True
    print("\nFalse-alarm days (crisis-labeled outside every crisis window):")
    for name, states in (("Gaussian", g_oos.loc[common, "state"].values),
                         ("Student-t", t_oos.loc[common, "state"].values),
                         ("Ensemble", ens_states)):
        fa = int(((states == n - 1) & ~in_crisis.values).sum())
        print(f"  {name:10s}: {fa} of {int((~in_crisis).sum())} non-crisis days "
              f"({100 * fa / int((~in_crisis).sum()):.1f}%)")

    # ------------------------------------- top disagreement days + context
    panel = pd.read_parquet(REPO_ROOT / "data" / "processed" / "raw_panel.parquet")
    print("\n10 highest model-disagreement days (TV distance) with market context:")
    print(f"{'date':12s} {'TV':>5s} {'G_crisis':>9s} {'T_crisis':>9s} "
          f"{'ret%':>7s} {'5d_ret%':>8s} {'VIX':>6s}")
    for date, v in tv.nlargest(10).items():
        i = panel.index.get_loc(date)
        ret_day = 100 * panel["ret"].iloc[i]
        ret_5d = 100 * panel["ret"].iloc[max(0, i - 4): i + 1].sum()
        print(f"{str(date.date()):12s} {v:5.2f} "
              f"{g_oos.loc[date, crisis_col]:9.2f} {t_oos.loc[date, crisis_col]:9.2f} "
              f"{ret_day:7.2f} {ret_5d:8.2f} {panel['vix'].iloc[i]:6.1f}")

    # --------------------------------- headline VaR on ENSEMBLE OOS labels
    ret = panel["ret"].reindex(common)
    assert not ret.isna().any()
    var_table = regime_conditional_var(
        ret, ens_states, rcfg["var_levels"], min_obs=rcfg["min_regime_obs"], n_states=n
    )
    print("\nVaR/CVaR on ENSEMBLE OOS labels (common OOS span, % daily loss):")
    print(var_table.round(3).to_string())

    transmat = empirical_transmat(ens_states, n)
    blended = blended_forward_var(transmat, ens_p[-1], var_table, rcfg["horizon_days"])
    x = var_table.loc["unconditional", "var_95_pct"]
    y = blended["blended_var_95_pct"]
    z = var_table.loc[n - 1, "var_95_pct"]
    print(f"\nHEADLINE (ensemble labels, common OOS span): Unconditional "
          f"95% VaR is {x:.2f}%; conditional on the current regime "
          f"distribution it is {y:.2f}%; in the crisis regime it is {z:.2f}% "
          f"-- a factor of {z / x:.1f} difference.")


if __name__ == "__main__":
    main()

