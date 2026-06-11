"""Gaussian vs Student-t HMM comparison report.

Full-sample fits side by side (log-likelihood, BIC/AIC with the extra
nu parameters counted, per-state nu, in-sample dwell times), then
crisis detection from walk-forward OOS labels.

NOTE: the t-model walk-forward runs on a 2018-2026 SUBSET -- the full
2008-2026 span was benchmarked at ~70 min (> 30 min budget). The
Gaussian comparison on that subset is sliced from the existing
full-span oos_results.parquet (refits are identical either way since
training windows are trailing).
"""

import logging
import sys
import time
from pathlib import Path

import pandas as pd
import yaml

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

from regime_detection.models.regime_models import (  # noqa: E402
    GaussianRegimeHMM,
    StudentTRegimeHMM,
)
from regime_detection.validation.backtest import (  # noqa: E402
    dwell_time_diagnostics,
    score_against_crises,
    walk_forward_backtest,
)

T_OOS_PATH = REPO_ROOT / "data" / "processed" / "oos_results_t.parquet"
SUBSET_START = "2015-01-01"   # 3y training before the first 2018 refit


def main() -> None:
    logging.basicConfig(level=logging.WARNING, format="%(levelname)s %(name)s: %(message)s")
    logging.getLogger("regime_detection").setLevel(logging.INFO)
    config = yaml.safe_load((REPO_ROOT / "config" / "config.yaml").read_text())
    mcfg, vcfg = config["model"], config["validation"]

    X = pd.read_parquet(REPO_ROOT / "data" / "processed" / "features.parquet")
    rf = X.columns.get_loc("ret_mean_5")
    n = mcfg["n_states"]

    def gaussian(n_restarts: int) -> GaussianRegimeHMM:
        return GaussianRegimeHMM(
            n_states=n, ret_feature=rf, covariance_type=mcfg["covariance_type"],
            n_iter=mcfg["n_iter"], n_restarts=n_restarts, random_state=mcfg["random_state"],
        )

    def student_t(n_restarts: int) -> StudentTRegimeHMM:
        return StudentTRegimeHMM(
            n_states=n, ret_feature=rf, n_restarts=n_restarts,
            random_state=mcfg["random_state"], dof_init=mcfg["student_t_dof_init"],
        )

    print("=== Full-sample fits ===")
    rows = {}
    fitted = {}
    for name, factory in (("Gaussian", gaussian), ("Student-t", student_t)):
        t0 = time.time()
        m = factory(mcfg["n_restarts"]).fit(X.values)
        fitted[name] = m
        rows[name] = {
            "loglik": m.score(X.values),
            "n_params": m._n_parameters(),
            "bic": m.bic(X.values),
            "aic": m.aic(X.values),
            "converged": m.converged_,
            "fit_seconds": time.time() - t0,
        }
    print(pd.DataFrame(rows).T.round(1).to_string())
    tm = fitted["Student-t"]
    print(f"\nStudent-t per-state nu: {[round(v, 1) for v in tm.dofs_]}"
          f"  (cap = {tm.dof_cap:.0f}; a binding cap means ~Gaussian emissions)")

    print("\nIn-sample dwell times (Viterbi), Gaussian | Student-t:")
    for name, m in fitted.items():
        d = dwell_time_diagnostics(m.predict_states(X.values), X.index)
        print(f"\n  {name}:")
        print(d.round(1).to_string())

    print("\n=== Walk-forward crisis detection ===")
    g_oos = pd.read_parquet(REPO_ROOT / "data" / "processed" / "oos_results.parquet")
    crisis_col = f"prob_{n - 1}"
    g_full = score_against_crises(g_oos["state"].values, g_oos.index, g_oos[crisis_col])
    print("\nGaussian, full OOS span 2008-2026 (from existing oos_results.parquet):")
    print(g_full.round(1).to_string())

    print(f"\nStudent-t walk-forward on 2018-2026 SUBSET "
          f"(full span ~70 min > 30 min budget; refits from {SUBSET_START} features):")
    t_oos = walk_forward_backtest(
        lambda: student_t(vcfg["n_restarts"]),
        X.loc[SUBSET_START:],
        vcfg["train_window_years"],
        vcfg["refit_frequency"],
        vol_gap_warn=vcfg["vol_gap_warn"],
        save=False,
    )
    t_oos.to_parquet(T_OOS_PATH)
    print(f"  ({len(t_oos)} OOS days, {t_oos['refit_date'].nunique()} refits, "
          f"{100 * t_oos.drop_duplicates('refit_date')['converged'].mean():.0f}% converged; "
          f"saved to {T_OOS_PATH.name})")

    g_sub = g_oos.loc[t_oos.index.min():]
    side = pd.concat(
        {
            "Gaussian (subset)": score_against_crises(
                g_sub["state"].values, g_sub.index, g_sub[crisis_col]
            )[["n_days", "pct_crisis_state", "detection_lag_bd"]],
            "Student-t (subset)": score_against_crises(
                t_oos["state"].values, t_oos.index, t_oos[crisis_col]
            )[["n_days", "pct_crisis_state", "detection_lag_bd"]],
        },
        axis=1,
    ).round(1)
    print("\nCrisis scoring on the common 2018-2026 OOS subset "
          "(pre-2018 crises have no OOS days here by construction):")
    print(side.to_string())

    print("\nOOS dwell times on the subset, Gaussian | Student-t:")
    for name, frame in (("Gaussian", g_sub), ("Student-t", t_oos)):
        d = dwell_time_diagnostics(frame["state"].values, frame.index)
        print(f"\n  {name}:")
        print(d.round(1).to_string())


if __name__ == "__main__":
    main()
