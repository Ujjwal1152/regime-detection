"""Walk-forward validation report.

Runs the full out-of-sample backtest, prints refit/convergence stats,
OOS dwell times, crisis scoring (OOS vs in-sample side by side -- the
gap is the honest headline number), and OOS regime mix by year.
"""

import logging
import sys
from pathlib import Path

import pandas as pd
import yaml

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

from regime_detection.models.regime_models import GaussianRegimeHMM  # noqa: E402
from regime_detection.validation.backtest import (  # noqa: E402
    dwell_time_diagnostics,
    score_against_crises,
    walk_forward_backtest,
)


def main() -> None:
    logging.basicConfig(level=logging.WARNING, format="%(levelname)s %(name)s: %(message)s")
    logging.getLogger("regime_detection.validation").setLevel(logging.INFO)
    config = yaml.safe_load((REPO_ROOT / "config" / "config.yaml").read_text())
    mcfg, vcfg = config["model"], config["validation"]

    X = pd.read_parquet(REPO_ROOT / "data" / "processed" / "features.parquet")
    ret_feature = X.columns.get_loc("ret_mean_5")
    n = mcfg["n_states"]
    crisis_col = f"prob_{n - 1}"

    def factory(n_restarts: int) -> GaussianRegimeHMM:
        return GaussianRegimeHMM(
            n_states=n,
            ret_feature=ret_feature,
            covariance_type=mcfg["covariance_type"],
            n_iter=mcfg["n_iter"],
            n_restarts=n_restarts,
            random_state=mcfg["random_state"],
        )

    oos = walk_forward_backtest(
        lambda: factory(vcfg["n_restarts"]),
        X,
        vcfg["train_window_years"],
        vcfg["refit_frequency"],
        vol_gap_warn=vcfg["vol_gap_warn"],
    )
    refits = oos.drop_duplicates("refit_date")
    print(f"\nTotal refits : {len(refits)}")
    print(f"% converged  : {100 * refits['converged'].mean():.1f}")
    print(f"OOS span     : {oos.index.min().date()} -> {oos.index.max().date()} ({len(oos)} days)")

    print("\nOOS dwell-time table (real-time argmax labels):")
    print(dwell_time_diagnostics(oos["state"].values, oos.index).round(2).to_string())

    # In-sample comparator: one full-sample fit (config restarts), Viterbi
    # labels + filtered probs under full-sample parameters.
    insample_model = factory(mcfg["n_restarts"]).fit(X.values)
    is_states = insample_model.predict_states(X.values)
    is_prob = pd.Series(insample_model.predict_proba(X.values)[:, n - 1], index=X.index)

    oos_score = score_against_crises(oos["state"].values, oos.index, oos[crisis_col])
    is_score = score_against_crises(is_states, X.index, is_prob)
    side_by_side = pd.concat(
        {
            "OOS": oos_score[["pct_crisis_state", "detection_lag_bd"]],
            "in-sample": is_score[["pct_crisis_state", "detection_lag_bd"]],
        },
        axis=1,
    ).round(1)
    print("\nCrisis scoring -- OOS (walk-forward) vs in-sample (full fit):")
    print(side_by_side.to_string())

    print("\nOOS regime distribution by year (%):")
    by_year = (
        oos.groupby(oos.index.year)["state"].value_counts(normalize=True)
        .unstack(fill_value=0.0) * 100
    ).round(1)
    print(by_year.to_string())


if __name__ == "__main__":
    main()
