"""Full-span (2003-start features) Student-t walk-forward backtest.

Optimizations vs the earlier 2018-2026 subset run:
- inline log-sum-exp in the forward/backward recursions (profiled at
  ~50% of fit time as scipy call overhead);
- validation.t_n_restarts = 4 per refit (1 warm-start candidate from
  the previous batch's last window + 3 random seeds) -- deliberately
  fewer than model.n_restarts = 10, which is reserved for the headline
  full-sample fit; the warm candidate competes with the random
  restarts, so a stale local optimum cannot silently propagate;
- refits parallelized across dates with joblib in batches of
  validation.n_jobs.

Saves to data/processed/oos_results_t_fullspan.parquet.
"""

import logging
import sys
import time
from functools import partial
from pathlib import Path

import pandas as pd
import yaml

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

from regime_detection.models.regime_models import StudentTRegimeHMM  # noqa: E402
from regime_detection.validation.backtest import walk_forward_backtest  # noqa: E402

OUT_PATH = REPO_ROOT / "data" / "processed" / "oos_results_t_fullspan.parquet"


def make_t_model(n_states: int, ret_feature: int, n_restarts: int,
                 random_state: int, dof_init: float) -> StudentTRegimeHMM:
    """Module-level factory so joblib workers can pickle it."""
    return StudentTRegimeHMM(
        n_states=n_states, ret_feature=ret_feature, n_restarts=n_restarts,
        random_state=random_state, dof_init=dof_init,
    )


def main() -> None:
    logging.basicConfig(level=logging.WARNING, format="%(levelname)s %(name)s: %(message)s")
    logging.getLogger("regime_detection.validation").setLevel(logging.INFO)
    config = yaml.safe_load((REPO_ROOT / "config" / "config.yaml").read_text())
    mcfg, vcfg = config["model"], config["validation"]

    X = pd.read_parquet(REPO_ROOT / "data" / "processed" / "features.parquet")
    factory = partial(
        make_t_model,
        n_states=mcfg["n_states"],
        ret_feature=int(X.columns.get_loc("ret_mean_5")),
        n_restarts=vcfg["t_n_restarts"],
        random_state=mcfg["random_state"],
        dof_init=mcfg["student_t_dof_init"],
    )

    t0 = time.time()
    oos = walk_forward_backtest(
        factory, X,
        vcfg["train_window_years"], vcfg["refit_frequency"],
        vol_gap_warn=vcfg["vol_gap_warn"], save=False,
        n_jobs=vcfg["n_jobs"], warm_start=True,
    )
    oos.to_parquet(OUT_PATH)

    refits = oos.drop_duplicates("refit_date")
    print(f"\nFull-span t-model walk-forward in {(time.time() - t0) / 60:.1f} min")
    print(f"Refits      : {len(refits)} ({100 * refits['converged'].mean():.1f}% converged)")
    print(f"OOS span    : {oos.index.min().date()} -> {oos.index.max().date()} ({len(oos)} days)")
    print(f"Saved to    : {OUT_PATH.relative_to(REPO_ROOT)}")


if __name__ == "__main__":
    main()
