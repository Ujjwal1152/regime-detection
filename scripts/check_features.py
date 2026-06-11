"""Sanity check for the feature matrix: build it and summarize.

Includes a stress-vs-calm check: vol and credit features must average
higher in 2008 (GFC) than in 2017 (low-vol year).
"""

import logging
import sys
from pathlib import Path

import pandas as pd
import yaml

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

from regime_detection.data.loaders import build_raw_panel  # noqa: E402
from regime_detection.features.engineering import build_feature_matrix  # noqa: E402


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    config = yaml.safe_load((REPO_ROOT / "config" / "config.yaml").read_text())
    panel = build_raw_panel(config)
    X = build_feature_matrix(panel, config)

    print()
    print(f"Date range : {X.index.min().date()} -> {X.index.max().date()}")
    print(f"Rows       : {len(X)}")
    print(f"Columns    : {list(X.columns)}")
    print("\nSummary stats per feature:")
    with pd.option_context("display.width", 140):
        print(X.describe().T[["mean", "std", "min", "max"]].round(3).to_string())

    print("\nStress (2008) vs calm (2017) means -- vol & credit features:")
    stress_cols = [c for c in X.columns if c.startswith("vol_") or c.startswith("credit_")]
    comparison = pd.DataFrame(
        {"2008": X.loc["2008", stress_cols].mean(), "2017": X.loc["2017", stress_cols].mean()}
    ).round(3)
    print(comparison.to_string())


if __name__ == "__main__":
    main()
