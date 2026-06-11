"""Validate the BAA10Y-for-BAMLC0A0CM credit-spread substitution.

FRED serves only the trailing ~3 years of ICE BofA IG OAS (BAMLC0A0CM),
so config uses BAA10Y (Moody's Baa - 10y Treasury). This script
quantifies how close the proxy is on the overlapping window:
correlation of levels and of 21-bd changes.
"""

import logging
import sys
from pathlib import Path

import yaml

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

from regime_detection.data.loaders import fetch_fred_series  # noqa: E402


def main() -> None:
    logging.basicConfig(level=logging.WARNING)
    config = yaml.safe_load((REPO_ROOT / "config" / "config.yaml").read_text())
    start = config["data"]["start_date"]
    cache = config["data"]["cache_dir"]

    oas = fetch_fred_series("BAMLC0A0CM", start, cache_dir=cache)
    baa = fetch_fred_series("BAA10Y", start, cache_dir=cache)
    both = oas.to_frame("ig_oas").join(baa.rename("baa10y"), how="inner").dropna()
    chg = both.diff(21).dropna()

    print(f"Overlap window: {both.index.min().date()} -> {both.index.max().date()} "
          f"({len(both)} daily observations)")
    print(f"Correlation of levels      : {both['ig_oas'].corr(both['baa10y']):.3f}")
    print(f"Correlation of 21-bd changes: {chg['ig_oas'].corr(chg['baa10y']):.3f}")


if __name__ == "__main__":
    main()
