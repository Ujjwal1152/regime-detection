"""Sanity check for the raw data panel: run build_raw_panel and summarize."""

import logging
import sys
from pathlib import Path

import yaml

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

from regime_detection.data.loaders import build_raw_panel  # noqa: E402


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    config = yaml.safe_load((REPO_ROOT / "config" / "config.yaml").read_text())
    panel = build_raw_panel(config)

    print()
    print(f"Date range : {panel.index.min().date()} -> {panel.index.max().date()}")
    print(f"Rows       : {len(panel)}")
    print("\nNaN counts per column:")
    print(panel.isna().sum().to_string())
    print("\nLast 5 rows:")
    print(panel.tail().to_string())


if __name__ == "__main__":
    main()
