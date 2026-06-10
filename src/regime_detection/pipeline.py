"""End-to-end orchestration.

Single entry point: load config -> fetch data -> build features ->
fit models -> validate -> compute risk -> render figures -> emit report.

Usage
-----
    python -m regime_detection.pipeline --config config/config.yaml
"""

from __future__ import annotations


def run(config_path: str) -> None:
    """Execute the full pipeline.

    Steps
    -----
    1. Load YAML config.
    2. ``loaders.build_raw_panel``
    3. ``engineering.build_feature_matrix``
    4. Fit Gaussian, Student-t, switching-GARCH models; build ensemble.
    5. ``backtest.walk_forward_backtest`` + diagnostics.
    6. ``analytics.regime_conditional_var`` and friends.
    7. ``plots.*`` -> reports/figures.
    """
    raise NotImplementedError


if __name__ == "__main__":
    raise NotImplementedError
