"""Presentation-quality visualizations.

Every figure is styled for a client/stakeholder deck: clean axes,
consistent regime colors (state 0 = green, 1 = grey, 2 = red), and
saved to ``reports/figures``.
"""

from __future__ import annotations

import numpy as np
import pandas as pd


def plot_regime_overlay(prices: pd.Series, states: np.ndarray, proba: np.ndarray):
    """Two-panel figure: price series with regime background shading,
    stacked-area filtered regime probabilities below."""
    raise NotImplementedError


def plot_transition_heatmap(transmat: np.ndarray, state_names: list[str]):
    """Annotated transition-probability heatmap with expected durations."""
    raise NotImplementedError


def plot_regime_var_comparison(regime_var: pd.DataFrame):
    """Bar chart: VaR/CVaR per regime vs unconditional -- the headline
    'your bull-market VaR understates crisis risk by X%' chart."""
    raise NotImplementedError


def plot_walkforward_diagnostics(oos_results: pd.DataFrame, realized_vol: pd.Series):
    """Out-of-sample regime labels against realized-vol buckets."""
    raise NotImplementedError
