"""Presentation-quality visualizations.

Every figure is styled for a client/stakeholder deck: clean axes,
consistent regime colors (state 0 = muted green, 1 = grey, 2 = muted
red), fonts >= 11pt, readable in black-and-white (hatching/linestyle
vary, not just color), and saved as 300-dpi PNGs to
``reports/figures`` with a source-and-date footer.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

FIGURES_DIR = Path("reports/figures")
FOOTER = "Daily data 2003–2026, OOS walk-forward, monthly refit"

REGIME_COLORS = ["#5e8d5a", "#8c8c8c", "#b85450"]      # calm / mid / crisis
REGIME_HATCHES = ["", "//", "xx"]
REGIME_NAMES = ["calm (0)", "mid (1)", "crisis (2)"]
REGIME_SHADE_ALPHA = [0.12, 0.28, 0.45]                # distinct grey levels in B&W

MODEL_COLORS = {"Gaussian": "#34537d", "Student-t": "#cda35c", "Ensemble": "#7b6888"}
MODEL_HATCHES = {"Gaussian": "", "Student-t": "//", "Ensemble": ".."}
MODEL_LINESTYLES = {"Gaussian": "-", "Student-t": "--", "Ensemble": "-."}
MODEL_MARKERS = {"Gaussian": "o", "Student-t": "s", "Ensemble": "^"}

CRISIS_SHORT = {
    "GFC": "GFC", "US downgrade": "2011", "China deval": "2015",
    "COVID": "COVID", "Inflation shock": "2022",
}


def apply_style() -> None:
    """Shared deck style: white background, no chart junk, fonts >= 11pt."""
    plt.rcParams.update({
        "figure.facecolor": "white",
        "axes.facecolor": "white",
        "savefig.facecolor": "white",
        "font.size": 11,
        "axes.titlesize": 13,
        "axes.labelsize": 11,
        "legend.fontsize": 11,
        "xtick.labelsize": 11,
        "ytick.labelsize": 11,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "grid.color": "#e2e2e2",
        "grid.linewidth": 0.6,
        "axes.axisbelow": True,
        "hatch.linewidth": 0.5,
    })


def save_figure(fig, name: str) -> Path:
    """300-dpi PNG with the source-and-date footer; returns the path."""
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    fig.text(0.01, -0.015, FOOTER, fontsize=11, color="#777777", ha="left", va="top")
    path = FIGURES_DIR / f"{name}.png"
    fig.savefig(path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    return path


def _state_runs(states: np.ndarray):
    """Yield (start_pos, end_pos_inclusive, state) for contiguous label runs."""
    breaks = np.flatnonzero(np.diff(states) != 0)
    starts = np.concatenate([[0], breaks + 1])
    ends = np.concatenate([breaks, [len(states) - 1]])
    for s, e in zip(starts, ends):
        yield s, e, int(states[s])


def plot_regime_overlay(
    prices: pd.Series,
    proba: pd.DataFrame,
    crisis_windows: dict[str, tuple[str, str]],
) -> Path:
    """SPX log price with OOS ensemble regime shading, stacked filtered
    probabilities beneath, and crisis windows marked with labeled spans."""
    states = proba.to_numpy().argmax(axis=1)
    idx = proba.index

    fig, (ax1, ax2) = plt.subplots(
        2, 1, figsize=(12.5, 7.5), sharex=True,
        gridspec_kw={"height_ratios": [2.4, 1.0], "hspace": 0.08},
    )
    ax1.plot(idx, prices.reindex(idx), color="0.1", lw=1.0, zorder=4)
    for s, e, k in _state_runs(states):
        ax1.axvspan(idx[s], idx[e], facecolor=REGIME_COLORS[k],
                    alpha=REGIME_SHADE_ALPHA[k], lw=0, zorder=1)
    for name, (start, end) in crisis_windows.items():
        ax1.axvspan(pd.Timestamp(start), pd.Timestamp(end), facecolor="none",
                    edgecolor="0.15", lw=1.0, zorder=5)
        mid = pd.Timestamp(start) + (pd.Timestamp(end) - pd.Timestamp(start)) / 2
        ax1.text(mid, 1.015, CRISIS_SHORT.get(name, name), ha="center", va="bottom",
                 fontsize=11, color="0.15",
                 transform=ax1.get_xaxis_transform())
    ax1.set_yscale("log")
    ax1.set_ylabel("SPX price index\n(2008-01 = 100, log scale)")
    ax1.set_yticks([50, 100, 200, 400, 800])
    ax1.set_yticklabels(["50", "100", "200", "400", "800"])

    polys = ax2.stackplot(
        idx, proba.to_numpy().T, colors=REGIME_COLORS, labels=REGIME_NAMES, lw=0
    )
    for poly, hatch in zip(polys, REGIME_HATCHES):
        poly.set_hatch(hatch)
        poly.set_edgecolor("white")
        poly.set_linewidth(0.0)
    ax2.set_ylim(0, 1)
    ax2.set_ylabel("filtered\nprobability")
    ax2.set_xlabel("date")
    ax2.margins(x=0)
    ax1.margins(x=0)

    fig.legend(*ax2.get_legend_handles_labels(), loc="upper center",
               bbox_to_anchor=(0.5, 1.005), ncol=3, frameon=False)
    fig.suptitle("Out-of-sample regimes (ensemble) over SPX, 2008–2026", y=1.045)
    return save_figure(fig, "regime_overlay")


def plot_transition_heatmap(transmats: dict[str, np.ndarray]) -> Path:
    """Component transition matrices side by side on a shared grey scale,
    diagonal cells annotated with expected durations 1/(1-p_ii)."""
    fig, axes = plt.subplots(1, len(transmats), figsize=(5.2 * len(transmats), 4.6))
    axes = np.atleast_1d(axes)
    im = None
    for ax, (name, P) in zip(axes, transmats.items()):
        im = ax.imshow(P, cmap="Greys", vmin=0.0, vmax=1.0)
        ax.grid(False)
        for i in range(P.shape[0]):
            for j in range(P.shape[1]):
                label = f"{P[i, j]:.3f}"
                if i == j:
                    label += f"\n({1.0 / (1.0 - P[i, i]):.0f} bd)"
                ax.text(j, i, label, ha="center", va="center", fontsize=11,
                        color="white" if P[i, j] > 0.55 else "0.15")
        ax.set_xticks(range(P.shape[1]), [n.split(" ")[0] for n in REGIME_NAMES])
        ax.set_yticks(range(P.shape[0]), [n.split(" ")[0] for n in REGIME_NAMES])
        ax.set_xlabel("to state")
        ax.set_title(name)
    axes[0].set_ylabel("from state")
    fig.colorbar(im, ax=axes, shrink=0.85, label="transition probability")
    fig.suptitle("Empirical OOS transition matrices "
                 "(diagonal: expected dwell, business days)", y=1.02)
    return save_figure(fig, "transition_matrices")


def plot_regime_var_comparison(regime_var: pd.DataFrame) -> Path:
    """Headline figure: per-regime VaR/CVaR vs unconditional, with the
    crisis-to-unconditional ratio annotated above the crisis bars."""
    metrics = [c for c in regime_var.columns if c.startswith(("var_", "cvar_"))]
    metrics = sorted(metrics, key=lambda c: (int(c.rsplit("_", 2)[-2]), c.startswith("cvar")))
    labels = [c.replace("_pct", "").replace("_", " ").upper() for c in metrics]
    groups = [0, 1, 2, "unconditional"]
    group_names = REGIME_NAMES + ["unconditional"]
    colors = REGIME_COLORS + ["#f2f2f2"]
    hatches = REGIME_HATCHES + [".."]

    fig, ax = plt.subplots(figsize=(10.5, 6))
    width = 0.19
    xs = np.arange(len(metrics))
    for b, (g, gname) in enumerate(zip(groups, group_names)):
        vals = regime_var.loc[g, metrics].astype(float).to_numpy()
        ax.bar(xs + (b - 1.5) * width, vals, width=width, label=gname,
               facecolor=colors[b], hatch=hatches[b], edgecolor="0.2", lw=0.7)
    for m, metric in enumerate(metrics):
        crisis_val = float(regime_var.loc[2, metric])
        ratio = crisis_val / float(regime_var.loc["unconditional", metric])
        ax.text(xs[m] + 0.5 * width, crisis_val + 0.12, f"{ratio:.1f}×",
                ha="center", va="bottom", fontsize=11, fontweight="bold", color="0.1")
    ax.set_xticks(xs, labels)
    ax.set_ylabel("loss (% of portfolio, 1-day horizon)")
    ax.set_xlabel("risk measure (historical method)")
    ax.set_title("Crisis-regime tail risk vs the unconditional view\n"
                 "(walk-forward OOS ensemble labels; × = crisis / unconditional)")
    ax.legend(loc="upper left", frameon=False)
    return save_figure(fig, "regime_var_comparison")


def plot_walkforward_diagnostics(
    states_per_model: dict[str, np.ndarray], fwd_vol: pd.Series
) -> Path:
    """P(regime label | forward-vol decile) heatmaps, one panel per model."""
    ok = fwd_vol.notna().to_numpy()
    deciles = pd.qcut(fwd_vol[ok], 10, labels=False).to_numpy()

    fig, axes = plt.subplots(1, len(states_per_model),
                             figsize=(4.6 * len(states_per_model), 3.9))
    im = None
    for ax, (name, states) in zip(np.atleast_1d(axes), states_per_model.items()):
        s = np.asarray(states)[ok]
        M = np.zeros((3, 10))
        np.add.at(M, (s, deciles), 1)
        M /= M.sum(axis=0, keepdims=True)
        im = ax.imshow(M, cmap="Greys", vmin=0.0, vmax=1.0, aspect="auto")
        ax.grid(False)
        for i in range(3):
            for j in range(10):
                ax.text(j, i, f"{100 * M[i, j]:.0f}", ha="center", va="center",
                        fontsize=11, color="white" if M[i, j] > 0.55 else "0.15")
        ax.set_xticks(range(10), [str(d) for d in range(1, 11)])
        ax.set_yticks(range(3), [n.split(" ")[0] for n in REGIME_NAMES])
        ax.set_title(name)
    mid = len(np.atleast_1d(axes)) // 2
    np.atleast_1d(axes)[mid].set_xlabel(
        "forward 21-bd realized-vol decile (10 = most stressed)"
    )
    np.atleast_1d(axes)[0].set_ylabel("OOS regime label")
    fig.colorbar(im, ax=axes, shrink=0.9, label="P(label | decile)")
    fig.suptitle("Do OOS labels line up with future realized vol? "
                 "(% of each vol decile per label)", y=1.06)
    return save_figure(fig, "walkforward_diagnostics")


def plot_operating_curves(
    curves: dict[str, tuple[np.ndarray, np.ndarray]],
    marks_05: dict[str, tuple[float, float]],
    max_rule_point: tuple[float, float],
    fa_budget_pct: float,
    lag_cap_bd: int,
) -> Path:
    """Lag-vs-false-alarm curves with the 10% budget line, fixed-0.5
    markers, the max-rule point, and the saturation annotation."""
    fig, ax = plt.subplots(figsize=(10.5, 6.2))
    for name, (fa, lag) in curves.items():
        ax.plot(fa, lag, color=MODEL_COLORS[name], ls=MODEL_LINESTYLES[name],
                marker=MODEL_MARKERS[name], ms=4.5, lw=1.6, label=name)
    for name, (fa, lag) in marks_05.items():
        ax.scatter([fa], [lag], marker="x", s=120, lw=2.4,
                   color=MODEL_COLORS[name], zorder=6)
        ax.annotate("0.5", (fa, lag), textcoords="offset points", xytext=(7, 5),
                    fontsize=11, color=MODEL_COLORS[name])
    ax.scatter([max_rule_point[0]], [max_rule_point[1]], marker="*", s=240,
               facecolor="0.1", edgecolor="white", zorder=7)
    ax.annotate("max-rule\n(per-model calibrated)", max_rule_point,
                textcoords="offset points", xytext=(10, -2), fontsize=11, color="0.1")
    ax.axvline(fa_budget_pct, color="0.35", ls=":", lw=1.4)
    ax.text(fa_budget_pct + 0.15, float(np.mean(ax.get_ylim())),
            f"{fa_budget_pct:.0f}% FA budget", fontsize=11, color="0.35",
            rotation=90, ha="left", va="center")
    ax.annotate(
        "Filtered probabilities saturate near 0/1:\n"
        "the Gaussian's calibrated 10%-budget threshold\n"
        "sits at ~1.0 and its 0.1–0.9 sweep collapses\n"
        "into a single operating point.",
        xy=(0.985, 0.55), xycoords="axes fraction", ha="right", va="top",
        fontsize=11, color="0.25",
        bbox={"boxstyle": "round,pad=0.45", "fc": "#f7f7f7", "ec": "0.6", "lw": 0.7},
    )
    ax.set_xlabel("false-alarm rate vs forward-vol stress (% of non-stress days)")
    ax.set_ylabel(f"mean detection lag (business days, capped at {lag_cap_bd})")
    ax.set_title("Crisis-alert operating points, full OOS span\n"
                 "(× = fixed 0.5 threshold: the unfair original comparison)")
    ax.legend(loc="lower left", frameon=False)
    return save_figure(fig, "operating_curves")


def plot_detection_lags(lags: pd.DataFrame, capped: pd.DataFrame, lag_cap_bd: int) -> Path:
    """Grouped bars: detection lag per crisis and model at calibrated
    thresholds; never-fired bars capped at ``lag_cap_bd`` and hatched."""
    crises = list(lags.index)
    models = list(lags.columns)
    fig, ax = plt.subplots(figsize=(10.5, 6))
    width = 0.26
    xs = np.arange(len(crises))
    for b, model in enumerate(models):
        vals = lags[model].to_numpy(dtype=float)
        for i, x in enumerate(xs):
            is_capped = bool(capped.loc[crises[i], model])
            ax.bar(x + (b - 1) * width, vals[i], width=width,
                   facecolor=MODEL_COLORS[model],
                   alpha=0.45 if is_capped else 1.0,
                   hatch="xxx" if is_capped else MODEL_HATCHES[model],
                   edgecolor="0.2", lw=0.7)
            if is_capped:
                ax.text(x + (b - 1) * width, vals[i] + 1.5, f"{lag_cap_bd}+",
                        ha="center", va="bottom", fontsize=11, color="0.2")
            elif vals[i] < 3:  # near-zero bars are invisible without a value label
                ax.text(x + (b - 1) * width, vals[i] + 1.5, f"{vals[i]:.0f}",
                        ha="center", va="bottom", fontsize=11, color="0.2")
    from matplotlib.patches import Patch

    handles = [
        Patch(facecolor=MODEL_COLORS[m], hatch=MODEL_HATCHES[m], edgecolor="0.2", label=m)
        for m in models
    ] + [Patch(facecolor="#dddddd", hatch="xxx", edgecolor="0.2",
               label=f"never fired within {lag_cap_bd} bd (capped)")]
    ax.legend(handles=handles, loc="upper right", frameon=False)

    pos_2011 = crises.index("US downgrade") if "US downgrade" in crises else None
    if pos_2011 is not None:
        top = max(float(lags.iloc[pos_2011].max()), lag_cap_bd)
        ax.annotate("feature-set blind spot", xy=(xs[pos_2011], top + 6),
                    ha="center", fontsize=11, fontstyle="italic", color="0.2")
    ax.set_ylim(0, lag_cap_bd + 18)
    ax.set_xticks(xs, [CRISIS_SHORT.get(c, c) for c in crises])
    ax.set_xlabel("crisis episode")
    ax.set_ylabel("detection lag (business days)")
    ax.set_title("Crisis detection lag at calibrated thresholds "
                 "(matched 10% false-alarm budget)")
    return save_figure(fig, "detection_lags")
