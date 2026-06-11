"""Regenerate all six report figures from saved parquets only.

No model refitting happens here -- every input is read from
data/processed (OOS probability frames, raw panel) so the full set
rebuilds in seconds. The full-span ensemble is the date-wise average
of the two saved component frames (averaging, not fitting).
"""

import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import numpy as np
import pandas as pd
import yaml

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

from regime_detection.risk.analytics import regime_conditional_var  # noqa: E402
from regime_detection.validation.backtest import (  # noqa: E402
    CRISIS_WINDOWS,
    calibrate_thresholds,
)
from regime_detection.viz import plots  # noqa: E402

LAG_CAP_BD = 90
THRESHOLD_GRID = np.round(np.arange(0.10, 0.901, 0.05), 2)


def empirical_transmat(states: np.ndarray, n_states: int) -> np.ndarray:
    counts = np.zeros((n_states, n_states))
    np.add.at(counts, (states[:-1], states[1:]), 1)
    return counts / counts.sum(axis=1, keepdims=True)


def detection_lags(alarm: np.ndarray, index: pd.DatetimeIndex) -> tuple[dict, dict]:
    lags, capped = {}, {}
    for name, (start, end) in CRISIS_WINDOWS.items():
        pos = index.searchsorted(pd.Timestamp(start))
        if pos >= len(index) or index[pos] > pd.Timestamp(end):
            continue
        hits = np.flatnonzero(alarm[pos: pos + LAG_CAP_BD])
        lags[name] = int(hits[0]) if len(hits) else LAG_CAP_BD
        capped[name] = not len(hits)
    return lags, capped


def main() -> None:
    config = yaml.safe_load((REPO_ROOT / "config" / "config.yaml").read_text())
    rcfg = config["risk"]
    n = config["model"]["n_states"]
    prob_cols = [f"prob_{k}" for k in range(n)]
    processed = REPO_ROOT / "data" / "processed"

    g = pd.read_parquet(processed / "oos_results.parquet")
    t = pd.read_parquet(processed / "oos_results_t_fullspan.parquet")
    idx = g.index.intersection(t.index)
    gp = g.loc[idx, prob_cols].to_numpy()
    tp = t.loc[idx, prob_cols].to_numpy()
    ens = (gp + tp) / 2.0
    ens /= ens.sum(axis=1, keepdims=True)
    proba_ens = pd.DataFrame(ens, index=idx, columns=prob_cols)

    states = {
        "Gaussian": g.loc[idx, "state"].to_numpy(),
        "Student-t": t.loc[idx, "state"].to_numpy(),
        "Ensemble": ens.argmax(axis=1),
    }
    crisis_probs = {"Gaussian": gp[:, -1], "Student-t": tp[:, -1], "Ensemble": ens[:, -1]}

    ret = pd.read_parquet(processed / "raw_panel.parquet")["ret"]
    prices = 100.0 * np.exp(ret.reindex(idx).cumsum())
    vol_w = config["features"]["vol_window"]
    fwd_vol = ret.rolling(vol_w).std().shift(-vol_w).reindex(idx)
    valid = fwd_vol.notna().to_numpy()
    stress = (fwd_vol >= fwd_vol.dropna().quantile(rcfg["stress_vol_quantile"])).to_numpy()

    thresholds = calibrate_thresholds(
        {k: p[valid] for k, p in crisis_probs.items()}, stress[valid], rcfg["fa_budget"]
    )

    def fa_rate(alarm: np.ndarray) -> float:
        return 100.0 * alarm[valid & ~stress].mean()

    # Sweep curves + fixed-0.5 marks + max-rule point.
    curves, marks_05 = {}, {}
    for name, p in crisis_probs.items():
        fas, mls = [], []
        for th in THRESHOLD_GRID:
            alarm = p > th
            lag, _ = detection_lags(alarm, idx)
            fas.append(fa_rate(alarm))
            mls.append(np.mean(list(lag.values())))
        curves[name] = (np.array(fas), np.array(mls))
        i = int(np.flatnonzero(THRESHOLD_GRID == 0.5)[0])
        marks_05[name] = (fas[i], mls[i])
    max_alarm = (crisis_probs["Gaussian"] > thresholds["Gaussian"]) | (
        crisis_probs["Student-t"] > thresholds["Student-t"]
    )
    mr_lags, _ = detection_lags(max_alarm, idx)
    max_rule_point = (fa_rate(max_alarm), float(np.mean(list(mr_lags.values()))))

    # Detection lags at calibrated thresholds.
    lag_rows, cap_rows = {}, {}
    for name, p in crisis_probs.items():
        lags, capped = detection_lags(p > thresholds[name], idx)
        lag_rows[name], cap_rows[name] = lags, capped
    lags_df = pd.DataFrame(lag_rows).reindex(CRISIS_WINDOWS)
    capped_df = pd.DataFrame(cap_rows).reindex(CRISIS_WINDOWS).fillna(False)

    var_table = regime_conditional_var(
        ret.reindex(idx), states["Ensemble"], rcfg["var_levels"],
        min_obs=rcfg["min_regime_obs"], n_states=n,
    )
    transmats = {
        "Gaussian": empirical_transmat(states["Gaussian"], n),
        "Student-t": empirical_transmat(states["Student-t"], n),
    }

    plots.apply_style()
    paths = [
        plots.plot_regime_overlay(prices, proba_ens, CRISIS_WINDOWS),
        plots.plot_transition_heatmap(transmats),
        plots.plot_regime_var_comparison(var_table),
        plots.plot_walkforward_diagnostics(states, fwd_vol),
        plots.plot_operating_curves(
            curves, marks_05, max_rule_point, 100 * rcfg["fa_budget"], LAG_CAP_BD
        ),
        plots.plot_detection_lags(lags_df, capped_df, LAG_CAP_BD),
    ]
    for p in paths:
        print(f"saved {p.relative_to(REPO_ROOT) if p.is_absolute() else p}")


if __name__ == "__main__":
    main()
