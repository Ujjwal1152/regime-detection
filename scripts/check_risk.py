"""Regime-conditional risk report on walk-forward OOS labels.

Prints per-regime return distributions, VaR/CVaR vs unconditional,
expected durations, today's blended forward VaR, and the headline
sentence. Sanity assertions: CVaR >= VaR everywhere, crisis VaR > calm
VaR, blended VaR within the regime VaR range.
"""

import logging
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

from regime_detection.risk.analytics import (  # noqa: E402
    blended_forward_var,
    defensive_tilt_signal,
    expected_regime_durations,
    regime_conditional_var,
    regime_return_distributions,
)
from regime_detection.validation.backtest import calibrate_thresholds  # noqa: E402


def empirical_transmat(states: np.ndarray, n_states: int) -> np.ndarray:
    """Row-normalized transition counts from the OOS state sequence."""
    counts = np.zeros((n_states, n_states))
    np.add.at(counts, (states[:-1], states[1:]), 1)
    return counts / counts.sum(axis=1, keepdims=True)


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    config = yaml.safe_load((REPO_ROOT / "config" / "config.yaml").read_text())
    rcfg = config["risk"]
    n = config["model"]["n_states"]
    crisis = n - 1

    oos = pd.read_parquet(REPO_ROOT / "data" / "processed" / "oos_results.parquet")
    ret = (
        pd.read_parquet(REPO_ROOT / "data" / "processed" / "raw_panel.parquet")["ret"]
        .reindex(oos.index)
    )
    assert not ret.isna().any(), "OOS dates missing from raw panel returns"
    states = oos["state"].to_numpy()

    print(f"OOS sample: {oos.index.min().date()} -> {oos.index.max().date()} ({len(oos)} days)")
    print("All statistics below use walk-forward OUT-OF-SAMPLE labels.\n")

    print("(1) Per-regime daily return distributions (mean x252, vol xsqrt(252), %):")
    dist = regime_return_distributions(ret, states)
    print(dist.round(2).to_string())

    print("\n(2) Per-regime VaR/CVaR (positive % daily loss, historical method):")
    var_table = regime_conditional_var(
        ret, states, rcfg["var_levels"], min_obs=rcfg["min_regime_obs"], n_states=n
    )
    print(var_table.round(3).to_string())
    for lv in rcfg["var_levels"]:
        col = f"var_{round(lv * 100)}_pct"
        ratio = var_table.loc[crisis, col] / var_table.loc["unconditional", col]
        print(f"    crisis-regime {col} is {ratio:.1f}x the unconditional number")

    transmat = empirical_transmat(states, n)
    current = oos[[f"prob_{k}" for k in range(n)]].iloc[-1].to_numpy()
    blended = blended_forward_var(transmat, current, var_table, rcfg["horizon_days"])

    print("\n(3) Expected regime durations (from OOS-period empirical transition matrix):")
    print(expected_regime_durations(transmat).round(1).to_string())
    print(f"\n    Today's filtered probs: {np.round(current, 3).tolist()}"
          f" (as of {oos.index.max().date()})")
    print(f"    Blended forward VaR ({rcfg['horizon_days']}d horizon) vs unconditional:")
    print(blended.round(4).to_string())

    # ------------------------------------------------- defensive-tilt alert
    # Thresholds are calibrated on the common OOS span of both models
    # against a forward-vol stress ground truth -- never hardcoded.
    t_path = REPO_ROOT / "data" / "processed" / "oos_results_t_fullspan.parquet"
    if not t_path.exists():
        t_path = REPO_ROOT / "data" / "processed" / "oos_results_t.parquet"
    t_oos = pd.read_parquet(t_path)
    common = oos.index.intersection(t_oos.index)
    crisis_col = f"prob_{crisis}"
    oos_proba = {
        "gaussian": oos.loc[common, crisis_col].to_numpy(),
        "student_t": t_oos.loc[common, crisis_col].to_numpy(),
    }
    ret_all = pd.read_parquet(REPO_ROOT / "data" / "processed" / "raw_panel.parquet")["ret"]
    vol_w = config["features"]["vol_window"]
    fwd_vol = ret_all.rolling(vol_w).std().shift(-vol_w).reindex(common)
    valid = fwd_vol.notna().to_numpy()
    stress = (fwd_vol >= fwd_vol.dropna().quantile(rcfg["stress_vol_quantile"])).to_numpy()
    thresholds = calibrate_thresholds(
        {k: p[valid] for k, p in oos_proba.items()}, stress[valid], rcfg["fa_budget"]
    )

    today = {
        "gaussian": float(oos[crisis_col].iloc[-1]),
        "student_t": float(t_oos[crisis_col].iloc[-1]),
    }
    assert oos.index.max() == t_oos.index.max(), "model OOS frames end on different dates"
    tilt = defensive_tilt_signal(
        today, thresholds, mode=rcfg["alert_mode"], model=rcfg["alert_model"]
    )

    print("\n(4) Defensive-tilt alert configuration:")
    print(f"    mode={rcfg['alert_mode']!r}"
          + (f" (model={rcfg['alert_model']!r})" if rcfg["alert_mode"] == "single" else "")
          + f", thresholds calibrated to a {100 * rcfg['fa_budget']:.0f}% false-alarm "
          f"budget on {int(valid.sum())} common OOS days "
          f"(stress = top {100 * (1 - rcfg['stress_vol_quantile']):.0f}% forward {vol_w}-bd vol)")
    for name in oos_proba:
        marker = "ABOVE" if today[name] > thresholds[name] else "below"
        print(f"    {name:10s}: today's crisis prob {today[name]:.4f} is {marker} "
              f"its calibrated threshold {thresholds[name]:.4f}")
    print(f"    => defensive-tilt signal: {tilt}")

    # ---------------------------------------------------------- assertions
    for lv in rcfg["var_levels"]:
        v, c = f"var_{round(lv * 100)}_pct", f"cvar_{round(lv * 100)}_pct"
        assert (var_table[c] >= var_table[v]).all(), f"CVaR < VaR at {lv}"
        assert var_table.loc[crisis, v] > var_table.loc[0, v], f"crisis VaR <= calm VaR at {lv}"
        lo, hi = var_table.loc[range(n), v].min(), var_table.loc[range(n), v].max()
        b = blended[f"blended_{v}"]
        assert lo <= b <= hi, f"blended {v} ({b:.3f}) outside regime range [{lo:.3f}, {hi:.3f}]"
    print("\nAll sanity assertions passed (CVaR>=VaR, crisis>calm, blended in range).")

    # ------------------------------------------------------------ headline
    v95 = "var_95_pct"
    x = var_table.loc["unconditional", v95]
    y = blended[f"blended_{v95}"]
    z = var_table.loc[crisis, v95]
    print(
        f"\nHEADLINE: Unconditional 95% VaR is {x:.2f}%; conditional on the "
        f"current regime distribution it is {y:.2f}%; in the crisis regime "
        f"it is {z:.2f}% -- a factor of {z / x:.1f} difference."
    )


if __name__ == "__main__":
    main()
