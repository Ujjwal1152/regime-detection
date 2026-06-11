"""Operating-point analysis: is the 0.5 crisis threshold a fair comparison?

Sweeps the crisis-probability threshold for Gaussian, Student-t, and the
linear ensemble on their common OOS span, computing false-alarm rate
against a volatility ground truth (top-decile forward 21-bd realized
vol) and mean detection lag over the calendar crises. Then compares all
rules at a MATCHED 10% false-alarm budget, plus two alternative pools:
a log-opinion pool and a max-rule alert.

Common OOS span is the t-model's 2018-2026 subset, so only COVID and
the 2022 inflation shock of the five calendar crises are observable.

This script only measures -- RegimeEnsemble is not changed here; the
output decides whether and how to change it.
"""

import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

from regime_detection.validation.backtest import (  # noqa: E402
    CRISIS_WINDOWS,
    calibrate_thresholds,
)

FA_TARGET = 0.10
LAG_CAP_BD = 90
THRESHOLDS = np.round(np.arange(0.10, 0.901, 0.05), 2)
VOL_WINDOW_BD = 21
STRESS_QUANTILE = 0.90
PLOT_PATH = REPO_ROOT / "reports" / "operating_points.png"


def detection_lags(alarm: np.ndarray, index: pd.DatetimeIndex) -> tuple[dict, int]:
    """First alarm within LAG_CAP_BD business days of each crisis start.

    Crises outside the sample are skipped; uncrossed ones are capped at
    LAG_CAP_BD and counted separately.
    """
    lags, capped = {}, 0
    for name, (start, end) in CRISIS_WINDOWS.items():
        pos = index.searchsorted(pd.Timestamp(start))
        if pos >= len(index) or index[pos] > pd.Timestamp(end):
            continue  # crisis has no OOS coverage in this sample
        hits = np.flatnonzero(alarm[pos: pos + LAG_CAP_BD])
        if len(hits):
            lags[name] = int(hits[0])
        else:
            lags[name] = LAG_CAP_BD
            capped += 1
    return lags, capped


def false_alarm_rate(alarm: np.ndarray, stress: np.ndarray, valid: np.ndarray) -> float:
    quiet = valid & ~stress
    return alarm[quiet].mean()


def main() -> None:
    processed = REPO_ROOT / "data" / "processed"
    g = pd.read_parquet(processed / "oos_results.parquet")
    t_path = processed / "oos_results_t_fullspan.parquet"
    if not t_path.exists():
        t_path = processed / "oos_results_t.parquet"
    t = pd.read_parquet(t_path)
    print(f"Student-t OOS source: {t_path.name}")
    idx = g.index.intersection(t.index)
    n = len([c for c in g.columns if c.startswith("prob_")])
    crisis_col = f"prob_{n - 1}"

    gp_all = g.loc[idx, [f"prob_{k}" for k in range(n)]].to_numpy()
    tp_all = t.loc[idx, [f"prob_{k}" for k in range(n)]].to_numpy()
    lin_all = (gp_all + tp_all) / 2.0
    lin_all /= lin_all.sum(axis=1, keepdims=True)
    logp = np.sqrt(np.clip(gp_all, 1e-12, None) * np.clip(tp_all, 1e-12, None))
    logp /= logp.sum(axis=1, keepdims=True)

    probs = {
        "Gaussian": gp_all[:, -1],
        "Student-t": tp_all[:, -1],
        "Ensemble (linear)": lin_all[:, -1],
    }
    log_pool = logp[:, -1]

    # Ground truth: top-decile *forward* 21-bd realized vol on this sample.
    ret = pd.read_parquet(processed / "raw_panel.parquet")["ret"]
    fwd_vol = ret.rolling(VOL_WINDOW_BD).std().shift(-VOL_WINDOW_BD).reindex(idx)
    valid = fwd_vol.notna().to_numpy()
    stress = (fwd_vol >= fwd_vol.dropna().quantile(STRESS_QUANTILE)).to_numpy() & valid
    observable = [
        name for name, (s, e) in CRISIS_WINDOWS.items()
        if idx.searchsorted(pd.Timestamp(s)) < len(idx)
        and idx[idx.searchsorted(pd.Timestamp(s))] <= pd.Timestamp(e)
    ]
    print(f"Common OOS span: {idx.min().date()} -> {idx.max().date()} ({len(idx)} days)")
    print(f"Stress ground truth: forward {VOL_WINDOW_BD}-bd vol top decile "
          f"({int(stress.sum())} stress days of {int(valid.sum())} evaluable)")
    print(f"Observable calendar crises in this span: {observable} "
          f"(the other {len(CRISIS_WINDOWS) - len(observable)} predate the t-model subset)\n")

    # ------------------------------------------------------------- sweep
    fig, ax = plt.subplots(figsize=(9, 6))
    for name, p in probs.items():
        fas, mean_lags = [], []
        for th in THRESHOLDS:
            alarm = p > th
            lags, _ = detection_lags(alarm, idx)
            fas.append(100 * false_alarm_rate(alarm, stress, valid))
            mean_lags.append(np.mean(list(lags.values())))
        line, = ax.plot(fas, mean_lags, marker=".", label=name)
        i05 = int(np.flatnonzero(THRESHOLDS == 0.5)[0])
        ax.scatter([fas[i05]], [mean_lags[i05]], s=130, marker="*",
                   color=line.get_color(), zorder=5)
        ax.annotate("0.5", (fas[i05], mean_lags[i05]), textcoords="offset points",
                    xytext=(6, 6), color=line.get_color())
    ax.set_xlabel("false-alarm rate vs forward-vol stress (%)")
    ax.set_ylabel(f"mean detection lag (bd, capped at {LAG_CAP_BD})")
    ax.set_title(
        f"Crisis-alert operating points ({idx.min().year}-{idx.max().year} OOS); "
        "stars = fixed 0.5 threshold"
    )
    ax.legend()
    ax.grid(alpha=0.3)
    PLOT_PATH.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(PLOT_PATH, dpi=150, bbox_inches="tight")
    print(f"Saved lag-vs-false-alarm curves to {PLOT_PATH.relative_to(REPO_ROOT)}\n")

    # ------------------------------------- matched 10% false-alarm budget
    def calibrate(p: np.ndarray) -> float:
        """Exact threshold giving FA_TARGET on non-stress evaluable days."""
        return calibrate_thresholds({"_": p[valid]}, stress[valid], FA_TARGET)["_"]

    rows = []

    def evaluate(name: str, alarm: np.ndarray, threshold_desc: str) -> dict:
        lags, capped = detection_lags(alarm, idx)
        row = {
            "rule": name,
            "threshold": threshold_desc,
            "fa_pct": 100 * false_alarm_rate(alarm, stress, valid),
            **{f"lag_{c}": lags.get(c, np.nan) for c in observable},
            "mean_lag_bd": np.mean(list(lags.values())),
            "capped": capped,
        }
        rows.append(row)
        return row

    calibrated = {name: calibrate(p) for name, p in probs.items()}
    for name, p in probs.items():
        evaluate(name, p > calibrated[name], f"{calibrated[name]:.4f}")

    th_log = calibrate(log_pool)
    log_row = evaluate("Log-opinion pool", log_pool > th_log, f"{th_log:.4f}")

    th_g, th_t = calibrated["Gaussian"], calibrated["Student-t"]
    max_alarm = (probs["Gaussian"] > th_g) | (probs["Student-t"] > th_t)
    max_row = evaluate("Max-rule (G or t)", max_alarm, f"{th_g:.4f}|{th_t:.4f}")

    table = pd.DataFrame(rows).set_index("rule").round(2)
    print(f"Matched operating points (threshold calibrated to {100 * FA_TARGET:.0f}% "
          "false-alarm rate; max-rule reuses the components' calibrated thresholds):")
    print(table.to_string())

    quiet = valid & ~stress
    saturation = {name: 100 * (p[quiet] > 0.99).mean() for name, p in probs.items()}
    print("\nNote -- probability saturation: % of non-stress days with crisis prob > 0.99: "
          + ", ".join(f"{k} {v:.1f}%" for k, v in saturation.items())
          + ". Filtered HMM probabilities are near 0/1 most days, which is why the "
          "calibrated thresholds sit at the top of the unit interval.")

    # -------------------------------------------------------- conclusion
    lin_row = next(r for r in rows if r["rule"] == "Ensemble (linear)")
    g_row = next(r for r in rows if r["rule"] == "Gaussian")
    pool_rows = [lin_row, log_row, max_row]
    budget = 100 * FA_TARGET + 0.5
    in_budget = [r for r in pool_rows if r["fa_pct"] <= budget]
    winner = min(in_budget or pool_rows, key=lambda r: (r["mean_lag_bd"], r["fa_pct"]))

    s1 = (
        f"CONCLUSION: At a matched {100 * FA_TARGET:.0f}% false-alarm budget the "
        f"best combination rule is the {winner['rule']} at "
        f"{winner['mean_lag_bd']:.0f} bd mean lag"
    )
    over_budget = [r for r in pool_rows if r["fa_pct"] > budget]
    if over_budget:
        s1 += "".join(
            f" (the {r['rule']} reaches {r['mean_lag_bd']:.0f} bd but breaks the "
            f"budget at {r['fa_pct']:.1f}% FA)" for r in over_budget
        )
    if g_row["mean_lag_bd"] < winner["mean_lag_bd"]:
        s1 += (
            f", yet the single Gaussian at its own calibrated threshold beats every "
            f"pool at {g_row['mean_lag_bd']:.0f} bd"
        )
    print("\n" + s1 + ".")

    if g_row["mean_lag_bd"] < winner["mean_lag_bd"] or winner["rule"] != "Ensemble (linear)":
        print(
            "Equal-weight linear pooling should stay for probability estimates and "
            "risk weighting, but the production crisis ALERT should not key off the "
            "pooled probability: use the max-rule's per-model calibrated thresholds "
            f"if ~{max_row['fa_pct']:.0f}% false alarms are tolerable, otherwise "
            "alert on the Gaussian component at its calibrated threshold."
        )
    else:
        print(
            "Equal-weight linear pooling can stay in the production path: no "
            "alternative rule beats it at this false-alarm budget."
        )


if __name__ == "__main__":
    main()
