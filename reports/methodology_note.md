# Regime detection on US equities — methodology note

*Internal research note, 11 June 2026. This is a methodology demonstration on
public index data. It is not investment advice and not a production risk model.*

## Summary

The system: a point-in-time feature pipeline, Gaussian and Student-t hidden
Markov models backtested walk-forward with monthly refits, an equal-weight
probability pool, and regime-conditional risk analytics. On
out-of-sample (OOS) ensemble labels, unconditional 95% VaR is 1.86% per day;
conditional on the current regime distribution it is 2.32%; in the crisis
regime it is 3.04% — a factor of 1.6.[^1] Crisis-detection quality depends
more on threshold calibration than on model choice: at a matched 10%
false-alarm budget the calibrated Gaussian detects the five calendar crises
with a 20.8 business-day (bd) mean lag versus 31.8+ for every pooling
rule.[^2] Recommendation: pooled probabilities for risk weighting; calibrated
per-model thresholds (max-rule, or Gaussian-only under a strict budget) for
alerting.

## Data and features

Inputs — SPX and VIX (Yahoo), 2s10s slope and a credit spread (FRED) — align
to business days with forward-fill capped at 5 days; the panel spans
2003-01-03 to 2026-06-10 (6,114 days).[^3] FRED serves only the trailing
~3 years of ICE BofA IG OAS (BAMLC0A0CM); the credit input is therefore
BAA10Y (Moody's Baa minus 10y Treasury). Over the 746-day overlap the
proxy's 21-bd changes correlate 0.856 with the OAS (levels only 0.541) —
acceptable since features are z-scored and the models react to co-movement,
not level.[^4] Thirteen features — return statistics, realized vol,
vol-of-vol, recursive one-step GARCH(1,1) vol (270 expanding-window refits),
VIX level/change, slope and credit levels/changes, equity-bond correlation —
are strictly point-in-time, z-scored on expanding windows with a 252-day
burn-in: 5,604 usable rows from 2004-12-17.[^5] A truncation audit (recompute on data cut at *t*; require
identical values at *t*) passes for all 13 features and fails a deliberately
leaky full-sample z-score control.[^6]

## Models

The baseline is a 3-state full-covariance Gaussian HMM (10 EM restarts;
states relabeled by ascending emission volatility inside fit). The Student-t
HMM is a custom EM in the normal/inverse-gamma representation with per-state
degrees of freedom solved from the digamma equation; on simulation with
known parameters (ν = 4/8/30, 0.97-sticky transitions) it recovers
ν̂ = 3.9/9.5/23.2 with transition diagonals within 0.004 of truth.[^7]
Fitted ν = [9.0, 6.0, 5.8]: every regime is fat-tailed, including the calm
one — Gaussian emissions misprice tails everywhere, not only in crises.[^8]
The linear pool averages the two models' filtered probabilities per date;
the state-alignment check passes (diagonal correlations 0.436/0.256/0.499
dominate all off-diagonals).[^9]

## Evaluation design

All conditional statistics use walk-forward OOS labels: 222 monthly refits on
trailing 3-year windows, training data strictly pre-refit (asserted),
filtered — never smoothed — probabilities between refits; both
models converged at every refit, covering 2008-01-01 to 2026-06-10
(4,812 days).[^10] Fixed-threshold comparisons are confounded: filtered
probabilities saturate near 0/1 (17.5%/17.7% of non-stress days above 0.99
for Gaussian/t; 9.6% pooled), so a fixed 0.5 threshold puts each model at a
different false-alarm rate.[^2] Comparisons therefore use thresholds
calibrated to a matched 10% false-alarm budget against a volatility ground
truth: stress = forward 21-bd realized vol in the top decile (480 of 4,791
evaluable days). Both the vol truth and the calendar windows (GFC, 2011,
2015, COVID, 2022) are reported: coincidence with realized stress vs onset
timing.

## Findings

The t-model wins fit decisively — log-likelihood −63,283 vs −64,424 for three
extra parameters; BIC 129,355 vs 131,610 — and produces far more persistent
in-sample regimes (median dwell 249/217/31.5 days vs 37/19.5/26).[^8] It is
slow on slow-burn stress: at its calibrated threshold it needed 64 bd on the
2022 inflation shock and failed to fire within 90 bd on 2011. Pooling at a
fixed 0.5 threshold inherited that conservatism — a calibration artifact, not
a model property. At the matched 10% budget the calibrated Gaussian beats
every pooling rule: 20.8 bd mean lag vs 31.8 (linear pool), 32.0 (log pool),
36.2 (t).[^2] The ensemble still wins the GFC onset (4 bd vs 9) and, since averaging
de-saturates probabilities, offers the only tunable lag/false-alarm curve. The max-rule (alarm if either model crosses its
calibrated threshold) recovers Gaussian-level lag, 20.4 bd, only at 16.0%
false alarms — outside budget. 2011 is a feature-set blind spot: no model or
pool labeled a single OOS day of the window crisis; in-sample full fits do no
better (0%).[^11] The learned crisis state requires cross-asset
confirmation — credit and vol features jointly elevated against a trailing
window that still contained 2008 — which 2011's equity-vol spike lacked.

## Limitations

All results condition on a single asset (SPX). Five crisis episodes are five
observations; lag statistics are case studies, not estimates. The
Gaussian alert operates at a near-saturated threshold (≈ 1.0), hinging on a
strict inequality at the top of the unit interval; the obvious
persistence-rule mitigation is untested. The calendar false-alarm proxy counts
real stress it omits — Q4-2018, August 2024 — as false alarms, overstating
them. Walk-forward refits use fewer EM restarts
than headline fits (3–4 vs 10), accepted for runtime. The credit-proxy
validation window (2023–2026) contains no crisis. No transaction-cost,
implementation-lag, or capacity analysis exists; the alert layer's economic
value is unmeasured.

## Extensions

MS-GARCH (Haas parallel-recursion form) is the natural third detector:
within-regime volatility clustering, aimed at the slow-burn gap.
Persistence-rule alerting addresses the saturated-threshold fragility.
Broadening features across assets (rates vol, FX stress, sovereign spreads)
targets the 2011-type blind spot — a feature problem, not a model problem.

## Results tables

**Table 1 — detection lag (bd) at thresholds calibrated to a 10% false-alarm
budget, full OOS span 2008–2026. "90, capped" = the model failed to fire
within 90 bd.**[^2]

| rule | threshold | FA % | GFC | US downgrade | China deval | COVID | Inflation shock | mean lag (bd) | capped |
|---|---|---|---|---|---|---|---|---|---|
| Gaussian | 1.0000 | 10.00 | 9 | 71 | 4 | 2 | 18 | 20.8 | 0 |
| Student-t | 1.0000 | 10.00 | 22 | 90 | 5 | 0 | 64 | 36.2 | 1 |
| Ensemble (linear) | 0.9315 | 10.00 | 4 | 90 | 4 | 0 | 61 | 31.8 | 1 |
| Log-opinion pool | 1.0000 | 10.00 | 5 | 90 | 4 | 0 | 61 | 32.0 | 1 |
| Max-rule (G or t) | 1.0000\|1.0000 | 16.01 | 9 | 71 | 4 | 0 | 18 | 20.4 | 0 |

**Table 2 — regime-conditional VaR/CVaR on OOS ensemble labels (positive %
daily loss, historical method), 2008–2026.**[^1]

| state | var_95_pct | cvar_95_pct | var_99_pct | cvar_99_pct | n_days | low_confidence |
|---|---|---|---|---|---|---|
| 0 | 1.470211 | 2.316285 | 2.855068 | 3.751551 | 2099 | False |
| 1 | 1.658124 | 2.498112 | 2.954735 | 3.769972 | 1687 | False |
| 2 | 3.044655 | 4.959721 | 6.098374 | 8.394566 | 1026 | False |
| unconditional | 1.864189 | 3.122909 | 3.625941 | 5.460342 | 4812 | False |

[^1]: `scripts/compare_ensemble.py` (VaR table and headline sentence).
[^2]: `scripts/evaluate_operating_points.py`; figures `reports/figures/operating_curves.png`, `reports/figures/detection_lags.png`.
[^3]: `scripts/check_data.py`.
[^4]: `scripts/check_credit_proxy.py`.
[^5]: `scripts/check_features.py`.
[^6]: `tests/test_no_lookahead.py` (pytest).
[^7]: `tests/test_student_t_recovery.py` (pytest, printed recovery report).
[^8]: `scripts/compare_models.py`.
[^9]: `scripts/compare_ensemble.py` (alignment section).
[^10]: `scripts/check_validation.py`; `scripts/run_t_fullspan.py`.
[^11]: `scripts/compare_ensemble.py` (crisis table); `scripts/check_validation.py` (OOS vs in-sample).
