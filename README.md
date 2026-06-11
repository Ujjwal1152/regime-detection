# Multivariate regime detection system

Markov-switching regime detection on US markets with regime-conditional
risk analytics (VaR/CVaR). **The primary document is the methodology
note: [`reports/methodology_note.md`](reports/methodology_note.md)** —
every number there traces to a script output. Figures live in
`reports/figures/`. Methodology demonstration on public index data; not
investment advice.

## Key findings

Out of sample (2008–2026, walk-forward with monthly refits), unconditional
95% VaR is 1.86% per day versus 3.04% conditional on the crisis regime — a
factor of 1.6. The Student-t HMM wins statistical fit decisively (BIC
129,355 vs 131,610; fitted ν of 5.8–9.0 means every regime is fat-tailed)
but is slow on slow-burn crises like 2022. Crisis detection depends more on
threshold calibration than model choice: at a matched 10% false-alarm budget
the calibrated Gaussian detects the five calendar crises with a 20.8
business-day mean lag versus 31.8+ for every pooling rule, and 2011 is a
feature-set blind spot for all models. Production recommendation: pooled
probabilities for risk weighting, calibrated per-model thresholds for
alerting.

## Models and inputs

Gaussian HMM (baseline), Student-t HMM (fat-tailed emissions, custom EM,
simulation-validated), equal-weight probability ensemble. Inputs: SPX
returns, VIX, 2s10s slope, BAA10Y credit spread (Yahoo + FRED; BAA10Y
substitutes for IG OAS, which FRED truncates — see the note). Validation:
walk-forward OOS backtest, automated look-ahead audit, dwell-time
diagnostics, crisis-episode scoring at calibrated thresholds.

## Reproduction

```bash
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt
cp .env.example .env    # add FRED_API_KEY (free at fred.stlouisfed.org)

python scripts/check_data.py                  # 1. raw panel (cached pulls)
python scripts/check_features.py              # 2. point-in-time features
python scripts/check_model.py                 # 3. full-sample Gaussian fit
python scripts/check_validation.py            # 4. Gaussian walk-forward (~6 min)
python scripts/run_t_fullspan.py              # 5. Student-t walk-forward (~15 min, parallel)
python scripts/compare_models.py              # 6. Gaussian vs Student-t
python scripts/compare_ensemble.py            # 7. ensemble + headline VaR
python scripts/evaluate_operating_points.py   # 8. calibrated alert analysis
python scripts/check_risk.py                  # 9. risk report + alert state
python scripts/make_figures.py                # 10. all six figures (seconds, parquets only)

pytest tests/    # leakage, recovery, and model contract tests
```

## Project layout

```
config/            YAML configuration (all tunables)
data/raw           cached API pulls
data/processed     aligned panel, features, OOS results (parquet)
src/regime_detection/
  data/loaders.py          ingestion (yfinance, FRED)
  features/engineering.py  point-in-time feature pipeline
  models/regime_models.py  Gaussian & Student-t HMMs, ensemble
  validation/backtest.py   walk-forward OOS, audits, calibration
  risk/analytics.py        regime-conditional VaR/CVaR, alerts
  viz/plots.py             report figures
scripts/           runnable checks and reports (see Reproduction)
tests/             leakage + model contract tests
reports/           methodology note and figures
```
