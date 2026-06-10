# Multivariate regime detection system

Markov-switching regime detection on US markets with regime-conditional
risk analytics (VaR/CVaR), built for asset & wealth management use.

## Models
- Gaussian HMM (baseline)
- Student-t HMM (fat-tailed emissions, custom EM)
- Markov-switching GARCH(1,1)
- Probability-averaging ensemble

## Inputs
SPX returns, VIX, 2s10s yield-curve slope, IG credit OAS (Yahoo + FRED).

## Validation
Walk-forward OOS backtest, dwell-time diagnostics, BIC/AIC state
selection, crisis-episode scoring, automated look-ahead audit.

## Quick start
```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
export FRED_API_KEY=...   # free key from fred.stlouisfed.org
python -m regime_detection.pipeline --config config/config.yaml
```

## Project layout
```
config/            YAML configuration (all tunables)
data/raw           cached API pulls
data/processed     aligned panel + feature matrix (parquet)
src/regime_detection/
  data/loaders.py          ingestion (yfinance, FRED)
  features/engineering.py  point-in-time feature pipeline
  models/regime_models.py  HMMs, switching GARCH, ensemble
  validation/backtest.py   walk-forward OOS + diagnostics
  risk/analytics.py        regime-conditional VaR/CVaR, alerts
  viz/plots.py             presentation figures
  pipeline.py              end-to-end orchestration
tests/             leakage + model contract tests
reports/           figures and methodology note
```
