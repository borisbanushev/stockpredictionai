# OUST model training

Runnable adaptation of this repository's methodology (see the root
`readme.md`, originally written for Goldman Sachs) to **Ouster, Inc.
(NYSE: OUST)**, implemented in PyTorch.

## What it does

1. **Data** (`data.py`) — daily OHLCV for OUST from its first NYSE session
   (2021-03-12). Sources tried in order: local cache
   (`training/data/OUST.csv`) → yfinance → Stooq → a clearly-flagged
   synthetic fallback (Brownian-bridge series through OUST's public price
   milestones, incl. the 1-for-10 reverse split of 2023-04-20) so the
   pipeline still runs in sandboxes without market-data access.
2. **Features** (`features.py`) — the readme's feature set: 7/21-day MA,
   EMA-12/26, MACD, Bollinger bands, momentum, log returns, 21-day
   volatility; causal Fourier trend components (3/6/9 harmonics);
   walk-forward one-step ARIMA(5,1,0) forecasts. All computed without
   look-ahead leakage.
3. **Feature importance** — XGBoost regression on next-day close
   (train split only), saved as a plot + in `metrics.json`.
4. **Model** (`model.py`) — LSTM generator (GELU head) trained with MSE on a
   chronological 70/30 split, then optional adversarial fine-tuning against
   a 1D-CNN discriminator (the readme's GAN setup). The GAN result is kept
   only if it improves test MSE.
5. **Artifacts** (`training/artifacts/`) — `oust_lstm.pt` checkpoint,
   `metrics.json` (RMSE/MAE/MAPE/directional accuracy vs a naive
   last-value baseline), `predictions.png`, `loss_curves.png`,
   `feature_importance.png`.

## Usage

```bash
pip install -r training/requirements.txt
python training/train.py               # full pipeline (LSTM + GAN)
python training/train.py --no-gan      # supervised LSTM only
python training/train.py --no-arima    # skip the slow ARIMA feature
```

To train on real data in an offline environment, place a daily OHLCV CSV
(columns `Date,Open,High,Low,Close,Volume`) at `training/data/OUST.csv`.
Check `data_source` in `training/artifacts/metrics.json` to see what the
committed artifacts were trained on.

## Disclaimer

Same as the root readme: research/educational purposes only — not
investment advice.
