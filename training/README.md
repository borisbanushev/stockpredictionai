# Stock model training

Runnable adaptation of this repository's methodology (see the root
`readme.md`, originally written for Goldman Sachs) implemented in PyTorch.
It trains on **any ticker** — the default is **Ouster, Inc. (NYSE: OUST)**,
but nothing is hardcoded to a symbol; pass `--ticker` to train on another.

## What it does

1. **Data** (`data.py`) — daily OHLCV for the chosen `--ticker`. Sources
   tried in order: local cache (`training/data/<TICKER>.csv`) → yfinance →
   Stooq → a clearly-flagged synthetic fallback so the pipeline still runs in
   sandboxes without market-data access. For tickers with calibration anchors
   (OUST ships with them, reflecting its 1-for-10 reverse split of
   2023-04-20) the fallback is a Brownian bridge through those milestones;
   any other ticker gets a generic geometric-Brownian series.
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
5. **Artifacts** (`training/artifacts/<TICKER>/`) — `<ticker>_lstm.pt`
   checkpoint, `metrics.json` (RMSE/MAE/MAPE/directional accuracy vs a naive
   last-value baseline), `predictions.png`, `loss_curves.png`,
   `feature_importance.png`.

## Usage

```bash
pip install -r training/requirements.txt
python training/train.py                       # OUST (default), LSTM + GAN
python training/train.py --ticker NVDA         # any other symbol
python training/train.py --ticker AAPL --start 2015-01-01
python training/train.py --no-gan              # supervised LSTM only
python training/train.py --no-arima            # skip the slow ARIMA feature
```

Key flags: `--ticker`, `--start`, `--epochs`, `--gan-epochs`, `--window`,
`--hidden`, `--lr`, `--batch`, `--target {return,price}`, `--no-gan`,
`--no-arima`, `--seed`.

To train on real data in an offline environment, place a daily OHLCV CSV
(columns `Date,Open,High,Low,Close,Volume`) at `training/data/<TICKER>.csv`.
Check `data_source` in `training/artifacts/<TICKER>/metrics.json` to see what
a run was trained on (`yfinance`/`stooq`/`cache` = real, `synthetic` = fallback).

## Disclaimer

Same as the root readme: research/educational purposes only — not
investment advice.
