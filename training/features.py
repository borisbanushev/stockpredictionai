"""Feature engineering for OUST, following the methodology in readme.md:

* Technical indicators — 7/21-day MA, EMA 12/26, MACD, Bollinger bands,
  momentum, log momentum (section "Technical indicators").
* Fourier transforms with 3/6/9 components to expose long/short-term trend
  approximations (section "Fourier transforms for trend analysis").
* ARIMA one-step forecasts as a feature (section "ARIMA as a feature"),
  computed walk-forward so no future information leaks into a row.
"""

from __future__ import annotations

import warnings

import numpy as np
import pandas as pd


def technical_indicators(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    close = out["Close"]

    out["ma7"] = close.rolling(7).mean()
    out["ma21"] = close.rolling(21).mean()

    out["ema12"] = close.ewm(span=12, adjust=False).mean()
    out["ema26"] = close.ewm(span=26, adjust=False).mean()
    out["macd"] = out["ema12"] - out["ema26"]

    std20 = close.rolling(20).std()
    sma20 = close.rolling(20).mean()
    out["bb_upper"] = sma20 + 2 * std20
    out["bb_lower"] = sma20 - 2 * std20

    out["momentum"] = close.diff(10)
    out["log_momentum"] = np.log(close).diff(10)

    out["log_ret"] = np.log(close).diff()
    out["volatility21"] = out["log_ret"].rolling(21).std()

    return out


def fourier_features(df: pd.DataFrame, components=(3, 6, 9)) -> pd.DataFrame:
    """Low-pass Fourier reconstructions of the close price.

    The readme computes the FFT over the full series; done naively that leaks
    future data into past rows. We therefore compute the reconstruction
    causally: row t uses the FFT of prices up to and including t only.
    """
    out = df.copy()
    close = df["Close"].to_numpy()
    n = len(close)
    warmup = 63
    recs = {k: np.full(n, np.nan) for k in components}
    for t in range(warmup, n):
        fft = np.fft.fft(close[: t + 1])
        for k in components:
            filt = fft.copy()
            filt[k:-k] = 0
            recs[k][t] = np.fft.ifft(filt).real[t]
    for k in components:
        out[f"fourier_{k}"] = recs[k]
    return out


def arima_feature(df: pd.DataFrame, order=(5, 1, 0), refit_every: int = 21,
                  min_history: int = 252) -> pd.DataFrame:
    """Walk-forward one-step-ahead ARIMA forecast of log close."""
    from statsmodels.tsa.arima.model import ARIMA

    out = df.copy()
    log_close = np.log(df["Close"].to_numpy())
    n = len(log_close)
    preds = np.full(n, np.nan)

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        res = None
        for t in range(min_history, n):
            if res is None or (t - min_history) % refit_every == 0:
                res = ARIMA(log_close[:t], order=order).fit()
            else:
                res = res.append(log_close[t - 1:t], refit=False)
            preds[t] = res.forecast(1)[0]

    out["arima_logclose"] = preds
    return out


def build_features(df: pd.DataFrame, use_arima: bool = True) -> pd.DataFrame:
    out = technical_indicators(df)
    out = fourier_features(out)
    if use_arima:
        out = arima_feature(out)
    out = out.dropna()
    return out


FEATURE_COLS_EXCLUDE = {"Open", "High", "Low"}  # keep Close, Volume + engineered


def feature_matrix(df: pd.DataFrame) -> tuple[np.ndarray, list[str]]:
    cols = [c for c in df.columns if c not in FEATURE_COLS_EXCLUDE]
    return df[cols].to_numpy(dtype=np.float32), cols
