"""Data acquisition for OUST (Ouster, Inc. — NYSE: OUST).

Tries real market data sources in order:
  1. Local cache            training/data/OUST.csv
  2. yfinance               (Yahoo Finance API)
  3. Stooq                  (free CSV endpoint, no key required)
  4. Synthetic fallback     GBM series calibrated to OUST's public price
                            milestones — used ONLY so the pipeline can be
                            exercised end-to-end in sandboxes with no market
                            data access. Clearly flagged in all artifacts.

OUST reference milestones used for the synthetic calibration (split-adjusted,
i.e. pre-2023 prices multiplied by 10 to reflect the 1-for-10 reverse split
effective 2023-04-20):
  2021-03-12  ~$115   first NYSE session after the Colonnade SPAC merger
  2022-12-30  ~$8.5   post-selloff low range
  2023-04-21  ~$5.5   around reverse-split effectiveness
  2024-12-31  ~$10.5
  2026-06-29  ~$54.07 (up ~129% YTD at that point)
"""

from __future__ import annotations

import io
import os
from datetime import date

import numpy as np
import pandas as pd

TICKER = "OUST"
START = "2021-03-12"          # first NYSE session as OUST
CACHE = os.path.join(os.path.dirname(__file__), "data", f"{TICKER}.csv")

# (date, split-adjusted close) anchors for the synthetic fallback
_ANCHORS = [
    ("2021-03-12", 115.0),
    ("2021-11-15", 78.0),
    ("2022-06-30", 15.0),
    ("2022-12-30", 8.5),
    ("2023-04-21", 5.5),
    ("2023-12-29", 9.0),
    ("2024-08-05", 7.0),
    ("2024-12-31", 10.5),
    ("2025-06-30", 16.0),
    ("2025-12-31", 24.0),
    ("2026-06-29", 54.07),
]


def _standardize(df: pd.DataFrame) -> pd.DataFrame:
    df = df.rename(columns=str.title)
    df.index = pd.to_datetime(df.index)
    df = df[["Open", "High", "Low", "Close", "Volume"]].astype(float)
    return df.sort_index().dropna()


def _from_cache() -> pd.DataFrame | None:
    if os.path.exists(CACHE):
        df = pd.read_csv(CACHE, index_col=0, parse_dates=True)
        # Never treat a cached synthetic file as real data.
        if df.attrs.get("synthetic") or "synthetic" in open(CACHE).readline().lower():
            return None
        return _standardize(df)
    return None


def _from_yfinance() -> pd.DataFrame | None:
    try:
        import yfinance as yf

        df = yf.download(TICKER, start=START, progress=False, auto_adjust=True)
        if df is None or len(df) < 100:
            return None
        if isinstance(df.columns, pd.MultiIndex):
            df.columns = df.columns.get_level_values(0)
        return _standardize(df)
    except Exception:
        return None


def _from_stooq() -> pd.DataFrame | None:
    try:
        import urllib.request

        url = f"https://stooq.com/q/d/l/?s={TICKER.lower()}.us&i=d"
        raw = urllib.request.urlopen(url, timeout=30).read().decode()
        df = pd.read_csv(io.StringIO(raw), index_col="Date", parse_dates=True)
        if len(df) < 100:
            return None
        return _standardize(df)
    except Exception:
        return None


def _synthetic(seed: int = 42) -> pd.DataFrame:
    """Geometric-Brownian series interpolated through OUST's real milestones.

    NOT market data. Exists so the pipeline can run where network policy
    blocks financial APIs.
    """
    rng = np.random.default_rng(seed)
    anchors = [(pd.Timestamp(d), p) for d, p in _ANCHORS]
    days = pd.bdate_range(anchors[0][0], anchors[-1][0])

    log_close = np.empty(len(days))
    vol = 0.045  # ~4.5% daily vol, typical for OUST
    for i, (t0, p0) in enumerate(anchors[:-1]):
        t1, p1 = anchors[i + 1]
        seg = (days >= t0) & (days <= t1)
        n = int(seg.sum())
        if n < 2:
            continue
        # Brownian bridge in log space between the two anchors
        steps = rng.normal(0.0, vol, n - 1).cumsum()
        bridge = np.concatenate([[0.0], steps - np.linspace(0, steps[-1], n - 1)])
        trend = np.linspace(np.log(p0), np.log(p1), n)
        log_close[np.flatnonzero(seg)] = trend + bridge

    close = np.exp(log_close)
    intraday = np.abs(rng.normal(0.0, vol / 2, len(days)))
    open_ = close * np.exp(rng.normal(0.0, vol / 2, len(days)))
    high = np.maximum(open_, close) * (1 + intraday)
    low = np.minimum(open_, close) * (1 - intraday)
    volume = rng.lognormal(mean=13.5, sigma=0.6, size=len(days)).round()

    df = pd.DataFrame(
        {"Open": open_, "High": high, "Low": low, "Close": close, "Volume": volume},
        index=days,
    )
    df.attrs["synthetic"] = True
    return df


def load_oust(allow_synthetic: bool = True) -> tuple[pd.DataFrame, str]:
    """Return (daily OHLCV dataframe, source_name)."""
    df = _from_cache()
    if df is not None:
        return df, "cache"
    for name, fn in (("yfinance", _from_yfinance), ("stooq", _from_stooq)):
        df = fn()
        if df is not None:
            os.makedirs(os.path.dirname(CACHE), exist_ok=True)
            df.to_csv(CACHE)
            return df, name
    if not allow_synthetic:
        raise RuntimeError(
            "No market data source reachable and synthetic fallback disabled. "
            "Place a daily OHLCV csv at training/data/OUST.csv and re-run."
        )
    print(
        "\n" + "!" * 72 +
        "\n!! WARNING: no market data source reachable (network policy).      !!"
        "\n!! Training on a SYNTHETIC series calibrated to OUST milestones.   !!"
        "\n!! Re-run with network access (or drop a csv at training/data/     !!"
        "\n!! OUST.csv) to train on real data.                                 !!"
        "\n" + "!" * 72 + "\n"
    )
    return _synthetic(), "synthetic"


if __name__ == "__main__":
    df, source = load_oust()
    print(f"source={source} rows={len(df)} range={df.index[0].date()}..{df.index[-1].date()}")
    print(df.tail())
