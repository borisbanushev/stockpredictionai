"""Data acquisition for any stock ticker (default: OUST — Ouster, Inc.).

Nothing here is hardcoded to a single symbol: pass a ticker to `load_ticker`.

Sources are tried in order:
  1. Local cache            training/data/<TICKER>.csv
  2. yfinance               (Yahoo Finance API)
  3. Stooq                  (free CSV endpoint, no key required)
  4. Synthetic fallback     used ONLY so the pipeline can be exercised
                            end-to-end where network policy blocks financial
                            APIs. Clearly flagged in all artifacts. If the
                            ticker has calibration anchors below, the series is
                            shaped to its real milestones; otherwise a plain
                            geometric-Brownian series is generated.

Synthetic calibration anchors are OPTIONAL per-ticker hints (split-adjusted
closes) that only affect the offline fallback — real data always wins. OUST's
anchors reflect the 1-for-10 reverse split effective 2023-04-20 (pre-split
prices multiplied by 10).
"""

from __future__ import annotations

import io
import os

import numpy as np
import pandas as pd

DEFAULT_TICKER = "OUST"
DATA_DIR = os.path.join(os.path.dirname(__file__), "data")

# Optional offline-fallback calibration, keyed by ticker. Purely cosmetic:
# it shapes the synthetic series so the pipeline demo resembles reality when
# no data source is reachable. Add entries here or leave empty — unknown
# tickers get a generic synthetic series.
SYNTHETIC_ANCHORS: dict[str, dict] = {
    "OUST": {
        "start": "2020-10-09",  # history begins under the Colonnade SPAC (pre-merger)
        "anchors": [
            ("2020-10-09", 99.0),   # SPAC trading near $10 (x10 split-adjusted)
            ("2021-02-11", 120.0),  # merger-approval runup
            ("2021-03-12", 115.0),  # first session as OUST
            ("2021-11-15", 78.0),
            ("2022-06-30", 15.0),
            ("2022-12-30", 8.5),
            ("2023-04-21", 5.5),   # ~1-for-10 reverse split effectiveness
            ("2023-12-29", 9.0),
            ("2024-08-05", 7.0),
            ("2024-12-31", 10.5),
            ("2025-06-30", 16.0),
            ("2025-12-31", 24.0),
            ("2026-06-29", 54.07),
        ],
    },
}


def cache_path(ticker: str) -> str:
    return os.path.join(DATA_DIR, f"{ticker.upper()}.csv")


def _standardize(df: pd.DataFrame) -> pd.DataFrame:
    df = df.rename(columns=str.title)
    df.index = pd.to_datetime(df.index)
    df = df[["Open", "High", "Low", "Close", "Volume"]].astype(float)
    return df.sort_index().dropna()


def _from_cache(ticker: str) -> pd.DataFrame | None:
    path = cache_path(ticker)
    if not os.path.exists(path):
        return None
    # Never treat a previously-saved synthetic file as real data.
    with open(path) as fh:
        if "synthetic" in fh.readline().lower():
            return None
    return _standardize(pd.read_csv(path, index_col=0, parse_dates=True))


def _from_yfinance(ticker: str) -> pd.DataFrame | None:
    try:
        import yfinance as yf

        # period="max" = the source's entire history for the symbol
        df = yf.download(ticker, period="max", progress=False, auto_adjust=True)
        if df is None or len(df) < 100:
            return None
        if isinstance(df.columns, pd.MultiIndex):
            df.columns = df.columns.get_level_values(0)
        return _standardize(df)
    except Exception:
        return None


def _from_stooq(ticker: str) -> pd.DataFrame | None:
    try:
        import urllib.request

        url = f"https://stooq.com/q/d/l/?s={ticker.lower()}.us&i=d"
        raw = urllib.request.urlopen(url, timeout=30).read().decode()
        df = pd.read_csv(io.StringIO(raw), index_col="Date", parse_dates=True)
        if len(df) < 100:
            return None
        return _standardize(df)
    except Exception:
        return None


def _synthetic(ticker: str, start: str | None, seed: int = 42) -> pd.DataFrame:
    """Synthetic OHLCV series. NOT market data — offline fallback only.

    If the ticker has calibration anchors, the log-price is a Brownian bridge
    through them; otherwise it is a plain geometric-Brownian walk.
    """
    rng = np.random.default_rng(seed)
    vol = 0.045  # ~4.5% daily vol

    cfg = SYNTHETIC_ANCHORS.get(ticker.upper())
    if cfg:
        anchors = [(pd.Timestamp(d), p) for d, p in cfg["anchors"]]
        days = pd.bdate_range(anchors[0][0], anchors[-1][0])
        log_close = np.empty(len(days))
        for i, (t0, p0) in enumerate(anchors[:-1]):
            t1, p1 = anchors[i + 1]
            seg = (days >= t0) & (days <= t1)
            n = int(seg.sum())
            if n < 2:
                continue
            steps = rng.normal(0.0, vol, n - 1).cumsum()
            bridge = np.concatenate([[0.0], steps - np.linspace(0, steps[-1], n - 1)])
            trend = np.linspace(np.log(p0), np.log(p1), n)
            log_close[np.flatnonzero(seg)] = trend + bridge
    else:
        # generic GBM: ~3 years of business days ending at the last cache-free
        # "today", starting from `start` or a default lookback.
        begin = pd.Timestamp(start) if start else pd.Timestamp.today().normalize() - pd.Timedelta(days=365 * 3)
        days = pd.bdate_range(begin, pd.Timestamp.today().normalize())
        drift = 0.0003
        log_close = np.log(20.0) + (rng.normal(drift, vol, len(days))).cumsum()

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


def load_ticker(ticker: str = DEFAULT_TICKER, start: str | None = None,
                allow_synthetic: bool = True) -> tuple[pd.DataFrame, str]:
    """Return (daily OHLCV dataframe, source_name) for `ticker`.

    By default the source's FULL available history is downloaded (for OUST
    that reaches back to Oct 2020, when it traded as the Colonnade SPAC
    before the March 2021 merger). Pass `start` to truncate.
    """
    ticker = ticker.upper()

    def _slice(d: pd.DataFrame) -> pd.DataFrame:
        return d[d.index >= pd.Timestamp(start)] if start else d

    df = _from_cache(ticker)
    if df is not None:
        return _slice(df), "cache"

    for name, fn in (("yfinance", lambda: _from_yfinance(ticker)),
                     ("stooq", lambda: _from_stooq(ticker))):
        df = fn()
        if df is not None:
            # cache always holds the full history; --start only slices the
            # returned frame
            os.makedirs(DATA_DIR, exist_ok=True)
            df.to_csv(cache_path(ticker))
            return _slice(df), name

    if not allow_synthetic:
        raise RuntimeError(
            f"No market data source reachable for {ticker} and synthetic "
            f"fallback disabled. Place a daily OHLCV csv at "
            f"{cache_path(ticker)} and re-run."
        )
    print(
        "\n" + "!" * 72 +
        f"\n!! WARNING: no market data source reachable for {ticker:<10}          !!"
        "\n!! Network policy is blocking financial APIs. Training on a         !!"
        "\n!! SYNTHETIC series (NOT real market data). Re-run with network     !!"
        f"\n!! access, or drop a csv at {'training/data/' + ticker + '.csv':<40}!!"
        "\n" + "!" * 72 + "\n"
    )
    return _slice(_synthetic(ticker, start)), "synthetic"


if __name__ == "__main__":
    import argparse

    ap = argparse.ArgumentParser()
    ap.add_argument("--ticker", default=DEFAULT_TICKER)
    ap.add_argument("--start", default=None)
    a = ap.parse_args()
    df, source = load_ticker(a.ticker, a.start)
    print(f"ticker={a.ticker.upper()} source={source} rows={len(df)} "
          f"range={df.index[0].date()}..{df.index[-1].date()}")
    print(df.tail())
