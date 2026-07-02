"""Professional chart styling + single-page HTML report.

Charts follow a validated palette: categorical slots assigned in fixed order
(blue #2a78d6, aqua #1baf7a), recessive hairline grid, muted axis ink, no
chart junk. The report is a self-contained HTML file (plots embedded as
base64) written next to the artifacts and optionally auto-opened.
"""

from __future__ import annotations

import base64
import json
import os
import webbrowser

# ---- palette (light mode) -------------------------------------------------
SURFACE = "#fcfcfb"
PAGE = "#f9f9f7"
INK = "#0b0b0b"
INK_2 = "#52514e"
MUTED = "#898781"
GRID = "#e1e0d9"
BASELINE = "#c3c2b7"
SERIES = ["#2a78d6", "#1baf7a", "#eda100", "#008300"]  # fixed order
CRITICAL = "#d03b3b"


def apply_style() -> None:
    """Recessive, print-quality matplotlib defaults."""
    import matplotlib as mpl

    mpl.rcParams.update({
        "figure.facecolor": SURFACE,
        "axes.facecolor": SURFACE,
        "savefig.facecolor": SURFACE,
        "axes.edgecolor": BASELINE,
        "axes.linewidth": 0.8,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "grid.color": GRID,
        "grid.linewidth": 0.6,
        "axes.axisbelow": True,
        "axes.titlesize": 13,
        "axes.titleweight": "bold",
        "axes.titlecolor": INK,
        "axes.titlelocation": "left",
        "axes.labelcolor": INK_2,
        "axes.labelsize": 10,
        "xtick.color": MUTED,
        "ytick.color": MUTED,
        "xtick.labelsize": 9,
        "ytick.labelsize": 9,
        "legend.frameon": False,
        "legend.fontsize": 9.5,
        "legend.labelcolor": INK_2,
        "font.family": "sans-serif",
        "font.sans-serif": ["DejaVu Sans", "Segoe UI", "Helvetica", "Arial"],
        "lines.linewidth": 2.0,
        "figure.dpi": 100,
    })


# ---- TradingView-style dark theme ------------------------------------------
TV = {
    "bg": "#131722", "grid": "#1e222d", "axis": "#2a2e39",
    "text": "#b2b5be", "text_bright": "#d1d4dc",
    "up": "#26a69a", "down": "#ef5350", "pred": "#2962ff",
}


def tradingview_prediction_chart(path: str, ticker: str, ohlcv, pred_price,
                                 subtitle: str) -> None:
    """Candlestick chart of the test period with the model's prediction line
    and a volume sub-panel, styled after TradingView's dark theme.

    ohlcv: DataFrame with Open/High/Low/Close/Volume indexed by test dates,
    pred_price: array aligned to the same dates.
    """
    import matplotlib.dates as mdates
    import matplotlib.pyplot as plt
    import numpy as np
    from matplotlib.ticker import StrMethodFormatter

    x = mdates.date2num(ohlcv.index.to_pydatetime())
    o = ohlcv["Open"].to_numpy()
    h = ohlcv["High"].to_numpy()
    l = ohlcv["Low"].to_numpy()
    c = ohlcv["Close"].to_numpy()
    v = ohlcv["Volume"].to_numpy()
    up = c >= o
    colors = np.where(up, TV["up"], TV["down"])
    width = 0.68 * np.median(np.diff(x)) if len(x) > 1 else 0.6

    fig, (ax, axv) = plt.subplots(
        2, 1, figsize=(13, 6.8), sharex=True, height_ratios=[4, 1],
        gridspec_kw={"hspace": 0.04}, facecolor=TV["bg"])

    for a in (ax, axv):
        a.set_facecolor(TV["bg"])
        a.grid(color=TV["grid"], linewidth=0.7)
        a.set_axisbelow(True)
        a.tick_params(colors=TV["text"], labelsize=9)
        for side in ("top", "left"):
            a.spines[side].set_visible(False)
        for side in ("bottom", "right"):
            a.spines[side].set_color(TV["axis"])
        a.yaxis.tick_right()
        a.yaxis.set_label_position("right")

    # candles: wick + body
    ax.vlines(x, l, h, color=colors, linewidth=0.9)
    ax.bar(x, np.abs(c - o), bottom=np.minimum(o, c), width=width,
           color=colors, linewidth=0)
    # flat-body candles (open == close) still need a visible tick
    flat = np.isclose(o, c)
    if flat.any():
        ax.hlines(c[flat], x[flat] - width / 2, x[flat] + width / 2,
                  color=colors[flat], linewidth=1.2)

    ax.plot(x, pred_price, color=TV["pred"], linewidth=1.5,
            label="model prediction (next-day)", zorder=5)

    # last-price tag on the price scale
    last_color = TV["up"] if c[-1] >= o[-1] else TV["down"]
    ax.annotate(f" {c[-1]:,.2f}", xy=(x[-1], c[-1]),
                xytext=(6, 0), textcoords="offset points",
                va="center", ha="left", fontsize=8.5, fontweight="bold",
                color="#ffffff",
                bbox=dict(boxstyle="round,pad=0.25", fc=last_color, lw=0))

    ax.yaxis.set_major_formatter(StrMethodFormatter("{x:,.0f}"))
    ax.set_title(f"{ticker} · 1D · actual (candles) vs predicted",
                 loc="left", color="#ffffff", fontsize=13,
                 fontweight="bold", pad=22)
    ax.text(0, 1.02, subtitle, transform=ax.transAxes,
            fontsize=9.5, color=TV["text"])
    ax.text(0.5, 0.5, ticker, transform=ax.transAxes, ha="center",
            va="center", fontsize=90, color=TV["text"], alpha=0.06,
            fontweight="bold", zorder=0)
    leg = ax.legend(loc="upper left", frameon=False, fontsize=9.5)
    for t in leg.get_texts():
        t.set_color(TV["text_bright"])

    from matplotlib.ticker import FuncFormatter

    def _human(n, _pos):
        for div, suf in ((1e9, "B"), (1e6, "M"), (1e3, "K")):
            if n >= div:
                return f"{n / div:g}{suf}"
        return f"{n:g}"

    axv.bar(x, v, width=width, color=colors, alpha=0.45, linewidth=0)
    axv.yaxis.set_major_formatter(FuncFormatter(_human))
    axv.set_ylabel("Vol", color=TV["text"], fontsize=9)
    axv.margins(y=0.02)
    axv.xaxis.set_major_locator(mdates.AutoDateLocator())
    axv.xaxis.set_major_formatter(
        mdates.ConciseDateFormatter(mdates.AutoDateLocator()))

    ax.margins(x=0.012)
    fig.savefig(path, dpi=150, bbox_inches="tight", facecolor=TV["bg"])
    plt.close(fig)


def _b64(path: str) -> str:
    with open(path, "rb") as fh:
        return base64.b64encode(fh.read()).decode()


def _fmt(v, digits=2, suffix=""):
    return f"{v:,.{digits}f}{suffix}"


def build_report(art_dir: str, metrics: dict, auto_open: bool = True) -> str:
    """Write report.html into art_dir; return its path."""
    m = metrics
    ticker = m["ticker"]
    real = m.get("data_source_is_real_market_data", False)
    source = m.get("data_source", "?")

    imgs = {
        name: _b64(os.path.join(art_dir, f"{name}.png"))
        for name in ("predictions", "loss_curves", "feature_importance")
        if os.path.exists(os.path.join(art_dir, f"{name}.png"))
    }

    beats_naive = m["test_rmse_usd"] < m["naive_last_value_rmse_usd"]
    src_badge = (
        '<span class="badge ok">real market data</span>' if real else
        '<span class="badge warn">&#9888; synthetic data — not real quotes</span>'
    )

    tiles = [
        ("Test RMSE", f"${_fmt(m['test_rmse_usd'])}",
         f"naive baseline ${_fmt(m['naive_last_value_rmse_usd'])}"),
        ("Test MAE", f"${_fmt(m['test_mae_usd'])}", "mean absolute error"),
        ("MAPE", _fmt(m["test_mape_pct"], 2, "%"), "mean abs. % error"),
        ("Directional accuracy", _fmt(m["directional_accuracy_pct"], 1, "%"),
         "sign of next-day move"),
    ]
    tiles_html = "".join(
        f'<div class="tile"><div class="tile-label">{label}</div>'
        f'<div class="tile-value">{value}</div>'
        f'<div class="tile-sub">{sub}</div></div>'
        for label, value, sub in tiles
    )

    rng = m.get("raw_data_range", ["?", "?"])
    trn = m.get("train_range", ["?", "?"])
    tst = m.get("test_range", ["?", "?"])
    rows = [
        ("Ticker", ticker),
        ("Data source", f"{source}"),
        ("History", f"{rng[0]} &rarr; {rng[1]} ({m['rows']:,} trading days)"),
        ("Train period", f"{trn[0]} &rarr; {trn[1]}"),
        ("Test period", f"{tst[0]} &rarr; {tst[1]}"),
        ("Target", "next-day log return" if m.get("target") == "return"
         else "scaled price level"),
        ("Model", f"LSTM (window {m['window']}d), "
                  f"{'with' if m.get('gan') else 'no'} GAN fine-tune, "
                  f"{m['epochs']} epochs"),
        ("Features", f"{len(m['features'])}: " + ", ".join(m["features"])),
    ]
    rows_html = "".join(
        f"<tr><th>{k}</th><td>{v}</td></tr>" for k, v in rows
    )

    verdict = (
        f"The model {'beats' if beats_naive else 'does not beat'} the naive "
        f"last-value baseline (RMSE ${_fmt(m['test_rmse_usd'])} vs "
        f"${_fmt(m['naive_last_value_rmse_usd'])}). Directional accuracy "
        f"{_fmt(m['directional_accuracy_pct'], 1, '%')}."
    )

    sections = ""
    caps = {
        "predictions": ("Test-set predictions",
                        "Candles = actual daily OHLC in the held-out test "
                        "period (teal up / red down); blue line = the model's "
                        "next-day prediction; bottom panel = volume. Nothing "
                        "in this window was seen during training."),
        "loss_curves": ("Training curves",
                        "Supervised LSTM train/test MSE (log scale)"
                        + (", and GAN fine-tune losses" if m.get("gan") else "")
                        + "."),
        "feature_importance": ("Feature importance",
                               "XGBoost gain on next-day close, computed on "
                               "the training split only."),
    }
    for name, img in imgs.items():
        title, caption = caps[name]
        sections += (
            f'<section class="card"><h2>{title}</h2>'
            f'<img alt="{title}" src="data:image/png;base64,{img}">'
            f'<p class="caption">{caption}</p></section>'
        )

    doc = f"""<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>{ticker} — model training report</title>
<style>
  :root {{
    --page:{PAGE}; --surface:{SURFACE}; --ink:{INK}; --ink2:{INK_2};
    --muted:{MUTED}; --grid:{GRID}; --border:rgba(11,11,11,.10);
  }}
  * {{ box-sizing:border-box; margin:0; }}
  body {{ background:var(--page); color:var(--ink);
         font:15px/1.55 system-ui,-apple-system,"Segoe UI",sans-serif;
         padding:32px 20px 60px; }}
  main {{ max-width:960px; margin:0 auto; display:grid; gap:20px; }}
  header h1 {{ font-size:24px; letter-spacing:-.01em; }}
  header .sub {{ color:var(--ink2); margin-top:4px; }}
  .badge {{ display:inline-block; font-size:12px; font-weight:600;
            padding:2px 10px; border-radius:999px; margin-left:8px;
            vertical-align:2px; }}
  .badge.ok {{ background:#e3f2e3; color:#006300; }}
  .badge.warn {{ background:#fbeaea; color:{CRITICAL}; }}
  .tiles {{ display:grid; grid-template-columns:repeat(auto-fit,minmax(180px,1fr));
            gap:12px; }}
  .tile {{ background:var(--surface); border:1px solid var(--border);
           border-radius:10px; padding:14px 16px; }}
  .tile-label {{ font-size:12px; color:var(--muted); font-weight:600;
                 text-transform:uppercase; letter-spacing:.04em; }}
  .tile-value {{ font-size:28px; font-weight:700; margin-top:2px; }}
  .tile-sub {{ font-size:12px; color:var(--ink2); }}
  .card {{ background:var(--surface); border:1px solid var(--border);
           border-radius:10px; padding:20px; }}
  .card h2 {{ font-size:16px; margin-bottom:12px; }}
  .card img {{ width:100%; height:auto; border-radius:6px; }}
  .caption {{ font-size:13px; color:var(--ink2); margin-top:10px; }}
  table {{ width:100%; border-collapse:collapse; font-size:14px; }}
  th, td {{ text-align:left; padding:8px 10px;
            border-bottom:1px solid var(--grid); vertical-align:top; }}
  th {{ color:var(--ink2); font-weight:600; white-space:nowrap; width:160px; }}
  tr:last-child th, tr:last-child td {{ border-bottom:none; }}
  .verdict {{ font-size:14px; color:var(--ink2);
              border-left:3px solid var(--grid); padding-left:12px; }}
  footer {{ font-size:12px; color:var(--muted); }}
</style></head><body><main>
  <header>
    <h1>{ticker} next-day prediction &mdash; training report{src_badge}</h1>
    <div class="sub">LSTM{'/GAN' if m.get('gan') else ''} pipeline &middot;
      generated by <code>training/train.py</code></div>
  </header>
  <div class="tiles">{tiles_html}</div>
  <section class="card"><p class="verdict">{verdict}</p></section>
  {sections}
  <section class="card"><h2>Run configuration</h2>
    <table>{rows_html}</table></section>
  <footer>Research/educational use only &mdash; not investment advice.
    Full metrics: <code>metrics.json</code></footer>
</main></body></html>"""

    path = os.path.join(art_dir, "report.html")
    with open(path, "w") as fh:
        fh.write(doc)
    if auto_open:
        try:
            webbrowser.open("file://" + os.path.abspath(path))
        except Exception:
            pass
    return path


if __name__ == "__main__":
    import argparse

    ap = argparse.ArgumentParser(description="Rebuild report.html from an "
                                             "existing artifacts directory")
    ap.add_argument("art_dir")
    ap.add_argument("--no-open", action="store_true")
    a = ap.parse_args()
    with open(os.path.join(a.art_dir, "metrics.json")) as fh:
        metrics = json.load(fh)
    print(build_report(a.art_dir, metrics, auto_open=not a.no_open))
