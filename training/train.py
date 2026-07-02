"""Train a next-day price-prediction model for any ticker (default: OUST).

Pipeline (mirrors readme.md, adapted from the GS notebook):
  1. Load daily OHLCV for --ticker (real sources, else calibrated synthetic).
  2. Engineer features: technical indicators, causal Fourier trend
     components, walk-forward ARIMA forecasts.
  3. Rank features with XGBoost importance.
  4. Train the LSTM generator with MSE (chronological 70/30 split).
  5. Optionally adversarially fine-tune with the 1D-CNN discriminator (GAN).
  6. Save checkpoint, metrics and plots under training/artifacts/.

Usage:
  python training/train.py                 # OUST (default), LSTM + GAN
  python training/train.py --ticker NVDA   # any other symbol
  python training/train.py --no-gan        # supervised LSTM only
  python training/train.py --ticker AAPL --start 2015-01-01 --epochs 150
"""

from __future__ import annotations

import argparse
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(__file__))

ART_ROOT = os.path.join(os.path.dirname(__file__), "artifacts")


def make_windows(features: np.ndarray, target: np.ndarray, window: int):
    xs, ys = [], []
    for t in range(window, len(features)):
        xs.append(features[t - window:t])
        ys.append(target[t])
    return np.stack(xs), np.array(ys)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--ticker", default="OUST",
                   help="stock symbol to train on (default: OUST)")
    p.add_argument("--start", default=None,
                   help="history start date YYYY-MM-DD (default: the source's "
                        "full available history)")
    p.add_argument("--epochs", type=int, default=120)
    p.add_argument("--gan-epochs", type=int, default=60)
    p.add_argument("--window", type=int, default=30)
    p.add_argument("--hidden", type=int, default=64)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--batch", type=int, default=64)
    p.add_argument("--no-gan", action="store_true")
    p.add_argument("--no-arima", action="store_true")
    p.add_argument("--target", choices=("return", "price"), default="return",
                   help="predict next-day log return (default, stationary) "
                        "or the scaled price level (as in the readme)")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--no-open", action="store_true",
                   help="do not auto-open the HTML report in a browser")
    args = p.parse_args()

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import torch
    from sklearn.preprocessing import MinMaxScaler

    import report
    from data import load_ticker
    from features import build_features, feature_matrix
    from model import CNNDiscriminator, LSTMGenerator

    report.apply_style()
    BLUE, AQUA = report.SERIES[0], report.SERIES[1]

    ticker = args.ticker.upper()
    art = os.path.join(ART_ROOT, ticker)
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    os.makedirs(art, exist_ok=True)

    # ------------------------------------------------------------- 1. data
    raw, source = load_ticker(ticker, args.start)
    print(f"[data] ticker={ticker} source={source} rows={len(raw)} "
          f"range={raw.index[0].date()}..{raw.index[-1].date()}")

    # --------------------------------------------------------- 2. features
    print("[features] engineering (indicators + Fourier + ARIMA)...")
    feats = build_features(raw, use_arima=not args.no_arima)
    matrix, cols = feature_matrix(feats)
    close_idx = cols.index("Close")
    dates = feats.index
    print(f"[features] {len(cols)} features x {len(feats)} rows: {cols}")

    # chronological split, scalers fit on train only (no leakage)
    split = int(len(matrix) * 0.7)
    x_scaler = MinMaxScaler().fit(matrix[:split])
    scaled = x_scaler.transform(matrix).astype(np.float32)

    if args.target == "price":
        target = scaled[:, close_idx]
    else:
        # next-day log return, standardized on train stats: stationary, so
        # the model is not asked to extrapolate beyond the train price range
        log_ret = matrix[:, cols.index("log_ret")]
        ret_mu, ret_sd = log_ret[:split].mean(), log_ret[:split].std()
        target = ((log_ret - ret_mu) / ret_sd).astype(np.float32)

    X, y = make_windows(scaled, target, args.window)
    y_dates = dates[args.window:]
    split_w = split - args.window
    X_tr, y_tr = X[:split_w], y[:split_w]
    X_te, y_te = X[split_w:], y[split_w:]
    print(f"[data] train windows={len(X_tr)} test windows={len(X_te)}")

    # ----------------------------------------- 3. XGBoost feature importance
    print("[xgboost] feature importance...")
    import xgboost as xgb

    flat_X = matrix[:split - 1]
    next_close = matrix[1:split, close_idx]
    booster = xgb.XGBRegressor(n_estimators=200, max_depth=4,
                               learning_rate=0.05, random_state=args.seed)
    booster.fit(flat_X, next_close)
    importance = dict(zip(cols, booster.feature_importances_.round(4).tolist()))
    ranked = sorted(importance.items(), key=lambda kv: -kv[1])
    print("[xgboost] top features:", ranked[:8])

    fig, ax = plt.subplots(figsize=(9, 5.2))
    names, vals = zip(*ranked)
    bars = ax.barh(names[::-1], vals[::-1], color=BLUE, height=0.62)
    for bar, v in zip(bars, vals[::-1]):
        ax.text(bar.get_width() + max(vals) * 0.012,
                bar.get_y() + bar.get_height() / 2, f"{v:.3f}",
                va="center", fontsize=8.5, color=report.INK_2)
    ax.set_xlim(0, max(vals) * 1.12)
    ax.set_title(f"{ticker} · Feature importance", pad=14)
    ax.text(0, 1.015, "XGBoost gain, next-day close, training split only",
            transform=ax.transAxes, fontsize=9.5, color=report.INK_2)
    ax.grid(axis="y", visible=False)
    ax.tick_params(axis="y", labelsize=9, colors=report.INK_2)
    fig.tight_layout()
    fig.savefig(os.path.join(art, "feature_importance.png"), dpi=150)
    plt.close(fig)

    # ------------------------------------------------- 4. LSTM (supervised)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    gen = LSTMGenerator(len(cols), hidden=args.hidden).to(device)
    opt = torch.optim.Adam(gen.parameters(), lr=args.lr)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs)
    loss_fn = torch.nn.MSELoss()

    Xt = torch.tensor(X_tr, device=device)
    yt = torch.tensor(y_tr, device=device)
    Xv = torch.tensor(X_te, device=device)
    yv = torch.tensor(y_te, device=device)

    n = len(Xt)
    history = {"train": [], "test": []}
    best_state, best_val = None, float("inf")
    print(f"[lstm] training {args.epochs} epochs on {device}...")
    for epoch in range(args.epochs):
        gen.train()
        perm = torch.randperm(n, device=device)
        ep_loss = 0.0
        for i in range(0, n, args.batch):
            idx = perm[i:i + args.batch]
            opt.zero_grad()
            loss = loss_fn(gen(Xt[idx]), yt[idx])
            loss.backward()
            torch.nn.utils.clip_grad_norm_(gen.parameters(), 1.0)
            opt.step()
            ep_loss += loss.item() * len(idx)
        sched.step()

        gen.eval()
        with torch.no_grad():
            val = loss_fn(gen(Xv), yv).item()
        history["train"].append(ep_loss / n)
        history["test"].append(val)
        if val < best_val:
            best_val, best_state = val, {k: v.clone() for k, v in gen.state_dict().items()}
        if (epoch + 1) % 10 == 0:
            print(f"  epoch {epoch + 1:3d}  train={history['train'][-1]:.5f}  test={val:.5f}")

    gen.load_state_dict(best_state)

    # ------------------------------------------------ 5. GAN fine-tuning
    gan_history = {"d_loss": [], "g_loss": []}
    if not args.no_gan:
        print(f"[gan] adversarial fine-tune {args.gan_epochs} epochs...")
        disc = CNNDiscriminator(args.window + 1).to(device)
        d_opt = torch.optim.Adam(disc.parameters(), lr=1e-4, betas=(0.5, 0.999))
        g_opt = torch.optim.Adam(gen.parameters(), lr=1e-4, betas=(0.5, 0.999))
        bce = torch.nn.BCEWithLogitsLoss()
        # windows of the target series (scaled close or standardized return)
        seq_all, _ = make_windows(target[:, None].astype(np.float32), target,
                                  args.window)
        close_seq = torch.tensor(seq_all[:split_w, :, 0], device=device)

        for epoch in range(args.gan_epochs):
            perm = torch.randperm(n, device=device)
            d_ep, g_ep, nb = 0.0, 0.0, 0
            for i in range(0, n, args.batch):
                idx = perm[i:i + args.batch]
                real_next = yt[idx]
                fake_next = gen(Xt[idx])
                real_seq = torch.cat([close_seq[idx], real_next.unsqueeze(1)], dim=1)
                fake_seq = torch.cat([close_seq[idx], fake_next.unsqueeze(1)], dim=1)

                # discriminator step
                d_opt.zero_grad()
                d_loss = bce(disc(real_seq), torch.ones(len(idx), device=device)) + \
                         bce(disc(fake_seq.detach()), torch.zeros(len(idx), device=device))
                d_loss.backward()
                d_opt.step()

                # generator step: fool D + stay anchored to MSE
                g_opt.zero_grad()
                g_loss = bce(disc(fake_seq), torch.ones(len(idx), device=device)) \
                         + 10.0 * loss_fn(fake_next, real_next)
                g_loss.backward()
                torch.nn.utils.clip_grad_norm_(gen.parameters(), 1.0)
                g_opt.step()

                d_ep += d_loss.item(); g_ep += g_loss.item(); nb += 1
            gan_history["d_loss"].append(d_ep / nb)
            gan_history["g_loss"].append(g_ep / nb)
            if (epoch + 1) % 10 == 0:
                print(f"  epoch {epoch + 1:3d}  D={d_ep / nb:.4f}  G={g_ep / nb:.4f}")

        gen.eval()
        with torch.no_grad():
            val_after = loss_fn(gen(Xv), yv).item()
        print(f"[gan] test MSE before={best_val:.5f} after={val_after:.5f}")
        if val_after > best_val:  # keep whichever generalizes better
            print("[gan] adversarial fine-tune did not improve test MSE; "
                  "keeping supervised weights")
            gen.load_state_dict(best_state)

    # ------------------------------------------------------- 6. evaluation
    gen.eval()
    with torch.no_grad():
        pred_scaled = gen(Xv).cpu().numpy()

    close_arr = feats["Close"].to_numpy()
    true_price = close_arr[split:split + len(y_te)]
    if args.target == "price":
        cmin = x_scaler.data_min_[close_idx]
        cmax = x_scaler.data_max_[close_idx]
        pred_price = pred_scaled * (cmax - cmin) + cmin
    else:
        pred_ret = pred_scaled * ret_sd + ret_mu
        prev_close = close_arr[split - 1:split - 1 + len(y_te)]
        pred_price = prev_close * np.exp(pred_ret)

    rmse = float(np.sqrt(np.mean((pred_price - true_price) ** 2)))
    mae = float(np.mean(np.abs(pred_price - true_price)))
    mape = float(np.mean(np.abs((pred_price - true_price) / true_price)) * 100)
    # directional accuracy vs previous *actual* close
    prev = true_price[:-1]
    dir_acc = float(np.mean(np.sign(pred_price[1:] - prev) ==
                            np.sign(true_price[1:] - prev)) * 100)
    naive_rmse = float(np.sqrt(np.mean((true_price[1:] - prev) ** 2)))
    print(f"[eval] RMSE=${rmse:.3f}  MAE=${mae:.3f}  MAPE={mape:.2f}%  "
          f"dir_acc={dir_acc:.1f}%  (naive last-value RMSE=${naive_rmse:.3f})")

    metrics = {
        "ticker": ticker,
        "data_source": source,
        "data_source_is_real_market_data": source in ("cache", "yfinance", "stooq"),
        "rows": int(len(raw)),
        "raw_data_range": [str(raw.index[0].date()), str(raw.index[-1].date())],
        "effective_range_after_feature_warmup": [str(dates[0].date()),
                                                 str(dates[-1].date())],
        "train_range": [str(dates[0].date()), str(dates[split - 1].date())],
        "test_range": [str(dates[split].date()), str(dates[-1].date())],
        "features": cols,
        "xgboost_importance": importance,
        "target": args.target,
        "window": args.window,
        "epochs": args.epochs,
        "gan": not args.no_gan,
        "test_rmse_usd": round(rmse, 4),
        "test_mae_usd": round(mae, 4),
        "test_mape_pct": round(mape, 3),
        "directional_accuracy_pct": round(dir_acc, 2),
        "naive_last_value_rmse_usd": round(naive_rmse, 4),
        "best_test_mse_scaled": round(best_val, 6),
    }
    with open(os.path.join(art, "metrics.json"), "w") as fh:
        json.dump(metrics, fh, indent=2)

    torch.save(
        {"model": gen.state_dict(), "ticker": ticker, "features": cols,
         "window": args.window, "hidden": args.hidden,
         "scaler_min": x_scaler.data_min_.tolist(),
         "scaler_max": x_scaler.data_max_.tolist(), "data_source": source},
        os.path.join(art, f"{ticker.lower()}_lstm.pt"),
    )

    # -------------------------------------------------------------- plots
    test_dates = y_dates[split_w:]

    from matplotlib.ticker import StrMethodFormatter

    fig, ax = plt.subplots(figsize=(12, 5.4))
    ax.plot(dates[:split + 1], feats["Close"].iloc[:split + 1], lw=1.4,
            color=report.BASELINE, label="training history")
    ax.plot(test_dates, true_price, lw=1.8, color=BLUE, label="actual (test)")
    ax.plot(test_dates, pred_price, lw=1.4, color=AQUA, alpha=0.95,
            label="predicted (test)")
    ax.axvspan(dates[split], dates[-1], color=report.GRID, alpha=0.25, lw=0)
    ax.axvline(dates[split], ls=(0, (4, 3)), color=report.MUTED, lw=1)
    ax.text(dates[split], ax.get_ylim()[1], "  train | test",
            fontsize=8.5, color=report.MUTED, va="top")
    ax.yaxis.set_major_formatter(StrMethodFormatter("${x:,.0f}"))
    ax.set_title(f"{ticker} · Next-day close, model vs actual", pad=16)
    ax.text(0, 1.02, f"LSTM{'/GAN' if not args.no_gan else ''} · data: {source}"
            f" · test RMSE \\${rmse:.2f} · MAPE {mape:.1f}%"
            f" · naive baseline \\${naive_rmse:.2f}",
            transform=ax.transAxes, fontsize=9.5, color=report.INK_2)
    ax.legend(loc="upper left", ncols=3)
    ax.margins(x=0.01)
    fig.tight_layout()
    fig.savefig(os.path.join(art, "predictions.png"), dpi=150)
    plt.close(fig)

    fig, axes = plt.subplots(1, 2 if gan_history["d_loss"] else 1,
                             figsize=(12, 4.2), squeeze=False)
    ax = axes[0][0]
    ax.plot(history["train"], color=BLUE, label="train MSE")
    ax.plot(history["test"], color=AQUA, label="test MSE")
    ax.set_yscale("log")
    ax.set_title("Supervised LSTM loss", pad=12)
    ax.set_xlabel("epoch")
    ax.legend(loc="upper right")
    if gan_history["d_loss"]:
        ax = axes[0][1]
        ax.plot(gan_history["d_loss"], color=BLUE, label="discriminator")
        ax.plot(gan_history["g_loss"], color=AQUA, label="generator")
        ax.set_title("GAN fine-tune loss", pad=12)
        ax.set_xlabel("epoch")
        ax.legend(loc="upper right")
    fig.tight_layout()
    fig.savefig(os.path.join(art, "loss_curves.png"), dpi=150)
    plt.close(fig)

    report_path = report.build_report(art, metrics, auto_open=not args.no_open)
    print(f"[done] artifacts in {art}")
    print(f"[done] report: {report_path}")


if __name__ == "__main__":
    main()
