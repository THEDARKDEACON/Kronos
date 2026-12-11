"""
Stage 14 arm F: fine-tune the Kronos-small predictor on S&P 500 daily bars (tokenizer frozen).
Protocol fixed in research/PREREGISTRATION.md (stage 14) before any data or training.

  python -m research.kronos_finetune data     # laptop or HPC: download training OHLCV
  python -m research.kronos_finetune train    # GPU: fine-tune, keep the best validation checkpoint

Outputs in $KRONOS_STATE_DIR/experiments/stage14/: train_ohlcv.parquet, finetune/ (best/, log.json).
"""

from __future__ import annotations

import json
import math
import random
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))

from config.paths import CACHE_DIR, EXPERIMENTS_DIR  # noqa: E402

OUT = EXPERIMENTS_DIR / "stage14"
OHLCV = OUT / "train_ohlcv.parquet"
CKPT = OUT / "finetune"
DATA_START, DATA_END = "2008-01-01", "2024-05-24"
TRAIN_TARGET_END = pd.Timestamp("2023-05-31")
VAL_TARGET_START, VAL_TARGET_END = pd.Timestamp("2023-06-01"), pd.Timestamp("2024-05-24")
CONTEXT, HORIZON = 400, 5
WINDOW = CONTEXT + HORIZON + 1
CLIP = 5.0
FEATURES = ["open", "high", "low", "close", "volume", "amount"]
LR, BETAS, WD = 4e-5, (0.9, 0.95), 0.1
BATCH, STEPS_PER_EPOCH, MAX_EPOCHS, PATIENCE = 32, 2000, 10, 2
N_VAL = 4000
SEED = 100


# --------------------------------------------------------------------------- data

def _pit_tickers():
    tickers = set()
    for f in sorted(CACHE_DIR.glob("sp500_universe_*.parquet")):
        tickers |= {t.replace(".", "-") for t in pd.read_parquet(f)["Ticker"]}
    return sorted(tickers)


def stage_data():
    import yfinance as yf
    OUT.mkdir(parents=True, exist_ok=True)
    tickers = _pit_tickers()
    frames, missing = [], []
    for attempt in range(3):
        todo = tickers if attempt == 0 else missing
        missing = []
        for i in range(0, len(todo), 50):
            part = todo[i:i + 50]
            raw = yf.download(part, start=DATA_START, end="2024-05-25", auto_adjust=True, progress=False,
                              group_by="ticker", threads=True)
            for t in part:
                try:
                    df = (raw[t] if hasattr(raw.columns, "levels") else raw).dropna(subset=["Close"])
                except KeyError:
                    df = pd.DataFrame()
                if df.empty:
                    missing.append(t)
                    continue
                df = df.rename(columns=str.lower).reset_index().rename(columns={"Date": "timestamps"})
                df["ticker"] = t
                frames.append(df[["ticker", "timestamps", "open", "high", "low", "close", "volume"]])
            print(f"  attempt {attempt + 1}: {i + len(part)}/{len(todo)}", flush=True)
        if not missing:
            break
        time.sleep(30)
    out = pd.concat(frames, ignore_index=True)
    out["timestamps"] = pd.to_datetime(out["timestamps"]).dt.tz_localize(None)
    out = out[out["timestamps"] <= DATA_END]
    out.to_parquet(OHLCV, index=False)
    print(f"{out['ticker'].nunique()}/{len(tickers)} tickers, {len(out):,} rows -> {OHLCV}; "
          f"no data: {len(missing)}")


# --------------------------------------------------------------------------- windows

def load_series():
    p = pd.read_parquet(OHLCV)
    p["amount"] = p["close"] * p["volume"]
    series = {}
    for t, g in p.groupby("ticker"):
        g = g.sort_values("timestamps").dropna(subset=FEATURES)
        g = g[(g[["open", "high", "low", "close"]] > 0).all(axis=1)]
        if len(g) >= WINDOW:
            ts = pd.to_datetime(g["timestamps"]).reset_index(drop=True)
            stamp = np.stack([ts.dt.minute, ts.dt.hour, ts.dt.weekday, ts.dt.day, ts.dt.month], 1).astype(np.float32)
            series[t] = (g[FEATURES].values.astype(np.float32), stamp, ts.values)
    return series


def window_index(series, lo: pd.Timestamp, hi: pd.Timestamp):
    """(ticker, start) for windows whose last row (the final target) falls in [lo, hi]."""
    idx = []
    for t, (_, _, ts) in series.items():
        last = ts[WINDOW - 1:]
        ok = np.where((last >= np.datetime64(lo)) & (last <= np.datetime64(hi)))[0]
        idx.extend((t, int(s)) for s in ok)
    return idx


def make_batch(series, picks):
    xs, st = [], []
    for t, s in picks:
        x, stamp, _ = series[t]
        w = x[s:s + WINDOW]
        mu, sd = w[:CONTEXT].mean(0), w[:CONTEXT].std(0)        # context stats, as at inference
        xs.append(np.clip((w - mu) / (sd + 1e-5), -CLIP, CLIP))
        st.append(stamp[s:s + WINDOW])
    return np.stack(xs), np.stack(st)


# --------------------------------------------------------------------------- training

def stage_train():
    import torch
    from model import Kronos, KronosTokenizer
    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)
    dev = "cuda:0" if torch.cuda.is_available() else "cpu"
    tok = KronosTokenizer.from_pretrained("NeoQuasar/Kronos-Tokenizer-base").to(dev).eval()
    model = Kronos.from_pretrained("NeoQuasar/Kronos-small").to(dev)
    series = load_series()
    train_idx = window_index(series, pd.Timestamp("1900-01-01"), TRAIN_TARGET_END)
    val_idx = window_index(series, VAL_TARGET_START, VAL_TARGET_END)
    rng = random.Random(SEED)
    val_pick = rng.sample(val_idx, min(N_VAL, len(val_idx)))
    print(f"{len(series)} tickers; {len(train_idx):,} training windows; {len(val_idx):,} validation "
          f"windows (sampled {len(val_pick)}); device {dev}", flush=True)

    def tokens(xb, sb):
        x = torch.from_numpy(xb).to(dev)
        with torch.no_grad():
            s0, s1 = tok.encode(x, half=True)
        return s0, s1, torch.from_numpy(sb).to(dev)

    def val_loss():
        model.eval()
        tot, n = 0.0, 0
        with torch.no_grad():
            for i in range(0, len(val_pick), 64):
                s0, s1, st = tokens(*make_batch(series, val_pick[i:i + 64]))
                l0, l1 = model(s0[:, :-1], s1[:, :-1], st[:, :-1])
                loss, _, _ = model.head.compute_loss(l0[:, -HORIZON:], l1[:, -HORIZON:],
                                                     s0[:, 1:][:, -HORIZON:], s1[:, 1:][:, -HORIZON:])
                tot += loss.item() * len(s0)
                n += len(s0)
        return tot / n

    opt = torch.optim.AdamW(model.parameters(), lr=LR, betas=BETAS, weight_decay=WD)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=LR, steps_per_epoch=STEPS_PER_EPOCH,
                                                epochs=MAX_EPOCHS, pct_start=0.03, div_factor=10)
    CKPT.mkdir(parents=True, exist_ok=True)
    log = {"pretrained_val_loss": val_loss(), "epochs": []}
    best, stale = log["pretrained_val_loss"], 0
    print(f"pretrained validation loss {best:.4f}", flush=True)
    for epoch in range(MAX_EPOCHS):
        model.train()
        t0, run = time.time(), 0.0
        for step in range(STEPS_PER_EPOCH):
            s0, s1, st = tokens(*make_batch(series, rng.sample(train_idx, BATCH)))
            l0, l1 = model(s0[:, :-1], s1[:, :-1], st[:, :-1])
            loss, _, _ = model.head.compute_loss(l0, l1, s0[:, 1:], s1[:, 1:])
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 3.0)
            opt.step()
            sched.step()
            run += loss.item()
            if (step + 1) % 500 == 0:
                print(f"  epoch {epoch + 1} step {step + 1} train loss {run / (step + 1):.4f}", flush=True)
        vl = val_loss()
        log["epochs"].append({"epoch": epoch + 1, "train_loss": run / STEPS_PER_EPOCH, "val_loss": vl,
                              "minutes": (time.time() - t0) / 60})
        print(f"epoch {epoch + 1}: validation loss {vl:.4f} (best {best:.4f})", flush=True)
        if vl < best:
            best, stale = vl, 0
            model.save_pretrained(CKPT / "best")
            log["best_epoch"] = epoch + 1
        else:
            stale += 1
        (CKPT / "log.json").write_text(json.dumps(log, indent=2))
        if stale >= PATIENCE:
            break
    log["best_val_loss"] = best
    if "best_epoch" not in log:
        # No epoch beat the pretrained model: F is the pretrained predictor (registered outcome)
        model = Kronos.from_pretrained("NeoQuasar/Kronos-small")
        model.save_pretrained(CKPT / "best")
        log["best_epoch"] = 0
    (CKPT / "log.json").write_text(json.dumps(log, indent=2))
    print(f"done: best epoch {log['best_epoch']}, validation loss {best:.4f} "
          f"(pretrained {log['pretrained_val_loss']:.4f})", flush=True)


if __name__ == "__main__":
    {"data": stage_data, "train": stage_train}[sys.argv[1]]()
