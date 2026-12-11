"""Kronos alpha generator — batch inference with multi-sample aggregation."""

from __future__ import annotations

import hashlib
import os
from typing import Dict, Optional

import numpy as np
import pandas as pd

from kronos_logging import get_logger

logger = get_logger("kronos_alpha")

try:
    from model import Kronos, KronosTokenizer, KronosPredictor
    import torch
    KRONOS_AVAILABLE = True
except ImportError as e:
    logger.warning("Could not import Kronos modules: %s", e)
    KRONOS_AVAILABLE = False
    torch = None


def _horizon_days() -> int:
    try:
        from config.loader import load_strategy_config
        return int(load_strategy_config().get("signal_horizon_days", 5))
    except Exception:
        return int(os.getenv("SIGNAL_HORIZON_DAYS", "5"))


def _seed_for(ticker: str, as_of_date: Optional[str], sample_idx: int) -> int:
    key = f"{ticker}|{as_of_date or 'live'}|{sample_idx}"
    return int(hashlib.md5(key.encode()).hexdigest()[:8], 16)


SUPPORTED_MODEL_SIZES = {"small", "base"}


class KronosAlphaGenerator:
    def __init__(
        self,
        model_size: str = "small",
        max_context: int = 512,
        device: Optional[str] = None,
        sample_count: Optional[int] = None,
        temperature: float = 1.0,
        top_p: float = 0.9,
        model_path: Optional[str] = None,
    ):
        """model_path: a local fine-tuned predictor checkpoint (research only; stage 14)."""
        import torch as _torch

        if device is None:
            self.device = "cuda:0" if _torch.cuda.is_available() else "cpu"
        else:
            self.device = device

        logger.info("Kronos mounting to %s", self.device)

        if model_size not in SUPPORTED_MODEL_SIZES:
            # mini needs Kronos-Tokenizer-2k; large is not released.
            raise ValueError(
                f"Unsupported Kronos model size {model_size!r}; use one of "
                f"{sorted(SUPPORTED_MODEL_SIZES)} (check MODEL_SIZE in .env)"
            )
        self.model_size = model_size
        self.max_context = max_context
        self.predictor = None
        self.batch_size = 16
        self.temperature = temperature
        self.top_p = top_p
        try:
            from config.loader import load_strategy_config
            cfg = load_strategy_config()
            self.sample_count = sample_count or int(cfg.get("sample_count", 10))
            self.temperature = float(cfg.get("temperature", temperature))
            self.top_p = float(cfg.get("top_p", top_p))
        except Exception:
            self.sample_count = sample_count or int(os.getenv("KRONOS_SAMPLE_COUNT", "10"))

        if KRONOS_AVAILABLE:
            logger.info("Loading Kronos-%s...", model_size)
            self.tokenizer = KronosTokenizer.from_pretrained("NeoQuasar/Kronos-Tokenizer-base")
            self.model = Kronos.from_pretrained(model_path or f"NeoQuasar/Kronos-{model_size}")
            if model_path:
                logger.info("Predictor weights from %s", model_path)
            self.model = self.model.to(self.device)
            self.model.eval()

            if self.device.startswith("cuda"):
                gpu_memory_gb = self._get_gpu_memory_gb()
                logger.info("GPU Memory: %.2f GB", gpu_memory_gb)
                if gpu_memory_gb < 4:
                    self.batch_size = 8
                elif gpu_memory_gb < 8:
                    self.batch_size = 16
                    if hasattr(_torch, "compile"):
                        self.model = _torch.compile(self.model, mode="reduce-overhead")
                else:
                    self.batch_size = 32
                    if hasattr(_torch, "compile"):
                        self.model = _torch.compile(self.model, mode="reduce-overhead")

            self.use_amp = self.device.startswith("cuda")
            self.predictor = KronosPredictor(
                self.model, self.tokenizer, max_context=self.max_context, device=self.device
            )

    def _get_gpu_memory_gb(self) -> float:
        if not torch.cuda.is_available():
            return 0.0
        return torch.cuda.get_device_properties(0).total_memory / (1024 ** 3)

    def generate_signals(
        self,
        ohlcv_data: Dict[str, pd.DataFrame],
        lookback: int = 400,
        pred_len: Optional[int] = None,
        as_of_date: Optional[str] = None,
        sample_count: Optional[int] = None,
    ) -> pd.DataFrame:
        """
        Run Kronos batch prediction.

        Returns DataFrame indexed by Ticker with:
          Predicted_Return (mean across samples), Pred_Std, Pred_Vol, Score
        """
        if not KRONOS_AVAILABLE or self.predictor is None:
            raise RuntimeError(
                "Kronos model not loaded. Install dependencies and ensure model weights are available."
            )

        pred_len = pred_len if pred_len is not None else _horizon_days()
        n_samples = sample_count if sample_count is not None else self.sample_count
        # Outer loop draws one path per sample (predictor called with sample_count=1).
        # Hard ceiling 50 for research path ensembles (e.g. Stage 9 Gate B N=30);
        # production FROZEN_SPEC remains sample_count=10.
        n_samples = max(1, min(int(n_samples), 50))

        df_list = []
        x_timestamp_list = []
        y_timestamp_list = []
        valid_tickers = []

        min_required_len = int(lookback * 0.90)
        current_exec_time = pd.Timestamp(as_of_date) if as_of_date else pd.Timestamp.now()

        for ticker in ohlcv_data:
            df = ohlcv_data[ticker]
            if len(df) < min_required_len:
                continue

            df_processed = df.copy()
            if isinstance(df_processed.index, pd.DatetimeIndex):
                df_processed["timestamps"] = df_processed.index
            elif "timestamps" not in df_processed.columns:
                if "Date" in df_processed.columns:
                    df_processed["timestamps"] = pd.to_datetime(df_processed["Date"])
                elif "Datetime" in df_processed.columns:
                    df_processed["timestamps"] = pd.to_datetime(df_processed["Datetime"])
                else:
                    continue

            df_processed["timestamps"] = pd.to_datetime(df_processed["timestamps"])

            # Filter to as_of BEFORE taking the last N rows (no future bars)
            df_processed = df_processed[
                df_processed["timestamps"] <= current_exec_time
            ].reset_index(drop=True)

            if len(df_processed) < min_required_len:
                continue

            x_df = df_processed.iloc[-min_required_len:].reset_index(drop=True)

            col_map = {}
            for col in x_df.columns:
                col_lower = col.lower()
                if col_lower in ["open", "high", "low", "close", "volume"]:
                    col_map[col] = col_lower
            x_df = x_df.rename(columns=col_map)

            if "amount" not in x_df.columns:
                x_df["amount"] = x_df["close"] * x_df["volume"]

            # Business-day future timestamps (model trained on trading days)
            last_timestamp = pd.Timestamp(x_df["timestamps"].iloc[-1])
            future_timestamps = pd.bdate_range(
                start=last_timestamp + pd.offsets.BDay(1),
                periods=pred_len,
            )

            df_list.append(x_df[["open", "high", "low", "close", "volume", "amount"]])
            x_timestamp_list.append(x_df["timestamps"])
            y_timestamp_list.append(pd.Series(future_timestamps))
            valid_tickers.append(ticker)

        if not df_list:
            return pd.DataFrame()

        logger.info(
            "Kronos batch prediction: %d tickers, sample_count=%d, pred_len=%d, batch_size=%d",
            len(df_list), n_samples, pred_len, self.batch_size,
        )

        # Collect per-sample predicted closes: list of lists [ticker][sample]
        sample_closes = [[] for _ in valid_tickers]
        current_closes = [float(df_list[i]["close"].iloc[-1]) for i in range(len(df_list))]

        for s_idx in range(n_samples):
            # Deterministic seed per sample path (global seed; batch shares path idx)
            seed = _seed_for("BATCH", as_of_date, s_idx)
            if torch is not None:
                torch.manual_seed(seed)
                if torch.cuda.is_available():
                    torch.cuda.manual_seed_all(seed)
            np.random.seed(seed % (2**31 - 1))

            pred_df_list = []
            num_tickers = len(df_list)
            for i in range(0, num_tickers, self.batch_size):
                chunk_end = min(i + self.batch_size, num_tickers)
                with torch.cuda.amp.autocast(enabled=self.use_amp):
                    chunk_preds = self.predictor.predict_batch(
                        df_list=df_list[i:chunk_end],
                        x_timestamp_list=x_timestamp_list[i:chunk_end],
                        y_timestamp_list=y_timestamp_list[i:chunk_end],
                        pred_len=pred_len,
                        T=self.temperature,
                        top_p=self.top_p,
                        sample_count=1,
                        verbose=False,
                    )
                pred_df_list.extend(chunk_preds)
                if self.device.startswith("cuda"):
                    torch.cuda.empty_cache()

            for ti, pred_df in enumerate(pred_df_list):
                sample_closes[ti].append(float(pred_df["close"].iloc[-1]))

        signals = []
        for i, ticker in enumerate(valid_tickers):
            closes = np.array(sample_closes[i], dtype=float)
            current_close = current_closes[i]
            rets = (closes - current_close) / current_close
            mean_ret = float(np.mean(rets))
            std_ret = float(np.std(rets)) if len(rets) > 1 else 0.0
            # Predicted vol ≈ path std of cumulative return (horizon)
            pred_vol = std_ret if std_ret > 1e-8 else 1e-4
            score = mean_ret / pred_vol
            signals.append({
                "Ticker": ticker,
                "Predicted_Return": mean_ret,
                "Pred_Std": std_ret,
                "Pred_Vol": pred_vol,
                "Score": score,
            })

        signal_df = pd.DataFrame(signals).set_index("Ticker")
        return signal_df.sort_values(by="Predicted_Return", ascending=False)


_generator_cache: Dict[tuple, "KronosAlphaGenerator"] = {}


def get_kronos_generator(
    model_size: str = "small",
    max_context: int = 512,
    device: Optional[str] = None,
) -> "KronosAlphaGenerator":
    """Return a cached KronosAlphaGenerator (one load per model_size/device)."""
    cache_key = (model_size, max_context, device or "auto")
    if cache_key not in _generator_cache:
        _generator_cache[cache_key] = KronosAlphaGenerator(
            model_size=model_size, max_context=max_context, device=device
        )
    return _generator_cache[cache_key]


def clear_kronos_generator_cache() -> None:
    _generator_cache.clear()
