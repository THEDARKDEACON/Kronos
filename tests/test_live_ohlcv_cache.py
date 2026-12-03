"""Rolling live OHLCV cache: incremental days, re-adjustment detection, retries (no network)."""

import numpy as np
import pandas as pd
import pytest

import data.ingestion as ing


def _bars(start, end, scale=1.0):
    days = pd.bdate_range(start, end)
    close = scale * (100 + np.arange(len(days), dtype=float))
    return pd.DataFrame({"open": close, "high": close, "low": close, "close": close,
                         "volume": 1e6, "timestamps": days, "amount": close * 1e6})


class FakeProvider:
    def __init__(self, scale=None, fail_first=()):
        self.calls, self.scale, self.fail_first = [], scale or {}, set(fail_first)

    def fetch_ohlcv(self, tickers, start, end):
        self.calls.append((list(tickers), pd.Timestamp(start).normalize()))
        out = {}
        for t in tickers:
            if t in self.fail_first:
                self.fail_first.discard(t)      # fails once, succeeds on retry
                continue
            df = _bars("2024-01-01", pd.Timestamp(end), self.scale.get(t, 1.0))
            out[t] = df[df["timestamps"] >= pd.Timestamp(start)].reset_index(drop=True)
        return out


@pytest.fixture
def setup(monkeypatch, tmp_path):
    monkeypatch.setattr(ing, "CACHE_DIR", str(tmp_path))
    monkeypatch.setattr(ing, "get_active_vendor", lambda: "fake")
    monkeypatch.setattr(ing.time if hasattr(ing, "time") else __import__("time"), "sleep", lambda s: None)

    def run(provider, now, tickers):
        monkeypatch.setattr(ing, "get_data_provider", lambda: provider)
        monkeypatch.setattr(pd.Timestamp, "now", classmethod(lambda cls, tz=None: pd.Timestamp(now)))
        return ing.get_historical_ohlcv(tickers, as_of_date=None, lookback_days=400)

    return run


def test_second_day_fetches_only_recent_days(setup):
    p1 = FakeProvider()
    d1 = setup(p1, "2026-12-02", ["AAA", "BBB"])
    assert len(p1.calls) == 1 and p1.calls[0][1] < pd.Timestamp("2025-07-01")     # full history first
    p2 = FakeProvider()
    d2 = setup(p2, "2026-12-03", ["AAA", "BBB"])
    assert p2.calls[0][1] >= pd.Timestamp("2026-11-24")                            # only the recent window
    assert d2["AAA"]["timestamps"].max() == pd.Timestamp("2026-12-03")
    assert d2["AAA"]["timestamps"].is_unique


def test_readjusted_history_is_refetched_in_full(setup):
    setup(FakeProvider(), "2026-12-02", ["AAA", "BBB"])
    p = FakeProvider(scale={"AAA": 0.5})            # AAA re-adjusted (e.g. a 2:1 split)
    d = setup(p, "2026-12-03", ["AAA", "BBB"])
    full_calls = [c for c in p.calls if c[1] < pd.Timestamp("2025-07-01")]
    assert full_calls and full_calls[0][0] == ["AAA"]
    # Whole AAA history is on the new basis (no jump at the cache boundary)
    ratio = d["AAA"]["close"] / _bars("2024-01-01", "2026-12-03")["close"].iloc[-len(d["AAA"]):].values
    assert ratio.round(6).nunique() == 1


def test_failed_tickers_are_retried(setup):
    p = FakeProvider(fail_first={"BBB"})
    d = setup(p, "2026-12-02", ["AAA", "BBB"])
    assert "BBB" in d and len(p.calls) >= 2
