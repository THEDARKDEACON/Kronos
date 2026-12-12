"""The scorecard must use one equity source: Alpaca's daily history and its live equity differ when a
position cannot be traded. Figures are made up."""

import pandas as pd
import pytest

from scripts import paper_report as p

HISTORY = {"2026-12-09": 100_700.0, "2026-12-10": 100_040.0, "2026-12-11": 100_000.0}
LIVE = 98_260.0


class FakeAlpaca:
    def __init__(self, history):
        self.history, self.urls = history, []

    def get(self, url, **_):
        self.urls.append(url)
        stamps = [int(pd.Timestamp(f"{d} 20:00", tz="America/New_York").timestamp()) for d in self.history]
        body = ({"timestamp": stamps, "equity": list(self.history.values())} if "history" in url
                else {"equity": str(LIVE)})
        return type("R", (), {"json": lambda s: body, "raise_for_status": lambda s: None})()


@pytest.fixture
def alpaca(monkeypatch):
    monkeypatch.setenv("ALPACA_API_KEY", "x")
    monkeypatch.setenv("ALPACA_SECRET_KEY", "x")

    def use(history, now):
        fake = FakeAlpaca(history)
        monkeypatch.setattr(p.requests, "get", fake.get)
        monkeypatch.setattr(p, "_now", lambda: pd.Timestamp(now, tz="America/New_York"))
        return fake

    return use


def test_unfinalised_session_does_not_show_a_false_drop(alpaca):
    fake = alpaca({d: v for d, v in HISTORY.items() if d != "2026-12-11"}, "2026-12-11 18:00")
    eq = p.alpaca_equity("2026-12-09")
    assert eq.index[-1] == pd.Timestamp("2026-12-10")
    assert eq.pct_change().min() > -0.01                     # mixing in live equity showed -1.8%
    assert all("history" in u for u in fake.urls)            # live equity is never read
    assert p.pending_session(eq) == pd.Timestamp("2026-12-11")


def test_finalised_session_is_included(alpaca):
    alpaca(HISTORY, "2026-12-12 12:00")                      # Saturday
    eq = p.alpaca_equity("2026-12-09")
    assert eq.tolist() == list(HISTORY.values())
    assert p.pending_session(eq) is None


def test_session_still_trading_is_left_out(alpaca):
    alpaca({**HISTORY, "2026-12-14": LIVE}, "2026-12-14 15:45")
    eq = p.alpaca_equity("2026-12-09")
    assert eq.index[-1] == pd.Timestamp("2026-12-11")
    assert p.pending_session(eq) is None                     # Monday has not closed yet


def test_since_and_empty_history(alpaca):
    alpaca(HISTORY, "2026-12-12 12:00")
    assert p.alpaca_equity("2026-12-11").index.tolist() == [pd.Timestamp("2026-12-11")]
    alpaca({}, "2026-12-12 12:00")
    assert p.alpaca_equity("2026-12-11").empty
