"""KRONOS_UNIVERSE=sp1500 builds S&P 500 + 400 + 600 without touching the network in tests."""

import pandas as pd
import pytest

import data.ingestion as ing


@pytest.fixture
def stub_lists(monkeypatch):
    monkeypatch.setattr(ing, "_get_sp500", lambda as_of=None: pd.DataFrame(
        {"Ticker": ["AAPL", "MSFT", "AA"], "Sector": ["Information Technology"] * 2 + ["Materials"]}))
    lists = {"sp400": pd.DataFrame({"Ticker": ["AA", "ACM"], "Sector": ["Materials", "Industrials"]}),
             "sp600": pd.DataFrame({"Ticker": ["AAON", "ABG"], "Sector": ["Industrials", "Consumer Discretionary"]})}
    monkeypatch.setattr(ing, "_wiki_constituents", lambda key, d: lists[key])


def test_default_is_sp500(stub_lists, monkeypatch):
    monkeypatch.delenv("KRONOS_UNIVERSE", raising=False)
    assert ing.get_universe()["Ticker"].tolist() == ["AAPL", "MSFT", "AA"]


def test_sp1500_combines_and_dedupes(stub_lists, monkeypatch):
    monkeypatch.setenv("KRONOS_UNIVERSE", "sp1500")
    u = ing.get_universe()
    assert u["Ticker"].tolist() == ["AAPL", "MSFT", "AA", "ACM", "AAON", "ABG"]
    assert u.set_index("Ticker").loc["AA", "Index"] == "sp500"     # S&P 500 membership wins
    assert set(u["Index"]) == {"sp500", "sp400", "sp600"}


def test_sp1500_refuses_historical_dates(stub_lists, monkeypatch):
    monkeypatch.setenv("KRONOS_UNIVERSE", "sp1500")
    with pytest.raises(ValueError, match="forward-only"):
        ing.get_universe(as_of_date="2025-01-02")


def test_unknown_universe_rejected(stub_lists, monkeypatch):
    monkeypatch.setenv("KRONOS_UNIVERSE", "russell2000")
    with pytest.raises(ValueError, match="Unknown KRONOS_UNIVERSE"):
        ing.get_universe()
