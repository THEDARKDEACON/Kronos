import numpy as np
import pandas as pd
import pytest

from research import stage16 as s


@pytest.fixture
def market():
    idx = pd.bdate_range("2005-12-01", "2009-12-31")
    rng = np.random.default_rng(0)
    px = pd.DataFrame(100 * np.exp(np.cumsum(rng.normal(0, 0.01, (len(idx), len(s.ETFS))), axis=0)), index=idx, columns=s.ETFS)
    return px, pd.Series(0.0001, index=idx)


def test_signal_ignores_future_prices(market):
    px, _ = market
    cut = s.month_ends(px)[30]
    later = px.copy()
    later.loc[later.index > cut] *= 5
    pd.testing.assert_frame_equal(s.trend_on(px).loc[:cut], s.trend_on(later).loc[:cut])


def test_trade_waits_for_next_session(market):
    px, cash = market
    w = s.sleeve_weights(px, "bills", 1.0, 0.0).iloc[:1]
    nav = s.simulate(px, cash, w, cost=0.0)
    signal = px.index.get_loc(w.index[0])
    assert nav.index[0] == px.index[signal + 1]
    assert nav.iloc[-1] == pytest.approx(px["SPY"].iloc[-1] / px["SPY"].iloc[signal + 1])


def test_cash_only_earns_bill_rate_with_zero_excess(market):
    px, cash = market
    nav = s.simulate(px, cash, s.sleeve_weights(px, "bills", 0.0, 1.0))
    assert nav.iloc[-1] == pytest.approx(1.0001 ** (len(nav) - 1))
    assert np.allclose(s.monthly_excess(nav, cash), 0)


def test_costs_reduce_nav_and_weights_sum(market):
    px, cash = market
    w = s.sleeve_weights(px, "static", 0.8, 0.2)
    assert np.allclose(w.sum(axis=1), 1.0)
    first = s.simulate(px, cash, w, cost=0.01)
    assert first.iloc[0] == pytest.approx(0.99)
    assert first.iloc[-1] < s.simulate(px, cash, w, cost=0.0).iloc[-1]


def test_max_drawdown():
    assert s.max_drawdown(pd.Series([1.0, 2.0, 1.0, 3.0])) == pytest.approx(-0.5)
