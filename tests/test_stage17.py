import numpy as np
import pandas as pd
import pytest

from research import stage16 as s16
from research import stage17 as s

IDX = pd.bdate_range("2000-01-03", periods=900)


def path(*legs):
    """Price path from (sessions, daily return) legs."""
    r = np.concatenate([np.full(n, x) for n, x in legs])
    return pd.Series(100 * np.cumprod(1 + r), index=IDX[:len(r)])


CRASH = path((300, 0.0005), (80, -0.006), (300, 0.004))


def test_signal_sells_and_buys_back_outside_the_buffer():
    sig = s.signal(CRASH, **s.RULE)
    flips = sig[sig != sig.shift(1, fill_value=True)]
    assert list(flips) == [False, True]
    avg = CRASH.rolling(200).mean()
    sell, buy = flips.index
    assert CRASH[sell] < 0.98 * avg[sell] and CRASH[buy] > 1.02 * avg[buy]
    inside = sig.index[(sig.index > sell) & (sig.index < buy)]
    assert (CRASH[inside] <= 1.02 * avg[inside]).all()


def test_signal_ignores_future_prices():
    later = CRASH.copy()
    later.iloc[400:] *= 3
    cut = IDX[398]
    a, b = s.signal(CRASH, **s.RULE), s.signal(later, **s.RULE)
    ends = a.index[a.index <= cut][:-1]
    pd.testing.assert_series_equal(a.loc[ends], b.loc[ends])


def test_sales_trade_next_session_and_purchases_in_halves():
    sig = s.signal(CRASH, **s.RULE)
    tgt = s.rule_targets(sig, CRASH.index, CRASH.index[210])["STOCK"]
    assert list(tgt) == [1.0, 0.0, 0.5, 1.0]
    assert CRASH.index.get_loc(tgt.index[3]) == CRASH.index.get_loc(tgt.index[2]) + 1
    cash = pd.Series(0.0, index=CRASH.index)
    nav = s16.simulate(CRASH.to_frame("STOCK"), cash, tgt.to_frame("STOCK"), cost=0.0)
    r, m = nav.pct_change(), CRASH.pct_change()
    i = CRASH.index.get_loc(tgt.index[1])
    assert r.iloc[r.index.get_loc(CRASH.index[i + 1])] == pytest.approx(m.iloc[i + 1])   # still held on the trade day
    assert r.loc[CRASH.index[i + 2]] == pytest.approx(0)                                  # out from the next one
    j = CRASH.index.get_loc(tgt.index[2])
    assert r.loc[CRASH.index[j + 2]] == pytest.approx(0.5 * m.iloc[j + 2])
    assert r.loc[CRASH.index[j + 3]] == pytest.approx(m.iloc[j + 3])


def test_fixed_mix_matches_the_rule_average_share():
    cash = pd.Series(0.0, index=CRASH.index)
    r = s.run(CRASH.to_frame("STOCK"), cash, CRASH, (str(IDX[220].date()), str(CRASH.index[-1].date())), s.RULE, cost=0.0)
    assert 0 < r["avg_share"] < 1 and r["exits"] == 1 and r["round_trips"] == 1
    days = len(r["navs"]["RULE"])
    out = (r["navs"]["RULE"].pct_change().iloc[1:].abs() < 1e-12).sum()
    assert r["avg_share"] == pytest.approx(1 - (out + 0.5) / (days - 1), abs=2 / days)
    assert {len(v) for v in r["navs"].values()} == {days}
