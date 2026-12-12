import numpy as np
import pandas as pd
import pytest

from research.stage17 import RULE, signal
from scripts import market_exit_log as m


@pytest.fixture(scope="module")
def market():
    cal = m.sessions("2020-01-01", "2023-12-31")
    r = np.random.default_rng(3).normal(0.0002, 0.012, len(cal))
    return pd.Series(100 * np.cumprod(1 + r), index=cal.index), cal


def at(day, hour=22):
    return pd.Timestamp(f"{day} {hour}:00", tz="UTC")


def test_week_by_week_log_matches_the_tested_rule(market):
    spx, cal = market
    log = []
    for d in pd.date_range("2021-06-05", "2023-12-16", freq="W-SAT"):
        log += m.new_entries(spx.loc[:d], cal, log, d.tz_localize("UTC"))
    want = signal(spx, **RULE)
    assert len(log) > 100 and {"BUY", "SELL"} <= {e["action"] for e in log}
    assert all((e["state"] == "IN") == want[pd.Timestamp(e["week_end"])] for e in log)
    assert not any(e["late"] for e in log)


def test_waits_for_the_week_to_close_and_logs_once(market):
    spx, cal = market
    log = m.new_entries(spx, cal, [], at("2022-06-10", 12))       # Friday, before the close
    assert [e["week_end"] for e in log] == ["2022-06-03"]
    log += m.new_entries(spx, cal, log, at("2022-06-10", 22))
    assert [e["week_end"] for e in log] == ["2022-06-03", "2022-06-10"]
    assert m.new_entries(spx, cal, log, at("2022-06-12")) == []


def test_holiday_weeks_use_the_real_last_and_next_sessions(market):
    spx, cal = market
    e = m.new_entries(spx, cal, [], at("2022-04-16"))[0]           # Good Friday 2022-04-15
    assert e["week_end"] == "2022-04-14" and e["trade_session"] == "2022-04-18"


def test_missed_weeks_are_caught_up_and_marked_late(market):
    spx, cal = market
    log = m.new_entries(spx, cal, [], at("2022-06-04"))
    more = m.new_entries(spx, cal, log, at("2022-06-25"))
    assert [(e["week_end"], e["late"]) for e in more] == [("2022-06-10", True), ("2022-06-17", True), ("2022-06-24", False)]


def test_missing_price_stops_instead_of_logging(market):
    spx, cal = market
    with pytest.raises(RuntimeError, match="2022-06-03"):
        m.new_entries(spx.drop(pd.Timestamp("2022-06-03")), cal, [], at("2022-06-04"))


def test_follow_starts_at_the_trade_close_and_sits_in_bills_when_out(market):
    spx, _ = market
    level = spx.loc["2022-06-03":"2022-07-29"]
    log = [{"week_end": "2022-06-03", "state": "OUT"}, {"week_end": "2022-06-10", "state": "OUT"}]
    r = m.follow(level, pd.Series(0.0001, index=level.index), log)
    assert r["since"] == "2022-06-06"
    assert r["rule"]["return"] == pytest.approx(1.0001 ** r["sessions"] - 1)
    # The simulator funds the 5 bps purchase cost with a tiny negative T-bill balance
    assert r["hold"]["return"] == pytest.approx(level.iloc[-1] / level.iloc[1] - 1, abs=1e-4)
    assert m.follow(level.iloc[:1], pd.Series(0.0, index=level.index), log) == {}
