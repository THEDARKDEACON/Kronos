"""
Paper-run scorecard vs SPY, measured from the first filled strategy run (2026-12-10)
rather than live_ic.paper_start_date: week 1 (2026-12-03..10) placed no strategy trades.

  .venv/bin/python scripts/paper_report.py [--since 2026-12-10]

Read-only: Alpaca account history (paper) and SPY closes; prints daily and cumulative
returns, excess vs SPY, drawdown, and the live-IC gate status.
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

import pandas as pd
import requests

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
FIRST_FILL = "2026-12-10"


def _now() -> pd.Timestamp:
    return pd.Timestamp.now(tz="America/New_York")


def _last_closed_session() -> pd.Timestamp:
    import pandas_market_calendars as mcal
    now = _now()
    sched = mcal.get_calendar("NYSE").schedule(start_date=now.date() - pd.Timedelta(days=10), end_date=now.date())
    return pd.Timestamp(sched.index[sched["market_close"] <= now.tz_convert("UTC")][-1].date())


def alpaca_equity(since: str) -> pd.Series:
    """
    Closing equity per session from Alpaca's daily history, closed sessions only.

    Never mixed with the account's live equity: the two differ while a position cannot be traded
    (e.g. a short in an inactive asset), so filling the latest session from
    live equity showed a false drop. A session Alpaca has not finalised is left out instead.
    """
    from dotenv import load_dotenv
    load_dotenv(ROOT / ".env")
    h = {"APCA-API-KEY-ID": os.environ["ALPACA_API_KEY"], "APCA-API-SECRET-KEY": os.environ["ALPACA_SECRET_KEY"]}
    r = requests.get("https://paper-api.alpaca.markets/v2/account/portfolio/history", headers=h,
                     params={"start": f"{since}T00:00:00Z", "timeframe": "1D"}, timeout=30)
    r.raise_for_status()
    j = r.json()
    # Daily bars are stamped 20:00 New York time of the session they close
    idx = [pd.Timestamp(t, unit="s", tz="UTC").tz_convert("America/New_York").date() for t in j["timestamp"]]
    s = pd.Series(j["equity"], index=pd.DatetimeIndex(idx), dtype=float).dropna().sort_index()
    return s[(s > 0) & (s.index >= pd.Timestamp(since)) & (s.index <= _last_closed_session())]


def pending_session(equity: pd.Series) -> pd.Timestamp | None:
    """The last closed session if Alpaca has not finalised it yet, else None."""
    last = _last_closed_session()
    return last if equity.empty or equity.index[-1] < last else None


def spy_close(start, end) -> pd.Series:
    import yfinance as yf
    df = yf.download("SPY", start=start, end=end + pd.Timedelta(days=1), progress=False, auto_adjust=True)
    c = df["Close"]
    c = c.iloc[:, 0] if hasattr(c, "columns") else c
    c.index = pd.to_datetime(c.index).tz_localize(None)
    return c


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--since", default=FIRST_FILL, help="baseline close (first filled run's session)")
    a = ap.parse_args()
    eq = alpaca_equity(a.since)
    pending = pending_session(eq)
    if eq.empty:
        raise SystemExit(f"No finalised equity since {a.since} yet; try again later")
    if pending is not None:
        print(f"Note: Alpaca has not finalised {pending.date()} yet; shown through {eq.index[-1].date()}.\n")
    spy = spy_close(eq.index[0], eq.index[-1]).reindex(eq.index).ffill()
    df = pd.DataFrame({"equity": eq, "spy": spy}).dropna()
    df["book"] = df["equity"] / df["equity"].iloc[0] - 1
    df["spy_ret"] = df["spy"] / df["spy"].iloc[0] - 1
    df["excess"] = df["book"] - df["spy_ret"]
    rel = (df["equity"] / df["spy"])
    df["rel_dd"] = rel / rel.cummax() - 1
    print(f"Paper book since the {a.since} close ({len(df) - 1} sessions)\n")
    print(df[["equity", "book", "spy_ret", "excess", "rel_dd"]].to_string(
        formatters={"equity": "{:,.0f}".format, "book": "{:+.2%}".format, "spy_ret": "{:+.2%}".format,
                    "excess": "{:+.2%}".format, "rel_dd": "{:+.2%}".format}))
    days = (df.index[-1] - df.index[0]).days
    print(f"\nCumulative: book {df['book'].iloc[-1]:+.2%}, SPY {df['spy_ret'].iloc[-1]:+.2%}, "
          f"excess {df['excess'].iloc[-1]:+.2%} over {days} days. "
          "Backtest expectation ~+3.3% p.a. excess (relative ladder), win 54% of 4-week periods.")
    try:
        import yaml
        from research.ic_tracker import load_ic_summary
        from research.live_ic import evaluate_live_ic
        gates = yaml.safe_load((ROOT / "config" / "go_live.yaml").read_text()) or {}
        r = evaluate_live_ic(load_ic_summary(context="production"), gates.get("live_ic", {}))
        print(f"Live IC gate: {r['status']}, {r['n_weeks']} weeks, mean {r['mean_ic']}")
    except Exception as exc:
        print(f"Live IC gate: unavailable ({exc})")
    print("\nNote: until the turnover limiter finishes the build and the July legacy positions are gone, "
          "the book is not yet the strategy's full target.")


if __name__ == "__main__":
    main()
