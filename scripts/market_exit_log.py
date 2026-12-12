"""
Dry weekly log of the stage-17 market exit rule (research/PREREGISTRATION.md). Never trades: it has no
order code, and the paper book ignores it.

After each week's last close: S&P 500 more than 2% below its 200-day average -> OUT (T-bills), more than
2% above -> IN, otherwise no change. Each completed week is appended once to
$KRONOS_STATE_DIR/market_exit/signals.jsonl and never rewritten. A week logged after its trade session
has closed is marked late.

  .venv/bin/python scripts/market_exit_log.py            # log new weeks, then print the report
  .venv/bin/python scripts/market_exit_log.py --report   # report only

The report compares holding with following the rule since the first entry, for SPY and for the paper
account (read-only Alpaca history), with stage 17's trade timing and costs.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Dict, List

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from config.paths import STATE_DIR  # noqa: E402
from research import stage16 as s16  # noqa: E402
from research.stage17 import RULE, rule_targets, signal  # noqa: E402

OUT = STATE_DIR / "market_exit"
LOG = OUT / "signals.jsonl"


def closes(symbol: str, start: str, adjusted: bool, tries: int = 4) -> pd.Series:
    """Daily closes from yfinance; retries because the timer can fire before Wi-Fi is back after a wake."""
    import yfinance as yf
    for k in range(tries):
        df = yf.download(symbol, start=start, auto_adjust=adjusted, progress=False)
        if len(df):
            c = df["Close"]
            c = (c.iloc[:, 0] if hasattr(c, "columns") else c).dropna()
            c.index = pd.to_datetime(c.index).tz_localize(None)
            return c
        if k < tries - 1:
            time.sleep(60)
    raise RuntimeError(f"no {symbol} prices after {tries} tries")


def sessions(start, end) -> pd.Series:
    """NYSE sessions -> closing time (UTC)."""
    import pandas_market_calendars as mcal
    return mcal.get_calendar("NYSE").schedule(start_date=start, end_date=end)["market_close"]


def completed_weeks(cal: pd.Series, now: pd.Timestamp) -> List[pd.Timestamp]:
    """Last session of each week, for weeks whose last session has closed."""
    last = cal.groupby(cal.index.to_period("W")).tail(1)
    return list(last[last <= now].index)


def step(on: bool, close: float, avg: float) -> bool:
    if on and close < avg * (1 - RULE["sell"]):
        return False
    if not on and close > avg * (1 + RULE["buy"]):
        return True
    return on


def new_entries(spx: pd.Series, cal: pd.Series, log: List[Dict], now: pd.Timestamp) -> List[Dict]:
    """Entries for completed weeks not in the log yet. An empty log starts with the latest completed week."""
    weeks = completed_weeks(cal, now)
    if log:
        weeks = [w for w in weeks if w > pd.Timestamp(log[-1]["week_end"])]
        on = log[-1]["state"] == "IN"
    else:
        weeks = weeks[-1:]
        before = signal(spx.loc[spx.index < weeks[0]], **RULE)
        on = bool(before.iloc[-1])
    out = []
    for w in weeks:
        need = cal.index[cal.index <= w][-RULE["window"]:]
        missing = need.difference(spx.index)
        if len(need) < RULE["window"] or len(missing):
            raise RuntimeError(f"^GSPC incomplete for the {w.date()} check: missing {[str(d.date()) for d in missing[:5]]}")
        close, avg = float(spx[w]), float(spx[need].mean())
        was, on = on, step(on, close, avg)
        trade = cal.index[cal.index > w][0]
        out.append({"week_end": str(w.date()), "close": round(close, 2), "avg200": round(avg, 2),
                    "gap": round(close / avg - 1, 5), "state": "IN" if on else "OUT",
                    "action": "HOLD" if on == was else "BUY" if on else "SELL", "trade_session": str(trade.date()),
                    "late": bool(now > cal[trade]), "logged_at": now.isoformat(timespec="seconds")})
    return out


def read_log() -> List[Dict]:
    return [json.loads(x) for x in LOG.read_text().splitlines() if x.strip()] if LOG.exists() else []


def follow(level: pd.Series, bills: pd.Series, log: List[Dict]) -> Dict:
    """Hold vs follow the logged rule, both from the close of the first entry's trade session."""
    idx = level.index
    sig = pd.Series([e["state"] == "IN" for e in log], index=pd.to_datetime([e["week_end"] for e in log]))
    sig = sig[sig.index.isin(idx)]
    if sig.empty or sig.index[0] != pd.Timestamp(log[0]["week_end"]) or idx[-1] <= sig.index[0]:
        return {}
    px, cash = level.to_frame("STOCK"), bills.reindex(idx).ffill().fillna(0.0)
    tgt = rule_targets(sig, idx, sig.index[0])
    full = pd.DataFrame({"STOCK": [1.0]}, index=[sig.index[0]])
    res = {}
    for name, t in (("hold", full), ("rule", tgt)):
        nav = s16.simulate(px, cash, t)
        res[name] = {"return": float(nav.iloc[-1] / nav.iloc[0] - 1), "max_dd": s16.max_drawdown(nav)}
    return {"since": str(nav.index[0].date()), "to": str(nav.index[-1].date()), "sessions": len(nav) - 1, **res}


def report(log: List[Dict]) -> str:
    e = log[-1]
    md = ["# Market exit rule: dry log (stage 17)", "",
          f"**{e['state']}** at the {e['week_end']} check: S&P 500 {e['close']:,.0f}, {e['gap']:+.1%} vs its 200-day average "
          f"({e['avg200']:,.0f}). Sells below {e['avg200'] * (1 - RULE['sell']):,.0f}, buys above {e['avg200'] * (1 + RULE['buy']):,.0f}.",
          "Dry: no orders are placed and the paper book ignores this.", "",
          "| Compared since the log began | Period | Hold | Follow the rule | Max drawdown, hold | Max drawdown, rule |", "|---|---|---|---|---|---|"]
    first = pd.Timestamp(log[0]["week_end"])
    start = str((first - pd.Timedelta(days=10)).date())
    bills = closes("^IRX", start, False).shift(1) / 100 / 252

    def paper() -> pd.Series:
        from scripts.paper_report import alpaca_equity
        return alpaca_equity(str(first.date()))

    for name, get in (("SPY", lambda: closes("SPY", start, True)), ("Paper account", paper)):
        try:
            r = follow(get(), bills, log)
        except Exception as exc:  # noqa: BLE001 — the signal log matters more than this comparison
            md.append(f"| {name} | unavailable ({type(exc).__name__}) | | | | |")
            continue
        if not r or not r["sessions"]:
            md.append(f"| {name} | starts at the {log[0]['trade_session']} close | | | | |")
        else:
            md.append(f"| {name} | {r['since']}..{r['to']} | {r['hold']['return']:+.2%} | {r['rule']['return']:+.2%} | "
                      f"{r['hold']['max_dd']:.1%} | {r['rule']['max_dd']:.1%} |")
    md += ["", "| Week end | Close | 200-day avg | Gap | State | Action | Would trade | Late |", "|---|---|---|---|---|---|---|---|"]
    md += [f"| {x['week_end']} | {x['close']:,.0f} | {x['avg200']:,.0f} | {x['gap']:+.1%} | {x['state']} | {x['action']} | "
           f"{x['trade_session'] if x['action'] != 'HOLD' else '—'} | {'yes' if x['late'] else ''} |" for x in reversed(log)]
    return "\n".join(md) + "\n"


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[1])
    ap.add_argument("--report", action="store_true", help="print the report without logging")
    a = ap.parse_args()
    log = read_log()
    if not a.report:
        now = pd.Timestamp.now(tz="UTC")
        cal = sessions("2000-01-01", now.date() + pd.Timedelta(days=14))
        added = new_entries(closes("^GSPC", "2000-01-01", False), cal, log, now)
        if added:
            OUT.mkdir(parents=True, exist_ok=True)
            with LOG.open("a") as f:
                f.writelines(json.dumps(e) + "\n" for e in added)
            log += added
        print(f"{now.isoformat(timespec='seconds')} logged {len(added)} week(s)")
    if not log:
        raise SystemExit("no entries yet")
    text = report(log)
    (OUT / "report.md").write_text(text)
    print(text)


if __name__ == "__main__":
    main()
