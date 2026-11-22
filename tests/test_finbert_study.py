"""Timing and statistics checks for research.finbert_study (no look-ahead)."""

import numpy as np
import pandas as pd
import pytest

from research.finbert_study import _mean_test, _rank_resid, _week_tone


def _filings(rows):
    f = pd.DataFrame(rows, columns=["ticker", "accepted", "items", "tone"])
    acc = pd.to_datetime(f["accepted"], utc=True).dt.tz_convert("America/New_York")
    eff = acc.dt.normalize() + pd.to_timedelta((acc.dt.hour >= 16).astype(int), unit="D")
    f["eff_day"] = eff.dt.tz_localize(None)
    f["is_202"] = f["items"].str.contains("2.02", regex=False)
    return f


def test_after_close_release_rolls_to_next_day():
    # Monday 2026-11-02. 20:05 UTC = 15:05 ET (EST): counts for Monday.
    # 21:05 UTC = 16:05 ET: after the close, so not usable for Monday's signal.
    f = _filings([
        ("AAA", "2026-11-02T20:05:00.000Z", "2.02,9.01", 0.5),
        ("BBB", "2026-11-02T21:05:00.000Z", "2.02,9.01", 0.7),
    ])
    monday = pd.Timestamp("2026-11-02")
    tone = _week_tone(f, monday, 7, True)
    assert list(tone.index) == ["AAA"]
    # BBB is picked up by next Monday's signal
    assert "BBB" in _week_tone(f, monday + pd.Timedelta(days=7), 7, True).index


def test_window_bounds_and_most_recent_filing_wins():
    f = _filings([
        ("AAA", "2026-10-26T12:00:00.000Z", "2.02", 0.9),   # exactly 7 days before: excluded
        ("BBB", "2026-10-27T12:00:00.000Z", "2.02", -0.2),
        ("BBB", "2026-10-30T12:00:00.000Z", "2.02", 0.4),   # later filing wins
        ("CCC", "2026-10-30T12:00:00.000Z", "8.01", 0.3),   # not an earnings release
    ])
    t = _week_tone(f, pd.Timestamp("2026-11-02"), 7, True)
    assert t.to_dict() == {"BBB": 0.4}
    assert "CCC" in _week_tone(f, pd.Timestamp("2026-11-02"), 7, False).index


def test_rank_resid_removes_factor_exposure():
    rng = np.random.default_rng(0)
    n = 400
    x = pd.Series(rng.standard_normal(n), index=[f"T{i}" for i in range(n)])
    y = x + 0.1 * rng.standard_normal(n)  # almost all explained by x
    r = _rank_resid(y, x.rename("x").to_frame())
    assert abs(r.corr(x.rank(pct=True))) < 0.05


def test_mean_test_iid():
    rng = np.random.default_rng(1)
    y = pd.Series(0.02 + 0.1 * rng.standard_normal(3000))
    r = _mean_test(y)
    assert r["mean"] == pytest.approx(0.02, abs=0.005)
    assert r["se"] == pytest.approx(0.1 / np.sqrt(3000), rel=0.2)


def test_pick_document_by_declared_type_and_strip_wrappers():
    from research.sec_filings import _pick_document, extract_sentences

    index_html = """<table class="tableFile">
      <tr><th>Seq</th><th>Description</th><th>Document</th><th>Type</th><th>Size</th></tr>
      <tr><td>1</td><td>8-K</td><td><a>aes-20240502.htm</a> iXBRL</td><td>8-K</td><td>36580</td></tr>
      <tr><td>2</td><td>Press release</td><td><a>q12024earningsreleaseexs.htm</a></td><td>EX-99.1</td><td>366344</td></tr>
      <tr><td>3</td><td>Slides</td><td><a>slides.htm</a></td><td>EX-99.2</td><td>1</td></tr>
    </table>"""
    assert _pick_document(index_html, "aes-20240502.htm") == "q12024earningsreleaseexs.htm"
    assert _pick_document("<table class='tableFile'></table>", "primary.htm") == "primary.htm"

    html = ("<html><body><div style='display: none'><ix:header>aes-20240502 0000874761 false "
            "us-gaap CommonStockMember dei Document Type Period End</ix:header></div>"
            "EX-99.1 2 q1.htm EX-99.1 Document The company reported record revenue growth across all of its segments.</body></html>")
    assert extract_sentences(html) == ["The company reported record revenue growth across all of its segments."]
