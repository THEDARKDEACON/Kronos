"""Mechanics of research.winrate constructions and evaluation."""

import math

import numpy as np
import pandas as pd
import pytest

import research.winrate as wr


def _snap(n=30, seed=0):
    rng = np.random.default_rng(seed)
    idx = [f"T{i:02d}" for i in range(n)]
    df = pd.DataFrame({
        "kronos": rng.standard_normal(n), "mom": rng.standard_normal(n),
        "mcap": rng.uniform(1, 100, n), "sector": ["Tech"] * (n // 2) + ["Energy"] * (n - n // 2),
    }, index=idx)
    df["k_pct"] = df["kronos"].rank(pct=True)
    df["m_pct"] = df["mom"].rank(pct=True)
    df["blend"] = df["k_pct"] + df["m_pct"]
    return df


def test_bucket_weights_match_cap_shares_and_sum_to_one():
    df = _snap()
    w = wr.w_bucketed(df)
    assert w.sum() == pytest.approx(1.0)
    b = wr.buckets(df)
    for key, idx in b.groupby(b).groups.items():
        held = [t for t in idx if t in w.index]
        assert sum(w[t] for t in held) == pytest.approx(df.loc[idx, "mcap"].sum() / df["mcap"].sum())
        assert len(held) == max(1, math.ceil(0.2 * len(idx)))
        # Picks are the bucket's best blend names
        best = df.loc[idx, "blend"].nlargest(len(held)).index
        assert set(held) == set(best)


def test_agreement_names_take_priority():
    df = _snap()
    w = wr.w_bucketed(df, q=0.2, agreement=True)
    agree = (df["k_pct"] >= 2 / 3) & (df["m_pct"] >= 2 / 3)
    b = wr.buckets(df)
    for key, idx in b.groupby(b).groups.items():
        held = [t for t in idx if t in w.index]
        a = [t for t in idx if agree[t]]
        if a:
            assert all(t in a for t in held[:min(len(a), len(held))]) or set(held) <= set(a) or set(a) <= set(held)


def test_baseline_is_equal_weight_top_quintile():
    df = _snap(n=50)
    w = wr.w_baseline(df)
    assert len(w) == 10 and w.sum() == pytest.approx(1.0)
    assert set(w.index) == set(df["blend"].nlargest(10).index)


def test_evaluate_arithmetic_on_toy_universe(monkeypatch):
    # Two names; A doubles over the test, B flat; benchmark flat.
    days = pd.bdate_range("2024-05-01", "2024-08-30")
    px = pd.DataFrame({"A": np.linspace(100, 200, len(days)), "B": 100.0}, index=days)
    bench = pd.Series(100.0, index=days)
    monkeypatch.setattr(wr, "mondays", lambda: list(pd.date_range("2024-06-03", "2024-08-26", freq="W-MON")))
    u = wr.Universe("toy", px, px * 0 + 1, bench, None, None, None)
    snap = pd.DataFrame({"blend": [2.0, 1.0]}, index=["A", "B"])
    monkeypatch.setattr(u, "snapshot", lambda d: snap)
    res = wr.evaluate(u, lambda df: pd.Series({"A": 1.0}), cost=0.001, starts=1)
    p = res["periods"]
    first = p.iloc[0]
    ia, ib = u.row(pd.Timestamp("2024-06-03")), u.row(pd.Timestamp("2024-07-01"))
    expect = px["A"].iloc[ib] / px["A"].iloc[ia] - 1
    assert first["net"] == pytest.approx(expect - 0.001)   # full initial buy costs 1 x 10 bps
    assert first["excess"] == pytest.approx(expect - 0.001)
    assert p.iloc[1]["turnover"] == pytest.approx(0.0)      # same single-name book: no trading
    assert res["stats"]["win"] == 1.0


def test_choose_design_rules():
    base = {"win": 0.53, "ir": 0.4, "ann_excess": 0.039}
    a_good = {"win": 0.60, "ir": 1.0, "ann_excess": 0.040}
    b10 = {"win": 0.58, "ir": 1.1, "ann_excess": 0.060}
    b20 = {"win": 0.61, "ir": 0.9, "ann_excess": 0.070}   # higher excess but IR < A: not eligible
    d = wr.choose_design({"baseline": base, "A": a_good, "B_q10": b10, "B_q20": b20})
    assert d["chosen"] == "B_q10"
    d = wr.choose_design({"baseline": base, "A": {**a_good, "ann_excess": 0.030}, "B_q10": b10, "B_q20": b20})
    assert d["chosen"] == "baseline"   # A failed the net-excess guardrail
    d = wr.choose_design({"baseline": base, "A": a_good, "B_q10": {**b10, "ann_excess": 0.035}, "B_q20": b20})
    assert d["chosen"] == "A"


def test_equal_within_bucket_keeps_bucket_weights():
    df = _snap()
    w = wr.w_bucketed(df, equal_within=True)
    assert w.sum() == pytest.approx(1.0)
    b = wr.buckets(df)
    for key, idx in b.groupby(b).groups.items():
        held = [t for t in idx if t in w.index]
        vals = [w[t] for t in held]
        assert max(vals) == pytest.approx(min(vals))   # equal inside the bucket
        assert sum(vals) == pytest.approx(df.loc[idx, "mcap"].sum() / df["mcap"].sum())


def test_walk_forward_never_trains_on_unfinished_labels():
    rng = np.random.default_rng(3)
    dates = list(pd.date_range("2024-01-01", periods=80, freq="W-MON"))
    rows = []
    for k, d in enumerate(dates[:-4]):
        f = pd.DataFrame(rng.standard_normal((20, len(wr.FEATURES))), columns=wr.FEATURES)
        f["y"] = rng.integers(0, 2, 20).astype(float)
        f["start"], f["end"] = d, dates[k + 4]
        rows.append(f)
    train = pd.concat(rows, ignore_index=True)
    seen = {}
    import sklearn.ensemble as se
    real_fit = se.HistGradientBoostingClassifier.fit

    def spy_fit(self, X, y):
        seen[len(seen)] = len(X)
        return real_fit(self, X, y)

    se.HistGradientBoostingClassifier.fit = spy_fit
    try:
        models = wr.walk_forward_models(train, dates)
    finally:
        se.HistGradientBoostingClassifier.fit = real_fit
    first = min(models)
    # At the first prediction date only labels that ended strictly before it were used
    n_avail = int((train["end"] < first).sum())
    assert seen[0] == n_avail
    assert train[train["end"] < first]["start"].nunique() >= wr.MIN_TRAIN_WEEKS
    # Refit cadence: distinct model objects change at most every 4 weeks
    ids = [id(models[d]) for d in sorted(models)]
    changes = sum(1 for a, b in zip(ids, ids[1:]) if a != b)
    assert changes <= len(ids) // wr.REFIT_WEEKS + 1
