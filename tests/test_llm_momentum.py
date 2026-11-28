"""Offline checks for research.llm_momentum (no network, no API calls)."""

import numpy as np
import pandas as pd
import pytest

from research.llm_momentum import momentum_entrants, parse_score, score_with_claude


def test_parse_score_variants():
    assert parse_score('{"score": 0.4, "reason": "beat and raise"}') == {"score": 0.4, "reason": "beat and raise"}
    assert parse_score('Sure.\n{"score": 3, "reason": "x"}')["score"] == 1.0      # clipped
    assert parse_score('{"score": "high"} then {"score": -0.2, "reason": "r"}')["score"] == -0.2
    assert parse_score("no json here") is None


def test_momentum_entrants():
    days = pd.bdate_range("2024-01-01", periods=300)
    n = 10
    base = np.linspace(100, 110, 300)[:, None] * np.ones((1, n))
    closes = pd.DataFrame(base, index=days, columns=[f"T{i}" for i in range(n)])
    # T9 surges late: enters the top quintile only in the last week
    closes.loc[days[-26:-21], "T9"] = [130, 140, 150, 160, 170]
    closes.loc[days[-21]:, "T9"] = 170.0
    closes.loc[:, "T0"] = np.linspace(50, 200, 300)   # always the top momentum name
    assert momentum_entrants(closes, len(closes) - 1) == ["T9"]


class _Block:
    def __init__(self, text):
        self.type, self.text = "text", text


class _Resp:
    def __init__(self, text, stop="end_turn"):
        self.content, self.stop_reason, self.model = [_Block(text)], stop, "claude-opus-5-5"


class _FakeClient:
    def __init__(self, resp):
        self.calls = []
        outer = self

        class _M:
            def create(self, **kw):
                outer.calls.append(kw)
                return resp

        class _B:
            messages = _M()

        self.beta = _B()


def test_score_with_claude_request_and_refusal():
    pytest.importorskip("anthropic")
    c = _FakeClient(_Resp('{"score": 0.7, "reason": "guidance raised"}'))
    out = score_with_claude(c, "Acme Corp", "ACME", ["Acme raises guidance"])
    assert out["score"] == 0.7
    kw = c.calls[0]
    assert kw["model"] == "claude-opus-5-5" and kw["fallbacks"] == "default"
    assert kw["betas"] == ["server-side-fallback-2026-07-01"] and kw["output_config"] == {"effort": "low"}
    assert "Acme raises guidance" in kw["messages"][0]["content"]
    refused = score_with_claude(_FakeClient(_Resp("", stop="refusal")), "Acme Corp", "ACME", [])
    assert refused["score"] is None and refused["reason"] == "refusal"
