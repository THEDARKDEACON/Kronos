"""Tests for dashboard FastAPI."""

import pytest
from fastapi.testclient import TestClient

from dashboard_api.app import app


@pytest.fixture
def client():
    return TestClient(app)


def test_health(client):
    r = client.get("/api/v1/health")
    assert r.status_code == 200
    assert r.json()["status"] == "ok"


def test_live_empty_state(client):
    r = client.get("/api/v1/live")
    assert r.status_code == 200
    body = r.json()
    assert "provenance" in body
    assert "kpis" in body
    assert "holdings" in body
    assert "equity_history" in body
    assert isinstance(body["equity_history"], list)


def test_live_payload_json_serializable():
    import json

    from dashboard_api.live_payload import build_live_payload

    payload = build_live_payload()
    json.dumps(payload)


def test_live_websocket(client, monkeypatch):
    monkeypatch.setattr(
        "dashboard_api.app.build_live_payload",
        lambda: {"kpis": {}, "stream_ts": "2025-01-01T00:00:00Z"},
    )
    with client.websocket_connect("/api/v1/ws/live") as ws:
        msg = ws.receive_json()
        assert "kpis" in msg
        assert "stream_ts" in msg
        ws.close()


def test_halt_requires_key_when_configured(client, monkeypatch):
    monkeypatch.setenv("DASHBOARD_API_KEY", "secret")
    r = client.post("/api/v1/controls/halt", json={"reason": "test"})
    assert r.status_code == 401

    r = client.post(
        "/api/v1/controls/halt",
        json={"reason": "test"},
        headers={"X-Dashboard-Key": "secret"},
    )
    assert r.status_code == 200
    assert r.json()["halt_state"]["halted"] is True

    r = client.post(
        "/api/v1/controls/resume",
        headers={"X-Dashboard-Key": "secret"},
    )
    assert r.status_code == 200
    assert r.json()["halt_state"]["halted"] is False


def test_backtest_404_when_missing(client, monkeypatch):
    monkeypatch.setattr(
        "dashboard.live_data.load_backtest_results",
        lambda: None,
    )
    r = client.get("/api/v1/backtest")
    assert r.status_code == 404
