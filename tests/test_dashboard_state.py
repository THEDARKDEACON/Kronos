"""Tests for dashboard state contracts."""

import json

import pandas as pd
import pytest

from dashboard.state import (
    CACHE_DIR,
    HALT_STATE_PATH,
    MANIFEST_PATH,
    SNAPSHOT_PATH,
    append_audit,
    build_run_id,
    clear_manual_halt,
    collect_run_config,
    config_hash,
    create_run_manifest,
    finalize_run_manifest,
    is_trading_halted,
    load_halt_state,
    load_provenance_bar,
    save_run_manifest,
    save_latest_news,
    save_snapshot,
    set_manual_halt,
)


@pytest.fixture
def isolated_cache(tmp_path, monkeypatch):
    cache = tmp_path / "cache"
    audit = tmp_path / "audit"
    cache.mkdir()
    audit.mkdir()
    monkeypatch.setattr("dashboard.state.CACHE_DIR", cache)
    monkeypatch.setattr("dashboard.state.AUDIT_DIR", audit)
    monkeypatch.setattr("dashboard.state.MANIFEST_PATH", cache / "run_manifest.json")
    monkeypatch.setattr("dashboard.state.SNAPSHOT_PATH", cache / "latest_snapshot.json")
    monkeypatch.setattr("dashboard.state.HALT_STATE_PATH", cache / "halt_state.json")
    return cache


def test_build_run_id_unique():
    a = build_run_id()
    b = build_run_id()
    assert a.startswith("run_")
    assert a != b


def test_run_manifest_roundtrip(isolated_cache):
    run_id = build_run_id()
    manifest = create_run_manifest(run_id=run_id, as_of_date="2024-06-01")
    save_run_manifest(manifest)
    finalize_run_manifest(run_id, success=True)

    with open(isolated_cache / "run_manifest.json") as f:
        data = json.load(f)
    assert data["run_id"] == run_id
    assert data["status"] == "completed"
    assert data["config_hash"] == config_hash(collect_run_config())


def test_manual_halt_blocks_trading(isolated_cache):
    set_manual_halt("test halt")
    halted, reason, status = is_trading_halted(regime_halt=False)
    assert halted is True
    assert status == "halted_manual"
    assert "test halt" in reason

    clear_manual_halt()
    halted, _, status = is_trading_halted(regime_halt=False)
    assert halted is False


def test_save_snapshot_trading_status(isolated_cache, monkeypatch):
    monkeypatch.setenv("KRONOS_MODE", "paper")
    portfolio = pd.DataFrame(
        {"Weight": [0.6, 0.4], "Sector": ["Tech", "Tech"]},
        index=["AAPL", "MSFT"],
    )
    signals = pd.DataFrame({"Predicted_Return": [0.05, 0.02]}, index=["AAPL", "MSFT"])

    snap = save_snapshot(
        run_id="run_test",
        portfolio=portfolio,
        signals=signals,
        macro_regime="risk_on",
        should_halt=False,
        halt_reason="",
        risk_adjustments={"vix": 18.2, "exposure_multiplier": 0.85},
        execution_report=None,
        ensemble_weights={"kronos": 0.5, "sentiment": 0.3, "macro": 0.2},
        provenance={"data_vendor": "yfinance"},
    )

    assert snap["trading_status"] == "active"
    assert snap["regime"]["vix"] == 18.2
    assert (isolated_cache / "latest_snapshot.json").exists()


def test_append_audit(isolated_cache):
    append_audit("test_action", {"foo": "bar"})
    lines = (isolated_cache.parent / "audit" / "audit.jsonl").read_text().strip().splitlines()
    assert len(lines) == 1
    entry = json.loads(lines[0])
    assert entry["action"] == "test_action"


def test_provenance_bar(isolated_cache):
    run_id = build_run_id()
    save_run_manifest(create_run_manifest(run_id=run_id))
    prov = load_provenance_bar()
    assert prov["run_id"] == run_id


def test_save_latest_news(isolated_cache, monkeypatch):
    from dashboard.state import LATEST_NEWS_PATH

    monkeypatch.setattr("dashboard.state.LATEST_NEWS_PATH", isolated_cache / "latest_news.json")
    save_latest_news([{"ticker": "MSFT", "title": "Cloud growth", "score": 0.2}])
    with open(isolated_cache / "latest_news.json") as f:
        data = json.load(f)
    assert len(data["articles"]) == 1
    assert data["articles"][0]["ticker"] == "MSFT"
