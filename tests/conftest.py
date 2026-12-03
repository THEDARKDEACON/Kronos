"""Shared fixtures — isolate KRONOS_STATE_DIR to tmp_path."""

from __future__ import annotations

import os

import pytest


@pytest.fixture(autouse=True)
def _isolate_state_dir(tmp_path, monkeypatch):
    state = tmp_path / "state"
    state.mkdir()
    monkeypatch.setenv("KRONOS_STATE_DIR", str(state))
    # Clear cached config / paths that may have been imported
    try:
        import config.paths as paths
        monkeypatch.setattr(paths, "STATE_DIR", state)
        monkeypatch.setattr(paths, "CACHE_DIR", state / "cache")
        monkeypatch.setattr(paths, "IC_DIR", state / "ic")
        monkeypatch.setattr(paths, "SIGNALS_PANEL_DIR", state / "signals" / "panel")
        monkeypatch.setattr(paths, "ARCHIVE_DIR", state / "archive")
        monkeypatch.setattr(paths, "RUNS_DIR", state / "runs")
        monkeypatch.setattr(paths, "EXPERIMENTS_DIR", state / "experiments")
        monkeypatch.setattr(paths, "AUDIT_DIR", state / "audit")
    except Exception:
        pass
    # Modules that copied paths at import time would otherwise write to the
    # real state/ (halt state, audit log, kill switch).
    cache = state / "cache"
    try:
        import dashboard.state as ds
        monkeypatch.setattr(ds, "CACHE_DIR", cache)
        monkeypatch.setattr(ds, "AUDIT_DIR", state / "audit")
        for name in ("MANIFEST_PATH", "PIPELINE_STATUS_PATH", "SNAPSHOT_PATH",
                     "HALT_STATE_PATH", "ENSEMBLE_WEIGHTS_PATH", "LATEST_NEWS_PATH"):
            monkeypatch.setattr(ds, name, cache / getattr(ds, name).name)
    except Exception:
        pass
    try:
        import dashboard.live_data as ld   # equity series from Alpaca: never write the real file
        monkeypatch.setattr(ld, "CACHE_DIR", cache)
        monkeypatch.setattr(ld, "EQUITY_HISTORY_PATH", cache / "equity_history.json")
    except Exception:
        pass
    try:
        import risk.pre_trade as pt
        monkeypatch.setattr(pt, "KILL_SWITCH_FILE", state / "KILL_SWITCH")
    except Exception:
        pass
    # Existing pipeline tests exercise the Kronos/ensemble path with short
    # synthetic histories; blend-mode tests opt in explicitly.
    monkeypatch.setenv("SIGNAL_MODE", "kronos")
    try:
        from config.loader import clear_config_cache
        clear_config_cache()
    except Exception:
        pass
    try:
        from research.ic_tracker import set_ic_context
        set_ic_context("test")
    except Exception:
        pass
    yield state
