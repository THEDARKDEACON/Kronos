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
    except Exception:
        pass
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
