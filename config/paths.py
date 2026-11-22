"""Central path resolution for Kronos state outside the source tree."""

from __future__ import annotations

import os
from pathlib import Path

# Repo root (parent of config/)
REPO_ROOT = Path(__file__).resolve().parent.parent

# Runtime state lives outside source by default (./state/)
STATE_DIR = Path(os.getenv("KRONOS_STATE_DIR", str(REPO_ROOT / "state"))).resolve()

# Subdirectories under STATE_DIR
CACHE_DIR = STATE_DIR / "cache"
IC_DIR = STATE_DIR / "ic"
SIGNALS_PANEL_DIR = STATE_DIR / "signals" / "panel"
ARCHIVE_DIR = STATE_DIR / "archive"
RUNS_DIR = STATE_DIR / "runs"
EXPERIMENTS_DIR = STATE_DIR / "experiments"
AUDIT_DIR = STATE_DIR / "audit"


def ensure_state_dirs() -> None:
    """Create standard state subdirectories if missing."""
    for d in (CACHE_DIR, IC_DIR, SIGNALS_PANEL_DIR, ARCHIVE_DIR, RUNS_DIR, EXPERIMENTS_DIR, AUDIT_DIR):
        d.mkdir(parents=True, exist_ok=True)


def ic_context_dir(context: str) -> Path:
    """
    Return namespaced IC store directory.

    context examples:
      production
      backtest/<run_id>
      test
    """
    # Prevent path traversal; allow one level of nesting (backtest/run_id)
    parts = Path(context).parts
    if ".." in parts or parts[0].startswith("/"):
        raise ValueError(f"Invalid IC context: {context}")
    path = IC_DIR / context
    path.mkdir(parents=True, exist_ok=True)
    return path


def get_data_cache_dir() -> Path:
    """OHLCV / fundamentals cache (also honour legacy data/cache via env)."""
    legacy = os.getenv("KRONOS_LEGACY_CACHE")
    if legacy:
        p = Path(legacy)
        p.mkdir(parents=True, exist_ok=True)
        return p
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    return CACHE_DIR
