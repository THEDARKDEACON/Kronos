"""Dashboard state contracts — run manifest, pipeline status, halt, audit."""

from __future__ import annotations

import hashlib
import json
import os
import subprocess
import uuid
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

ROOT = Path(__file__).resolve().parent.parent
from config.paths import AUDIT_DIR, CACHE_DIR  # single state root (KRONOS_STATE_DIR)
EXPERIMENTS_DIR = ROOT / "experiments"
RESEARCH_DIR = ROOT / "research"

MANIFEST_PATH = CACHE_DIR / "run_manifest.json"
PIPELINE_STATUS_PATH = CACHE_DIR / "pipeline_status.json"
SNAPSHOT_PATH = CACHE_DIR / "latest_snapshot.json"
HALT_STATE_PATH = CACHE_DIR / "halt_state.json"
ENSEMBLE_WEIGHTS_PATH = CACHE_DIR / "ensemble_weights.json"
LATEST_NEWS_PATH = CACHE_DIR / "latest_news.json"

PIPELINE_STEPS = [
    {"id": "data_ingestion", "label": "Data Ingestion"},
    {"id": "signal_generation", "label": "Signal Generation"},
    {"id": "portfolio_optim", "label": "Portfolio Optim"},
    {"id": "execution", "label": "Execution"},
]


def _utc_now() -> str:
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat().replace("+00:00", "Z")


def _git_commit() -> tuple[str, bool]:
    try:
        commit = (
            subprocess.check_output(
                ["git", "rev-parse", "--short", "HEAD"],
                cwd=ROOT,
                stderr=subprocess.DEVNULL,
                text=True,
            )
            .strip()
        )
        dirty = bool(
            subprocess.check_output(
                ["git", "status", "--porcelain"],
                cwd=ROOT,
                stderr=subprocess.DEVNULL,
                text=True,
            ).strip()
        )
        return commit, dirty
    except (subprocess.CalledProcessError, FileNotFoundError):
        return "unknown", False


def _read_json(path: Path) -> Optional[Dict]:
    if not path.exists():
        return None
    with open(path) as f:
        return json.load(f)


def _write_json(path: Path, data: Dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as f:
        json.dump(data, f, indent=2)


def build_run_id() -> str:
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    suffix = uuid.uuid4().hex[:4]
    return f"run_{ts}_{suffix}"


def collect_run_config() -> Dict[str, Any]:
    return {
        "KRONOS_MODE": os.getenv("KRONOS_MODE", "dry"),
        "MODEL_SIZE": os.getenv("MODEL_SIZE", "small"),
        "USE_ENSEMBLE": os.getenv("USE_ENSEMBLE", "true"),
        "USE_KELLY": os.getenv("USE_KELLY", "true"),
        "LONG_ONLY": os.getenv("LONG_ONLY", "false"),
        "UNIVERSE_LIMIT": os.getenv("UNIVERSE_LIMIT") or None,
        "DATA_VENDOR": os.getenv("DATA_VENDOR", "auto"),
        "REBALANCE_FREQUENCY": os.getenv("REBALANCE_FREQUENCY", "weekly"),
        "REBALANCE_TIME": os.getenv("REBALANCE_TIME", "09:30"),
    }


def config_hash(config: Dict[str, Any]) -> str:
    payload = json.dumps(config, sort_keys=True)
    return hashlib.sha256(payload.encode()).hexdigest()[:12]


@dataclass
class RunManifest:
    run_id: str
    started_at: str
    status: str = "running"
    completed_at: Optional[str] = None
    mode: str = "dry"
    as_of_date: Optional[str] = None
    git_commit: str = "unknown"
    git_dirty: bool = False
    config: Dict[str, Any] = field(default_factory=dict)
    config_hash: str = ""
    data_vendor: str = "yfinance"
    model_size: str = "small"
    error: Optional[str] = None

    def to_dict(self) -> Dict:
        return asdict(self)


def create_run_manifest(
    *,
    run_id: str,
    as_of_date: Optional[str] = None,
) -> RunManifest:
    config = collect_run_config()
    commit, dirty = _git_commit()
    try:
        from data.vendors.registry import get_active_vendor

        vendor = get_active_vendor()
    except Exception:
        vendor = "yfinance"

    return RunManifest(
        run_id=run_id,
        started_at=_utc_now(),
        mode=config.get("KRONOS_MODE", "dry"),
        as_of_date=as_of_date,
        git_commit=commit,
        git_dirty=dirty,
        config=config,
        config_hash=config_hash(config),
        data_vendor=vendor,
        model_size=config.get("MODEL_SIZE", "small"),
    )


def save_run_manifest(manifest: RunManifest) -> None:
    _write_json(MANIFEST_PATH, manifest.to_dict())


def finalize_run_manifest(run_id: str, *, success: bool, error: Optional[str] = None) -> None:
    data = _read_json(MANIFEST_PATH) or {}
    if data.get("run_id") != run_id:
        return
    data["status"] = "completed" if success else "failed"
    data["completed_at"] = _utc_now()
    data["error"] = error
    _write_json(MANIFEST_PATH, data)


def load_halt_state() -> Dict:
    default = {
        "halted": False,
        "reason": "",
        "halted_at": None,
        "manual_override": False,
        "source": None,
    }
    data = _read_json(HALT_STATE_PATH)
    if not data:
        return default
    return {**default, **data}


def set_manual_halt(reason: str = "Manual halt via dashboard") -> Dict:
    state = {
        "halted": True,
        "reason": reason,
        "halted_at": _utc_now(),
        "manual_override": True,
        "source": "dashboard",
    }
    _write_json(HALT_STATE_PATH, state)
    append_audit("halt_trading", {"reason": reason})
    return state


def clear_manual_halt() -> Dict:
    state = {
        "halted": False,
        "reason": "",
        "halted_at": None,
        "manual_override": False,
        "source": None,
    }
    _write_json(HALT_STATE_PATH, state)
    append_audit("resume_trading", {})
    return state


def is_trading_halted(regime_halt: bool = False, regime_reason: str = "") -> tuple[bool, str, str]:
    """Return (halted, reason, trading_status)."""
    manual = load_halt_state()
    if manual.get("halted"):
        return True, manual.get("reason", "Manual halt"), "halted_manual"
    if regime_halt:
        return True, regime_reason, "halted_regime"
    mode = os.getenv("KRONOS_MODE", "dry").lower()
    if mode == "dry":
        return False, "", "dry"
    return False, "", "active"


def append_audit(action: str, payload: Optional[Dict] = None, *, actor: str = "system") -> None:
    AUDIT_DIR.mkdir(parents=True, exist_ok=True)
    entry = {
        "timestamp": _utc_now(),
        "actor": actor,
        "action": action,
        "payload": payload or {},
    }
    manifest = _read_json(MANIFEST_PATH) or {}
    entry["run_id"] = manifest.get("run_id")
    with open(AUDIT_DIR / "audit.jsonl", "a") as f:
        f.write(json.dumps(entry) + "\n")


def save_ensemble_weights(weights: Dict[str, float], *, run_id: str) -> None:
    payload = {
        "run_id": run_id,
        "updated_at": _utc_now(),
        "weights": weights,
    }
    _write_json(ENSEMBLE_WEIGHTS_PATH, payload)


def save_latest_news(articles: List[Dict[str, Any]]) -> None:
    """Cache FinBERT-scored headlines for the dashboard news panel."""
    _write_json(
        LATEST_NEWS_PATH,
        {
            "updated_at": _utc_now(),
            "articles": articles,
        },
    )


def save_snapshot(
    *,
    run_id: str,
    portfolio,
    signals,
    macro_regime: Optional[str],
    should_halt: bool,
    halt_reason: str,
    risk_adjustments: Dict,
    execution_report: Optional[Dict],
    ensemble_weights: Optional[Dict[str, float]],
    provenance: Dict[str, Any],
) -> Dict:
    """Write latest_snapshot.json with provenance and trading state."""
    import pandas as pd

    gross = float(portfolio["Weight"].abs().sum())
    net = float(portfolio["Weight"].sum())
    signal_dispersion = None
    if signals is not None and not signals.empty and "Predicted_Return" in signals.columns:
        signal_dispersion = float(signals["Predicted_Return"].std())

    halted, effective_reason, trading_status = is_trading_halted(should_halt, halt_reason)

    regime_current = macro_regime or "unknown"
    vix = risk_adjustments.get("vix") if risk_adjustments else None
    exposure_mult = risk_adjustments.get("exposure_multiplier", 1.0) if risk_adjustments else 1.0

    snapshot = {
        "run_id": run_id,
        "timestamp": datetime.now().strftime("%Y%m%d_%H%M%S"),
        "updated_at": _utc_now(),
        "num_positions": len(portfolio),
        "gross_exposure": gross,
        "net_exposure": net,
        "macro_regime": regime_current,
        "regime": {
            "current": regime_current,
            "vix": vix,
            "exposure_multiplier": exposure_mult,
            "alert": should_halt,
            "alert_reason": halt_reason if should_halt else None,
        },
        "should_halt": should_halt,
        "halt_reason": halt_reason,
        "trading_status": trading_status,
        "trading_halted": halted,
        "effective_halt_reason": effective_reason,
        "signal_dispersion": signal_dispersion,
        "ensemble_weights": ensemble_weights,
        "execution": execution_report,
        "provenance": provenance,
    }

    ts = snapshot["timestamp"]
    _write_json(CACHE_DIR / f"snapshot_{ts}.json", snapshot)
    _write_json(SNAPSHOT_PATH, snapshot)
    return snapshot


def load_provenance_bar() -> Dict[str, Any]:
    manifest = _read_json(MANIFEST_PATH) or {}
    snapshot = _read_json(SNAPSHOT_PATH) or {}
    prov = snapshot.get("provenance", {})

    targets_mtime = None
    if (CACHE_DIR / "latest_positions.parquet").exists():
        targets_mtime = datetime.fromtimestamp(
            (CACHE_DIR / "latest_positions.parquet").stat().st_mtime,
            tz=timezone.utc,
        ).isoformat().replace("+00:00", "Z")

    return {
        "run_id": manifest.get("run_id") or snapshot.get("run_id"),
        "mode": manifest.get("mode", os.getenv("KRONOS_MODE", "dry")),
        "git_commit": manifest.get("git_commit", "unknown"),
        "git_dirty": manifest.get("git_dirty", False),
        "config_hash": manifest.get("config_hash", ""),
        "config": manifest.get("config", collect_run_config()),
        "data_vendor": manifest.get("data_vendor", prov.get("data_vendor", "yfinance")),
        "model_size": manifest.get("model_size", "small"),
        "as_of_date": manifest.get("as_of_date") or prov.get("as_of_date"),
        "pipeline_status": manifest.get("status", "unknown"),
        "last_pipeline_at": snapshot.get("updated_at") or manifest.get("completed_at"),
        "targets_updated_at": targets_mtime,
        "trading_status": snapshot.get("trading_status", "unknown"),
    }
