"""Pipeline step tracker — writes pipeline_status.json during run_pipeline."""

from __future__ import annotations

import json
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Dict, List, Optional

from dashboard.state import MANIFEST_PATH, PIPELINE_STEPS, PIPELINE_STATUS_PATH

ROOT = Path(__file__).resolve().parent.parent
STALE_RUNNING_MINUTES = 90


def _utc_now() -> str:
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat().replace("+00:00", "Z")


class PipelineTracker:
    """Tracks pipeline steps and persists status for the dashboard API."""

    def __init__(self, run_id: str):
        self.run_id = run_id
        self._steps: List[Dict] = [
            {
                "id": step["id"],
                "label": step["label"],
                "status": "pending",
                "detail": "",
                "started_at": None,
                "completed_at": None,
                "error": None,
            }
            for step in PIPELINE_STEPS
        ]
        self.overall_status = "running"
        self.current_step: Optional[str] = None
        self._flush()

    def _flush(self) -> None:
        PIPELINE_STATUS_PATH.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "run_id": self.run_id,
            "updated_at": _utc_now(),
            "overall_status": self.overall_status,
            "current_step": self.current_step,
            "steps": self._steps,
        }
        with open(PIPELINE_STATUS_PATH, "w") as f:
            json.dump(payload, f, indent=2)

    def _find(self, step_id: str) -> Dict:
        for step in self._steps:
            if step["id"] == step_id:
                return step
        raise KeyError(step_id)

    def start_step(self, step_id: str, detail: str = "") -> None:
        step = self._find(step_id)
        step["status"] = "running"
        step["detail"] = detail
        step["started_at"] = step["started_at"] or _utc_now()
        step["error"] = None
        self.current_step = step_id
        self.overall_status = "running"
        self._flush()

    def complete_step(self, step_id: str, detail: str = "") -> None:
        step = self._find(step_id)
        step["status"] = "completed"
        if detail:
            step["detail"] = detail
        step["completed_at"] = _utc_now()
        self._flush()

    def skip_step(self, step_id: str, detail: str = "skipped") -> None:
        step = self._find(step_id)
        step["status"] = "skipped"
        step["detail"] = detail
        step["completed_at"] = _utc_now()
        self._flush()

    def fail_step(self, step_id: str, error: str) -> None:
        step = self._find(step_id)
        step["status"] = "failed"
        step["error"] = error
        step["completed_at"] = _utc_now()
        self.current_step = step_id
        self.overall_status = "failed"
        self._flush()

    def finish(self, *, success: bool) -> None:
        self.overall_status = "completed" if success else "failed"
        self.current_step = None
        self._flush()


_active_tracker: Optional[PipelineTracker] = None


def get_tracker() -> Optional[PipelineTracker]:
    return _active_tracker


def start_pipeline_run(run_id: str) -> PipelineTracker:
    global _active_tracker
    _active_tracker = PipelineTracker(run_id)
    return _active_tracker


def end_pipeline_run(*, success: bool) -> None:
    global _active_tracker
    if _active_tracker:
        _active_tracker.finish(success=success)
    _active_tracker = None


def load_pipeline_status() -> Optional[Dict]:
    if not PIPELINE_STATUS_PATH.exists():
        return None
    with open(PIPELINE_STATUS_PATH) as f:
        data = json.load(f)

    if data.get("overall_status") != "running":
        return data

    updated_raw = data.get("updated_at")
    if not updated_raw:
        return data

    try:
        updated = datetime.fromisoformat(updated_raw.replace("Z", "+00:00"))
    except ValueError:
        return data

    age = datetime.now(timezone.utc) - updated
    if age <= timedelta(minutes=STALE_RUNNING_MINUTES):
        return data

    stale = dict(data)
    stale["overall_status"] = "failed"
    stale["message"] = "Pipeline interrupted or timed out"
    for step in stale.get("steps", []):
        if step.get("status") == "running":
            step["status"] = "failed"
            step["error"] = "interrupted (stale)"
    stale["current_step"] = None

    with open(PIPELINE_STATUS_PATH, "w") as f:
        json.dump(stale, f, indent=2)

    if MANIFEST_PATH.exists():
        try:
            with open(MANIFEST_PATH) as f:
                manifest = json.load(f)
            if manifest.get("run_id") == stale.get("run_id") and manifest.get("status") == "running":
                manifest["status"] = "failed"
                manifest["completed_at"] = _utc_now()
                manifest["error"] = "interrupted (stale)"
                with open(MANIFEST_PATH, "w") as f:
                    json.dump(manifest, f, indent=2)
        except Exception:
            pass

    return stale
