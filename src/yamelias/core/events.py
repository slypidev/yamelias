"""Structured append-only JSONL event log and status projector for workflow runs."""

from __future__ import annotations

import json
import threading
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from yamelias.core.errors import DataError

EVENT_TYPES: frozenset[str] = frozenset(
    {
        "run_started",
        "run_finished",
        "run_failed",
        "run_cancelled",
        "queued",
        "transferring",
        "arrived_local",
        "cache_hit",
        "arrived",
        "started",
        "progress",
        "cached",
        "invalidated",
        "finished",
        "failed",
        "cancelled",
        "saved",
        "taint_blocked",
    }
)

_TRANSFER_EVENTS: frozenset[str] = frozenset({"transferring", "arrived_local", "cache_hit", "arrived"})
_JOB_STATE_BY_EVENT: dict[str, str] = {
    "queued": "queued",
    "started": "running",
    "cached": "cached",
    "invalidated": "queued",
    "finished": "ok",
    "failed": "failed",
    "cancelled": "cancelled",
}


@dataclass(frozen=True)
class RunEvent:
    """Single timestamped workflow event written to ``events.jsonl``."""

    ts: str
    event: str
    run_id: str
    job_id: str | None = None
    attempt: int | None = None
    step: str | None = None
    status: str | None = None
    message: str | None = None
    error: dict[str, Any] | None = None
    data: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        payload: dict[str, Any] = {"ts": self.ts, "event": self.event, "run_id": self.run_id}
        for key in ("job_id", "attempt", "step", "status", "message", "error"):
            val = getattr(self, key)
            if val is not None:
                payload[key] = val
        if self.data:
            payload["data"] = self.data
        return payload

    @classmethod
    def from_dict(cls, raw: dict[str, Any]) -> RunEvent:
        event = str(raw.get("event") or "")
        if event not in EVENT_TYPES:
            raise ValueError(f"Unknown event type: {event!r}")
        job_id = raw.get("job_id")
        if job_id is not None and not isinstance(job_id, str):
            raise ValueError("Field 'job_id' must be a string or null.")
        error = raw.get("error")
        if error is not None and not isinstance(error, dict):
            raise ValueError("Field 'error' must be an object or null.")
        data = raw.get("data")
        if data is not None and not isinstance(data, dict):
            raise ValueError("Field 'data' must be an object or null.")
        return cls(
            ts=str(raw.get("ts") or ""),
            event=event,
            run_id=str(raw.get("run_id") or ""),
            job_id=job_id,
            attempt=raw.get("attempt"),
            step=raw.get("step"),
            status=raw.get("status"),
            message=raw.get("message"),
            error=error,
            data=dict(data or {}),
        )


class EventLog:
    """Thread-safe append-only ``events.jsonl`` writer and reader."""

    def __init__(self, path: str | Path, *, run_id: str) -> None:
        self.path = Path(path)
        self.run_id = run_id
        self._lock = threading.Lock()

    def emit(
        self,
        event: str,
        *,
        job_id: str | None = None,
        attempt: int | None = None,
        step: str | None = None,
        status: str | None = None,
        message: str | None = None,
        error: dict[str, Any] | None = None,
        data: dict[str, Any] | None = None,
    ) -> RunEvent:
        if event not in EVENT_TYPES:
            raise ValueError(f"Unknown event type: {event!r}")
        record = RunEvent(
            ts=datetime.now(UTC).isoformat(),
            event=event,
            run_id=self.run_id,
            job_id=job_id,
            attempt=attempt,
            step=step,
            status=status,
            message=message,
            error=error,
            data=dict(data or {}),
        )
        line = json.dumps(record.to_dict(), ensure_ascii=False) + "\n"
        with self._lock:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            with self.path.open("a", encoding="utf-8") as fh:
                fh.write(line)
                fh.flush()
        return record

    def read_all(self) -> list[RunEvent]:
        return read_event_log(self.path)


def read_event_log(path: str | Path) -> list[RunEvent]:
    """Read all events from ``events.jsonl``, raising ``YAM-DAT-007`` on corrupt lines."""
    log_path = Path(path)
    if not log_path.is_file():
        return []
    events: list[RunEvent] = []
    try:
        text = log_path.read_text(encoding="utf-8")
    except (OSError, UnicodeDecodeError) as exc:
        raise DataError(code="YAM-DAT-007", origin=str(log_path), cause=f"Could not read events.jsonl: {exc}") from exc
    for lineno, line in enumerate(text.split("\n"), start=1):
        if not line.strip():
            continue
        try:
            raw = json.loads(line)
            if not isinstance(raw, dict):
                raise ValueError("Event entry must be a JSON object.")
            events.append(RunEvent.from_dict(raw))
        except (json.JSONDecodeError, ValueError) as exc:
            raise DataError(
                code="YAM-DAT-007",
                origin=f"{log_path}:{lineno}",
                cause=f"Malformed event record at line {lineno}: {exc}",
            ) from exc
    return events


def _resolve_events_path(target: str | Path) -> tuple[Path, Path]:
    """Resolve a run directory, workflow directory (via ``latest.json``), or ``events.jsonl`` path."""
    path = Path(target)
    if path.is_file() and path.name == "events.jsonl":
        return path.parent.resolve(), path.resolve()
    if path.is_dir():
        direct = path / "events.jsonl"
        if direct.is_file():
            return path.resolve(), direct.resolve()
        latest = path / "latest.json"
        if latest.is_file():
            try:
                pointer = json.loads(latest.read_text(encoding="utf-8"))
                pointed = Path(pointer["run_dir"])
                if not pointed.is_absolute():
                    pointed = (path / pointed).resolve()
                else:
                    pointed = pointed.resolve()
            except (OSError, UnicodeDecodeError, KeyError, TypeError, json.JSONDecodeError) as exc:
                raise DataError(
                    code="YAM-DAT-007",
                    origin=str(latest),
                    cause=f"Invalid latest.json pointer: {exc}",
                ) from exc
            ev_path = pointed / "events.jsonl"
            if ev_path.is_file():
                return pointed, ev_path
            raise DataError(
                code="YAM-DAT-007",
                origin=str(latest),
                cause=f"latest.json points to '{pointed}', which has no events.jsonl.",
            )
    raise DataError(
        code="YAM-DAT-007",
        origin=str(path),
        cause=f"No events.jsonl found at '{path}'.",
        hint="Pass a workflow run directory, a workflow root containing latest.json, or an events.jsonl file.",
    )


def _apply_job_event(
    ev: RunEvent,
    jobs: dict[str, dict[str, Any]],
    transfers: dict[tuple[str, str, str], dict[str, Any]],
    errors: list[dict[str, Any]],
) -> None:
    if not ev.job_id:
        if ev.error:
            errors.append({"job_id": None, "ts": ev.ts, **ev.error})
        return
    rec = jobs.setdefault(
        ev.job_id,
        {
            "job_id": ev.job_id,
            "step": ev.step,
            "status": "queued",
            "attempt": ev.attempt or 0,
            "started_at": None,
            "finished_at": None,
            "duration_seconds": None,
            "cache_key": None,
            "outputs": {},
            "error": None,
        },
    )
    if ev.step:
        rec["step"] = ev.step
    if ev.attempt is not None:
        rec["attempt"] = ev.attempt
    if ev.event in _JOB_STATE_BY_EVENT:
        rec["status"] = _JOB_STATE_BY_EVENT[ev.event]
    if ev.event == "started":
        rec["started_at"] = ev.ts
        rec["finished_at"] = None
        rec["duration_seconds"] = None
        rec["error"] = None
    elif ev.event == "cached":
        rec["finished_at"] = ev.ts
        rec["error"] = None
    elif ev.event in {"finished", "failed", "cancelled"}:
        rec["finished_at"] = ev.ts
    if "duration_seconds" in ev.data:
        rec["duration_seconds"] = ev.data["duration_seconds"]
    if "cache_key" in ev.data:
        rec["cache_key"] = ev.data["cache_key"]
    if "outputs" in ev.data and isinstance(ev.data["outputs"], dict):
        rec["outputs"] = ev.data["outputs"]
    if ev.error:
        rec["error"] = ev.error
        errors.append({"job_id": ev.job_id, "attempt": ev.attempt, "ts": ev.ts, **ev.error})
    if ev.event in _TRANSFER_EVENTS:
        from_job = str(ev.data.get("from_job") or "")
        output = str(ev.data.get("output") or "")
        key = (ev.job_id, from_job, output)
        prev_sha = transfers.get(key, {}).get("sha256")
        transfers[key] = {
            "to_job": ev.job_id,
            "from_job": from_job,
            "output": output,
            "status": ev.event,
            "sha256": ev.data.get("sha256") or prev_sha,
            "ts": ev.ts,
        }


def summarize_run_events(target: str | Path) -> dict[str, Any]:
    """Project an ``events.jsonl`` stream into a structured run status dictionary."""
    run_dir, events_path = _resolve_events_path(target)
    events = read_event_log(events_path)
    run_id = events[0].run_id if events else run_dir.name
    workflow: str | None = None
    run_status = "running" if events else "pending"
    started_at: str | None = None
    finished_at: str | None = None
    jobs: dict[str, dict[str, Any]] = {}
    transfers: dict[tuple[str, str, str], dict[str, Any]] = {}
    errors: list[dict[str, Any]] = []
    saved: list[dict[str, Any]] = []

    for ev in events:
        if ev.run_id:
            run_id = ev.run_id
        if ev.event == "run_started":
            started_at = ev.ts
            finished_at = None
            workflow = ev.data.get("workflow") or workflow
            run_status = "running"
        elif ev.event == "run_finished":
            finished_at = ev.ts
            run_status = str(ev.status or "ok")
        elif ev.event == "run_failed":
            finished_at = ev.ts
            run_status = "failed"
        elif ev.event == "run_cancelled":
            finished_at = ev.ts
            run_status = "cancelled"
        elif ev.event == "saved":
            saved.append({"ts": ev.ts, **ev.data})
        _apply_job_event(ev, jobs, transfers, errors)

    counts = {
        "total": len(jobs),
        "queued": sum(1 for j in jobs.values() if j["status"] == "queued"),
        "running": sum(1 for j in jobs.values() if j["status"] == "running"),
        "ok": sum(1 for j in jobs.values() if j["status"] == "ok"),
        "cached": sum(1 for j in jobs.values() if j["status"] == "cached"),
        "failed": sum(1 for j in jobs.values() if j["status"] == "failed"),
        "cancelled": sum(1 for j in jobs.values() if j["status"] == "cancelled"),
    }
    return {
        "run_id": run_id,
        "run_dir": str(run_dir),
        "workflow": workflow,
        "status": run_status,
        "started_at": started_at,
        "finished_at": finished_at,
        "event_count": len(events),
        "counts": counts,
        "jobs": jobs,
        "transfers": list(transfers.values()),
        "saved": saved,
        "errors": errors,
    }
