"""Executor protocol and isolated per-job subprocess executor (D2)."""

from __future__ import annotations

import json
import os
import signal
import subprocess
import sys
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal, Protocol

from yamelias.core.errors import StepExecutionError
from yamelias.core.events import EventLog

JobStatus = Literal["ok", "failed", "cancelled", "cached"]
_POLL_INTERVAL_SECONDS = 0.05


@dataclass(frozen=True)
class JobSpec:
    """Self-contained execution request for a single workflow job."""

    job_id: str
    step: str
    run_id: str
    job_dir: Path
    with_config: dict[str, Any] = field(default_factory=dict)
    attempt: int = 1
    timeout_seconds: float | None = None
    runs_on: str = "local"
    env: dict[str, str] = field(default_factory=dict)
    entrypoint: list[str] | None = None


@dataclass(frozen=True)
class JobResult:
    """Outcome of executing one ``JobSpec``."""

    job_id: str
    status: JobStatus
    attempt: int
    exit_code: int
    duration_seconds: float
    outputs: dict[str, Any] = field(default_factory=dict)
    metrics: dict[str, Any] = field(default_factory=dict)
    error: dict[str, Any] | None = None
    stdout_log: Path | None = None
    stderr_log: Path | None = None
    manifest_path: Path | None = None


class Executor(Protocol):
    """Execution seam shared by local subprocesses, remote workers, and Colab (D2)."""

    def submit(
        self,
        job: JobSpec,
        resolved_inputs: dict[str, Any],
        *,
        event_log: EventLog | None = None,
        cancel_event: threading.Event | None = None,
    ) -> JobResult: ...


def stop_process_tree(proc: subprocess.Popen[Any]) -> None:
    """Terminate a child process and its descendant tree so workers and VRAM are released cleanly."""
    if proc.poll() is not None:
        return
    if os.name == "nt":
        try:
            subprocess.run(
                ["taskkill", "/T", "/F", "/PID", str(proc.pid)],
                stdin=subprocess.DEVNULL,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                timeout=2.0,
                check=False,
            )
        except (OSError, subprocess.TimeoutExpired):
            pass
        if proc.poll() is None:
            proc.kill()
    else:
        try:
            os.killpg(proc.pid, signal.SIGTERM)
        except OSError:
            proc.terminate()
    try:
        proc.wait(timeout=3.0)
    except subprocess.TimeoutExpired:
        proc.kill()
        proc.wait(timeout=3.0)


def _tail_text(path: Path, *, max_chars: int = 800) -> str:
    if not path.is_file():
        return ""
    text = path.read_text(encoding="utf-8", errors="replace").strip()
    return text[-max_chars:] if len(text) > max_chars else text


def _read_job_result_file(result_path: Path) -> dict[str, Any] | None:
    if not result_path.is_file():
        return None
    try:
        data = json.loads(result_path.read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else None
    except (OSError, json.JSONDecodeError):
        return None


def _build_worker_env(extra: dict[str, str]) -> dict[str, str]:
    env = {**os.environ, "PYTHONUTF8": "1", **extra}
    src_root = str(Path(__file__).resolve().parents[2])
    existing = env.get("PYTHONPATH", "")
    if src_root not in existing.split(os.pathsep):
        env["PYTHONPATH"] = f"{src_root}{os.pathsep}{existing}" if existing else src_root
    return env


class LocalProcessExecutor:
    """Run each workflow job in its own Python subprocess with clean cancel and timeout handling."""

    def __init__(self, *, poll_interval: float = _POLL_INTERVAL_SECONDS) -> None:
        self._poll_interval = max(0.01, float(poll_interval))
        self._lock = threading.Lock()
        self._active: dict[str, subprocess.Popen[Any]] = {}
        self._cancelled_jobs: set[str] = set()

    def cancel(self, job_id: str) -> bool:
        """Request cancellation of a running job by ``job_id``."""
        with self._lock:
            self._cancelled_jobs.add(job_id)
            proc = self._active.get(job_id)
        if proc is not None:
            stop_process_tree(proc)
            return True
        return False

    def cancel_all(self) -> int:
        """Cancel every currently running subprocess owned by this executor."""
        with self._lock:
            items = list(self._active.items())
            self._cancelled_jobs.update(k for k, _ in items)
        for _, proc in items:
            stop_process_tree(proc)
        return len(items)

    def _is_cancelled(self, job_id: str, cancel_event: threading.Event | None) -> bool:
        if cancel_event is not None and cancel_event.is_set():
            return True
        with self._lock:
            return job_id in self._cancelled_jobs

    def _emit(self, event_log: EventLog | None, event: str, job: JobSpec, **kwargs: Any) -> None:
        if event_log is not None:
            event_log.emit(event, job_id=job.job_id, attempt=job.attempt, step=job.step, **kwargs)

    def _await_process(
        self,
        proc: subprocess.Popen[Any],
        job: JobSpec,
        *,
        started_monotonic: float,
        cancel_event: threading.Event | None,
    ) -> tuple[int, bool, bool]:
        """Wait for ``proc`` while enforcing cancellation and timeout. Returns (code, cancelled, timed_out)."""
        while True:
            code = proc.poll()
            if code is not None:
                return int(code), self._is_cancelled(job.job_id, cancel_event), False
            if self._is_cancelled(job.job_id, cancel_event):
                stop_process_tree(proc)
                return int(proc.returncode or -1), True, False
            if job.timeout_seconds is not None and (time.perf_counter() - started_monotonic) >= job.timeout_seconds:
                stop_process_tree(proc)
                return int(proc.returncode or -1), False, True
            time.sleep(self._poll_interval)

    def submit(
        self,
        job: JobSpec,
        resolved_inputs: dict[str, Any],
        *,
        event_log: EventLog | None = None,
        cancel_event: threading.Event | None = None,
    ) -> JobResult:
        """Spawn an isolated subprocess for ``job`` and return its structured ``JobResult``."""
        job_dir = Path(job.job_dir)
        job_dir.mkdir(parents=True, exist_ok=True)
        req_path = job_dir / "job_request.json"
        res_path = job_dir / "job_result.json"
        stdout_log = job_dir / "stdout.log"
        stderr_log = job_dir / "stderr.log"
        if res_path.exists():
            res_path.unlink()

        req_payload = {
            "job_id": job.job_id,
            "step": job.step,
            "run_id": job.run_id,
            "attempt": job.attempt,
            "job_dir": str(job_dir),
            "with_config": job.with_config,
            "resolved_inputs": resolved_inputs,
        }
        req_path.write_text(json.dumps(req_payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

        cmd = list(job.entrypoint) if job.entrypoint else [sys.executable, "-m", "yamelias.cli.workflow_worker"]
        cmd.extend([str(req_path), str(res_path)])
        popen_kwargs: dict[str, Any] = {"env": _build_worker_env(job.env)}
        if os.name != "nt":
            popen_kwargs["start_new_session"] = True

        started = time.perf_counter()
        with self._lock:
            self._cancelled_jobs.discard(job.job_id)

        with stdout_log.open("w", encoding="utf-8") as out_fh, stderr_log.open("w", encoding="utf-8") as err_fh:
            proc = subprocess.Popen(cmd, stdin=subprocess.DEVNULL, stdout=out_fh, stderr=err_fh, **popen_kwargs)
            with self._lock:
                self._active[job.job_id] = proc
            self._emit(event_log, "started", job, data={"pid": proc.pid, "runs_on": job.runs_on})
            try:
                exit_code, cancelled, timed_out = self._await_process(
                    proc, job, started_monotonic=started, cancel_event=cancel_event
                )
            finally:
                with self._lock:
                    self._active.pop(job.job_id, None)
                    self._cancelled_jobs.discard(job.job_id)

        duration = round(time.perf_counter() - started, 4)
        return self._finalize_result(
            job,
            res_path=res_path,
            stdout_log=stdout_log,
            stderr_log=stderr_log,
            exit_code=exit_code,
            duration=duration,
            cancelled=cancelled,
            timed_out=timed_out,
            event_log=event_log,
        )

    def _finalize_result(
        self,
        job: JobSpec,
        *,
        res_path: Path,
        stdout_log: Path,
        stderr_log: Path,
        exit_code: int,
        duration: float,
        cancelled: bool,
        timed_out: bool,
        event_log: EventLog | None,
    ) -> JobResult:
        if cancelled:
            err = StepExecutionError(
                code="YAM-RUN-011",
                stage=job.step,
                origin=job.job_id,
                cause=f"Job '{job.job_id}' was cancelled.",
            ).to_dict()
            self._emit(event_log, "cancelled", job, error=err, data={"duration_seconds": duration})
            return JobResult(job.job_id, "cancelled", job.attempt, exit_code, duration, error=err, stdout_log=stdout_log, stderr_log=stderr_log)

        if timed_out:
            err = StepExecutionError(
                code="YAM-RUN-012",
                stage=job.step,
                origin=job.job_id,
                cause=f"Job '{job.job_id}' exceeded timeout of {job.timeout_seconds}s.",
                hint="Increase timeout_minutes on this job or reduce workload size.",
            ).to_dict()
            self._emit(event_log, "failed", job, error=err, data={"duration_seconds": duration})
            return JobResult(job.job_id, "failed", job.attempt, exit_code, duration, error=err, stdout_log=stdout_log, stderr_log=stderr_log)

        payload = _read_job_result_file(res_path)
        if exit_code == 0 and payload and payload.get("status") == "ok":
            outputs = dict(payload.get("outputs") or {})
            metrics = dict(payload.get("metrics") or {})
            manifest = Path(payload["manifest_path"]) if payload.get("manifest_path") else None
            self._emit(event_log, "finished", job, data={"duration_seconds": duration, "outputs": outputs})
            return JobResult(job.job_id, "ok", job.attempt, 0, duration, outputs, metrics, None, stdout_log, stderr_log, manifest)

        err = (payload or {}).get("error")
        if not isinstance(err, dict):
            stderr_tail = _tail_text(stderr_log)
            cause = f"Job '{job.job_id}' exited with code {exit_code}."
            if stderr_tail:
                cause = f"{cause} Stderr: {stderr_tail}"
            err = StepExecutionError(code="YAM-RUN-000", stage=job.step, origin=job.job_id, cause=cause).to_dict()
        self._emit(event_log, "failed", job, error=err, data={"duration_seconds": duration, "exit_code": exit_code})
        return JobResult(job.job_id, "failed", job.attempt, exit_code, duration, error=err, stdout_log=stdout_log, stderr_log=stderr_log)
