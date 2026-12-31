"""Executor protocol, isolated per-job subprocess executor, and routing of jobs to machines (D2, S5)."""

from __future__ import annotations

import json
import os
import signal
import subprocess
import sys
import threading
import time
import uuid
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any, Literal, Protocol

from yamelias.core.errors import ConfigError, StepExecutionError
from yamelias.core.events import EventLog
from yamelias.core.inventory import (
    InventoryConfig,
    compatibility_warnings,
    machine_library_version,
    resolve_target_machines,
    select_machines,
)
from yamelias.core.workflow import ValidatedWorkflow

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
    cache_key: str | None = None
    env: dict[str, str] = field(default_factory=dict)
    entrypoint: list[str] | None = None
    # Unique for every try of a job: a lost machine that comes back late must not replace a newer result.
    attempt_id: str = ""
    target_machine: str | None = None
    private: bool = False
    required_extras: tuple[str, ...] = ()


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
    leaderboard_rows: list[dict[str, Any]] = field(default_factory=list)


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
        if os.name != "nt":
            try:
                os.killpg(proc.pid, signal.SIGKILL)
            except OSError:
                proc.kill()
        else:
            proc.kill()
        proc.wait(timeout=3.0)


def _tail_text(path: Path, *, max_chars: int = 800) -> str:
    if not path.is_file():
        return ""
    text = path.read_text(encoding="utf-8", errors="replace").strip()
    return text[-max_chars:] if len(text) > max_chars else text


def _read_job_result_file(result_path: Path) -> tuple[dict[str, Any] | None, str | None]:
    if not result_path.is_file():
        return None, None
    try:
        data = json.loads(result_path.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
        return None, f"Could not parse job_result.json: {type(exc).__name__}: {exc}"
    if not isinstance(data, dict):
        return None, f"job_result.json root must be a JSON object, got {type(data).__name__}."
    return data, None


def _validate_ok_payload(
    payload: dict[str, Any],
) -> tuple[dict[str, Any], dict[str, Any], Path | None, list[dict[str, Any]]] | str:
    outputs = payload.get("outputs")
    if outputs is not None and not isinstance(outputs, dict):
        return f"job_result.json field 'outputs' must be an object, got {type(outputs).__name__}."
    metrics = payload.get("metrics")
    if metrics is not None and not isinstance(metrics, dict):
        return f"job_result.json field 'metrics' must be an object, got {type(metrics).__name__}."
    manifest_raw = payload.get("manifest_path")
    if manifest_raw is not None and not isinstance(manifest_raw, str):
        return f"job_result.json field 'manifest_path' must be a string, got {type(manifest_raw).__name__}."
    lb_raw = payload.get("leaderboard_rows")
    if lb_raw is not None and (not isinstance(lb_raw, list) or not all(isinstance(r, dict) for r in lb_raw)):
        return "job_result.json field 'leaderboard_rows' must be a list of objects."
    return dict(outputs or {}), dict(metrics or {}), Path(manifest_raw) if manifest_raw else None, list(lb_raw or [])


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
        self._starting: set[str] = set()
        self._cancelled_jobs: set[str] = set()

    def cancel(self, job_id: str) -> bool:
        """Request cancellation of a starting or running job by ``job_id``."""
        with self._lock:
            self._cancelled_jobs.add(job_id)
            proc = self._active.get(job_id)
            is_starting = job_id in self._starting
        if proc is not None:
            stop_process_tree(proc)
            return True
        return is_starting

    def cancel_all(self) -> int:
        """Cancel every starting or running subprocess owned by this executor."""
        with self._lock:
            active_items = list(self._active.items())
            starting_ids = set(self._starting)
            all_ids = {k for k, _ in active_items} | starting_ids
            self._cancelled_jobs.update(all_ids)
        for _, proc in active_items:
            stop_process_tree(proc)
        return len(all_ids)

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
                return int(code), (False if code == 0 else self._is_cancelled(job.job_id, cancel_event)), False
            if self._is_cancelled(job.job_id, cancel_event):
                stop_process_tree(proc)
                return int(proc.returncode or -1), True, False
            if job.timeout_seconds is not None and (time.perf_counter() - started_monotonic) >= job.timeout_seconds:
                stop_process_tree(proc)
                return int(proc.returncode or -1), False, True
            time.sleep(self._poll_interval)

    def _cancelled_result(
        self,
        job: JobSpec,
        *,
        exit_code: int,
        duration: float,
        stdout_log: Path,
        stderr_log: Path,
        event_log: EventLog | None,
    ) -> JobResult:
        err = StepExecutionError(
            code="YAM-RUN-011",
            stage=job.step,
            origin=job.job_id,
            cause=f"Job '{job.job_id}' was cancelled.",
        ).to_dict()
        self._emit(event_log, "cancelled", job, error=err, data={"duration_seconds": duration})
        return JobResult(job.job_id, "cancelled", job.attempt, exit_code, duration, error=err, stdout_log=stdout_log, stderr_log=stderr_log)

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
        req_path, res_path = job_dir / "job_request.json", job_dir / "job_result.json"
        stdout_log, stderr_log = job_dir / "stdout.log", job_dir / "stderr.log"
        if res_path.exists():
            res_path.unlink()

        req_payload = {
            "job_id": job.job_id,
            "step": job.step,
            "run_id": job.run_id,
            "attempt": job.attempt,
            "attempt_id": job.attempt_id,
            "job_dir": str(job_dir),
            "with_config": job.with_config,
            "resolved_inputs": resolved_inputs,
        }
        req_path.write_text(json.dumps(req_payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

        if self._is_cancelled(job.job_id, cancel_event):
            with self._lock:
                self._cancelled_jobs.discard(job.job_id)
            return self._cancelled_result(job, exit_code=-1, duration=0.0, stdout_log=stdout_log, stderr_log=stderr_log, event_log=event_log)

        cmd = list(job.entrypoint) if job.entrypoint else [sys.executable, "-m", "yamelias.cli.workflow_worker"]
        cmd.extend([str(req_path), str(res_path)])
        popen_kwargs: dict[str, Any] = {"env": _build_worker_env(job.env)}
        if os.name != "nt":
            popen_kwargs["start_new_session"] = True

        started = time.perf_counter()
        with self._lock:
            self._starting.add(job.job_id)

        proc: subprocess.Popen[Any] | None = None
        try:
            with stdout_log.open("w", encoding="utf-8") as out_fh, stderr_log.open("w", encoding="utf-8") as err_fh:
                try:
                    proc = subprocess.Popen(cmd, stdin=subprocess.DEVNULL, stdout=out_fh, stderr=err_fh, **popen_kwargs)
                except OSError as exc:
                    err = StepExecutionError(
                        code="YAM-RUN-000",
                        stage=job.step,
                        origin=job.job_id,
                        cause=f"Could not launch subprocess for job '{job.job_id}': {type(exc).__name__}: {exc}",
                    ).to_dict()
                    duration = round(time.perf_counter() - started, 4)
                    self._emit(event_log, "failed", job, error=err, data={"duration_seconds": duration})
                    return JobResult(job.job_id, "failed", job.attempt, -1, duration, error=err, stdout_log=stdout_log, stderr_log=stderr_log)

                with self._lock:
                    self._starting.discard(job.job_id)
                    self._active[job.job_id] = proc
                    cancelled_during_start = job.job_id in self._cancelled_jobs

                self._emit(event_log, "started", job, data={"pid": proc.pid, "runs_on": job.runs_on})
                if cancelled_during_start or (cancel_event is not None and cancel_event.is_set()):
                    stop_process_tree(proc)
                    exit_code, cancelled, timed_out = int(proc.returncode or -1), True, False
                else:
                    exit_code, cancelled, timed_out = self._await_process(
                        proc, job, started_monotonic=started, cancel_event=cancel_event
                    )
        finally:
            if proc is not None and proc.poll() is None:
                stop_process_tree(proc)
            with self._lock:
                self._starting.discard(job.job_id)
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
            return self._cancelled_result(
                job, exit_code=exit_code, duration=duration, stdout_log=stdout_log, stderr_log=stderr_log, event_log=event_log
            )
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

        payload, parse_error = _read_job_result_file(res_path)
        validation_error: str | None = parse_error
        if exit_code == 0 and payload and payload.get("status") == "ok":
            validated = _validate_ok_payload(payload)
            if not isinstance(validated, str):
                outputs, metrics, manifest, lb_rows = validated
                fin_data: dict[str, Any] = {"duration_seconds": duration, "outputs": outputs}
                if job.cache_key:
                    fin_data["cache_key"] = job.cache_key
                self._emit(event_log, "finished", job, data=fin_data)
                return JobResult(
                    job.job_id, "ok", job.attempt, 0, duration, outputs, metrics, None, stdout_log, stderr_log, manifest, lb_rows
                )
            validation_error = validated

        err = (payload or {}).get("error")
        if not (isinstance(err, dict) and isinstance(err.get("code"), str) and err["code"].strip()):
            stderr_tail = _tail_text(stderr_log)
            if validation_error:
                cause = f"Job '{job.job_id}' produced an invalid result: {validation_error}"
            elif exit_code == 0:
                cause = f"Job '{job.job_id}' exited 0 without a valid status='ok' job_result.json."
            else:
                cause = f"Job '{job.job_id}' exited with code {exit_code}."
            if stderr_tail:
                cause = f"{cause} Stderr: {stderr_tail}"
            err = StepExecutionError(code="YAM-RUN-000", stage=job.step, origin=job.job_id, cause=cause).to_dict()
        self._emit(event_log, "failed", job, error=err, data={"duration_seconds": duration, "exit_code": exit_code})
        return JobResult(job.job_id, "failed", job.attempt, exit_code, duration, error=err, stdout_log=stdout_log, stderr_log=stderr_log)


@dataclass(frozen=True)
class MachineAssignment:
    """Machine chosen for one job, and every machine that could run it."""

    target_machine: str
    kind: str
    candidate_machines: tuple[str, ...]
    private: bool = False
    warnings: tuple[str, ...] = ()

    def to_dict(self) -> dict[str, Any]:
        return {
            "target_machine": self.target_machine,
            "machine_kind": self.kind,
            "candidate_machines": list(self.candidate_machines),
            "private": self.private,
            "warnings": list(self.warnings),
        }


def _tainted_jobs(wf: ValidatedWorkflow) -> set[str]:
    """Return the jobs that will read private data, as Overwatch marks them during a run."""
    sources: dict[str, set[str]] = {}
    for edge in wf.edges:
        sources.setdefault(edge["to"], set()).add(edge["from"])
    tainted: set[str] = set()
    for job_id in wf.execution_order:
        if wf.jobs[job_id].private or sources.get(job_id, set()) & tainted:
            tainted.add(job_id)
    return tainted


class DispatchRouter:
    """Send each job to the executor of the kind of machine that ``runs_on``, the inventory and ``--limit`` choose.

    ``backends`` maps a machine kind to its executor. ``local`` runs subprocesses here unless it is replaced.
    """

    def __init__(
        self,
        inventory: InventoryConfig,
        *,
        limit: str | None = None,
        backends: Mapping[str, Executor] | None = None,
    ) -> None:
        select_machines(inventory, limit)  # a wrong limit fails now, not in the middle of a run
        self.inventory = inventory
        self.limit = limit
        self._backends: dict[str, Executor] = {"local": LocalProcessExecutor(), **(backends or {})}

    def assign(
        self,
        runs_on: str,
        *,
        private: bool = False,
        required_extras: Iterable[str] = (),
        required_versions: Mapping[str, str] | None = None,
        origin: str = "runs_on",
    ) -> MachineAssignment:
        """Choose the first allowed machine, preferring one whose executor is attached."""
        extras, versions = tuple(required_extras), dict(required_versions or {})
        candidates = resolve_target_machines(
            self.inventory,
            runs_on,
            limit=self.limit,
            private=private,
            required_extras=extras,
            required_versions=versions,
            origin=origin,
        )
        machines = self.inventory.machines
        target = next((name for name in candidates if machines[name].kind in self._backends), candidates[0])
        kind = machines[target].kind
        warnings = compatibility_warnings(self.inventory, target, extras, versions)
        if kind not in self._backends:
            warnings.append(f"Machine '{target}' ({kind}) cannot run jobs yet: no executor is attached for it.")
        return MachineAssignment(target, kind, candidates, private, tuple(warnings))

    def plan(self, wf: ValidatedWorkflow) -> dict[str, MachineAssignment]:
        """Assign every job of a workflow before anything runs, or raise for the first one with no valid machine."""
        tainted = _tainted_jobs(wf)
        assignments: dict[str, MachineAssignment] = {}
        for job_id in wf.execution_order:
            job = wf.jobs[job_id]
            assignments[job_id] = self.assign(
                job.runs_on,
                private=job_id in tainted,
                required_extras=wf.steps[job.step].extras,
                required_versions=self._model_versions(wf, job_id, assignments),
                origin=f"jobs.{job_id}.runs_on",
            )
        return assignments

    def _model_versions(
        self, wf: ValidatedWorkflow, job_id: str, assignments: Mapping[str, MachineAssignment]
    ) -> dict[str, str]:
        """Return the scikit-learn that wrote the ``.joblib`` models a job reads: another one may not load them."""
        versions: dict[str, str] = {}
        for edge in wf.edges:
            if edge["to"] != job_id:
                continue
            ports = {port.name: port.kind for port in wf.steps[wf.jobs[edge["from"]].step].outputs}
            if ports.get(edge["output"]) not in {"model", "model_map"}:
                continue
            producer = assignments[edge["from"]].target_machine
            version = machine_library_version(self.inventory.machines[producer], "scikit-learn")
            if version is not None and versions.setdefault("scikit-learn", version) != version:
                raise ConfigError(
                    code="YAM-CFG-016",
                    origin=f"jobs.{job_id}.inputs",
                    cause=f"This job reads models made with scikit-learn {versions['scikit-learn']} and {version}.",
                    hint="Train them on machines with the same major.minor version of scikit-learn.",
                )
        return versions

    def submit(
        self,
        job: JobSpec,
        resolved_inputs: dict[str, Any],
        *,
        event_log: EventLog | None = None,
        cancel_event: threading.Event | None = None,
    ) -> JobResult:
        """Check again that the machine may run ``job``, now that its real inputs are known, and send it there."""
        origin = f"jobs.{job.job_id}.runs_on"
        assignment = self.assign(job.runs_on, private=job.private, required_extras=job.required_extras, origin=origin)
        target = job.target_machine or assignment.target_machine
        if target not in assignment.candidate_machines:
            raise ConfigError(
                code="YAM-SEC-001" if job.private else "YAM-CFG-016",
                origin=origin,
                cause=f"Machine '{target}' may not run this job.",
                hint=f"Allowed machines: {', '.join(assignment.candidate_machines)}.",
            )
        kind = self.inventory.machines[target].kind
        backend = self._backends.get(kind)
        if backend is None:
            raise StepExecutionError(
                code="YAM-RUN-019",
                stage=job.step,
                origin=job.job_id,
                cause=f"Machine '{target}' ({kind}) cannot run jobs yet: no executor is attached for it.",
                hint="Use runs_on or --limit to choose a machine of kind 'local'.",
            )
        routed = replace(job, target_machine=target, attempt_id=job.attempt_id or uuid.uuid4().hex)
        return backend.submit(routed, resolved_inputs, event_log=event_log, cancel_event=cancel_event)
