"""Hub: the paired workers, the queue of jobs for them, and the transfer of their files (S5, C1, D10).

Workers always connect to the hub, never the other way round. A worker only reaches its own current job: it asks for
one, keeps a lease alive with heartbeats, and gives back the result. A result that arrives after its lease was lost is
refused, so an old attempt can never replace a newer one. The hub only hashes and moves the files it gets, and never
loads them: a ``.joblib`` model can run any code.
"""

from __future__ import annotations

import hashlib
import json
import math
import re
import secrets
import shutil
import threading
import time
import uuid
import weakref
from collections.abc import Callable, Iterable, Iterator, Mapping
from contextlib import contextmanager
from dataclasses import asdict, dataclass, field, replace
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, BinaryIO, Literal

import yaml
from pydantic import ValidationError

from yamelias.core.cache import (
    _atomic_write_text,
    map_strings,
    pack_files,
    safe_job_dirname,
    safe_relative_path,
    sha256_path,
    unpack_files,
)
from yamelias.core.errors import ConfigError, DataError, StepExecutionError, YameliasError
from yamelias.core.events import EventLog
from yamelias.core.executor import (
    INPUT_URI,
    JOB_URI,
    JobResult,
    JobSpec,
    MachineAssignment,
    MachineStatus,
    _validate_ok_payload,
    from_uri,
)
from yamelias.core.inventory import (
    LOCAL_MACHINE,
    InventoryConfig,
    MachineCapabilities,
    MachineConfig,
    _check_ids,
    machine_problems,
)
from yamelias.core.manifest import sha256_file
from yamelias.core.registry import workflow_steps

DEFAULT_LEASE_SECONDS = 30.0
# How long a job waits for a worker that is not connected.
DEFAULT_WAIT_SECONDS = 60.0
PAIRING_SECONDS = 600
MAX_PAIRING_SECONDS = 24 * 3600
MAX_UPLOAD_BYTES = 8 * 1024**3
MAX_RESULT_BYTES = 16 * 1024**2
_COPY_BYTES = 1024 * 1024
_SHA256 = re.compile(r"[0-9a-f]{64}")
_POLL_SECONDS = 0.1
# Settings of the built-in steps that name a file to send, or a model that each machine must download itself.
_FILE_SETTINGS = frozenset({"file", "font_path"})
_MODEL_SETTINGS = frozenset({"base_model", "model_name", "sentence_model"})
_MANIFEST_BASE = frozenset({"schema_version", "job_id", "step", "run_id", "attempt", "outputs", "artifacts"})


class HubError(YameliasError):
    """A request that the hub refuses, with the HTTP status to answer."""

    stage = "hub"

    def __init__(self, http_status: int, code: str, cause: str, *, origin: str | None = None, hint: str | None = None) -> None:
        super().__init__(code, cause, origin=origin, hint=hint)
        self.http_status = http_status


def _hash_token(token: str) -> str:
    return hashlib.sha256(token.encode("utf-8", "surrogatepass")).hexdigest()


def _now() -> str:
    return datetime.now(UTC).isoformat()


def _bad_request(cause: str, hint: str | None = None) -> HubError:
    return HubError(400, "YAM-CFG-012", cause, hint=hint)


def _superseded(attempt_id: str) -> HubError:
    return HubError(
        409,
        "YAM-RUN-021",
        "This attempt is no longer the current one, so its result was discarded.",
        origin=attempt_id[:64],
        hint="Its lease expired, or the job was cancelled. The worker can ask for another job.",
    )


@dataclass
class WorkerRecord:
    """One paired worker, as it is saved. The token itself is never kept."""

    worker_id: str
    name: str
    token_sha256: str
    groups: list[str] = field(default_factory=list)
    allow_private: bool = False
    capabilities: dict[str, Any] | None = None
    paired_at: str = ""
    last_seen: str | None = None
    revoked: bool = False


@dataclass(frozen=True)
class _PairingToken:
    expires: float
    worker_id: str | None
    groups: tuple[str, ...]
    allow_private: bool


@dataclass
class _Input:
    """One file or folder that a job reads."""

    path: Path
    sha256: str
    source: dict[str, str]
    pending: bool = False  # announced as `transferring`, and not there yet

    @property
    def kind(self) -> Literal["file", "dir"]:
        return "dir" if self.path.is_dir() else "file"


@dataclass
class _Attempt:
    """One try of one job. It is current from the moment it is queued until it has a result."""

    job: JobSpec
    worker_id: str
    inputs: list[_Input]
    with_config: dict[str, Any]
    resolved_inputs: dict[str, Any]
    event_log: EventLog | None
    environment: Any
    state: Literal["queued", "leased", "committing"] = "queued"
    deadline: float = 0.0
    acknowledged: bool = False
    started: float | None = None
    queued: float = field(default_factory=time.monotonic)
    result: JobResult | None = None

    def emit(self, event: str, **kwargs: Any) -> None:
        if self.event_log is not None:
            self.event_log.emit(event, job_id=self.job.job_id, attempt=self.job.attempt, step=self.job.step, **kwargs)

    def finish(self, status: Literal["failed", "cancelled"], error: dict[str, Any], *, exit_code: int = -1) -> None:
        duration = round(time.monotonic() - (self.started or self.queued), 4)
        self.result = JobResult(self.job.job_id, status, self.job.attempt, exit_code, duration, error=error)

    def input_paths(self) -> dict[str, Path]:
        return {str(number): item.path for number, item in enumerate(self.inputs)}

    def request(self, lease_seconds: float) -> dict[str, Any]:
        """Describe the job to its worker, without any path of this machine."""
        return {
            "attempt_id": self.job.attempt_id,
            "job_id": self.job.job_id,
            "step": self.job.step,
            "run_id": self.job.run_id,
            "attempt": self.job.attempt,
            "timeout_seconds": self.job.timeout_seconds,
            "lease_seconds": lease_seconds,
            "with_config": self.with_config,
            "resolved_inputs": self.resolved_inputs,
            "inputs": [
                {"number": str(number), "name": _portable_name(item.path), "sha256": item.sha256, "kind": item.kind}
                for number, item in enumerate(self.inputs)
            ],
        }


@dataclass(frozen=True)
class _Upload:
    """A result that was received, checked, and not committed yet."""

    result: dict[str, Any]
    files: Path
    outputs: dict[str, Any]
    documents: dict[str, Any]


def _portable_name(path: Path) -> str:
    """Return a file name that is valid on every system. Steps may show it, so it stays the same if it can."""
    try:
        return safe_relative_path(path.name).name
    except DataError:
        return safe_job_dirname(path.name)


def _environment(capabilities: Mapping[str, Any] | None) -> Any:
    """Return what can change a result, to notice that a worker was updated between planning and running a job."""
    return None if capabilities is None else (capabilities.get("gpu"), capabilities.get("library_versions"))


class _InputCollector:
    """Replaces every path that a job reads by a number, and hashes the files to send."""

    def __init__(self, job: JobSpec) -> None:
        self._job = job
        self._builtin = job.step in workflow_steps()
        self._numbers: dict[Path, int] = {}
        self.inputs: list[_Input] = []

    def _add(self, raw: str, name: str) -> str:
        path = Path(raw).resolve()
        if path not in self._numbers:
            if not path.exists():
                raise StepExecutionError(
                    code="YAM-RUN-013", stage=self._job.step, origin=self._job.job_id, cause=f"Input '{name}' does not exist: {path}"
                )
            source = self._job.input_sources.get(raw) or {"from_job": "", "output": name}
            self._numbers[path] = len(self.inputs)
            self.inputs.append(_Input(path, sha256_path(path), source))
        return f"{INPUT_URI}{self._numbers[path]}"

    def resolved(self, inputs: dict[str, Any]) -> dict[str, Any]:
        return {slot: map_strings(value, lambda raw, slot=slot: self._add(raw, slot)) for slot, value in inputs.items()}

    def settings(self, value: Any, name: str = "with") -> Any:
        """Do the same with the files named in ``with:``."""
        if isinstance(value, dict):
            return {
                key: item if key.startswith("__") else self.settings(item, f"{name}.{key}") for key, item in value.items()
            }
        if isinstance(value, list):
            return [self.settings(item, name) for item in value]
        if not isinstance(value, str) or not value.strip():
            return value
        key = name.rpartition(".")[2]
        try:
            path = Path(value)
            is_file, is_dir = path.is_file(), path.is_dir()
        except (OSError, ValueError):  # a long text is not a path
            return value
        if is_file and (key in _FILE_SETTINGS or not self._builtin):
            return self._add(value, name)
        is_model = self._builtin and key in _MODEL_SETTINGS and (is_file or is_dir)
        if is_model or (not self._builtin and is_dir and path.is_absolute()):
            raise ConfigError(
                code="YAM-CFG-016",
                origin=f"jobs.{self._job.job_id}.{name}",
                cause=f"'{value}' is a folder of this computer, and settings do not send folders to other machines.",
                hint="Use a Hugging Face model id, which each machine downloads itself, pass it as an input, or run the job here.",
            )
        return value


class WorkerHub:
    """Owns the workers and the attempts in progress. Every method can be called from any thread."""

    def __init__(
        self,
        state_dir: Path,
        *,
        lease_seconds: float = DEFAULT_LEASE_SECONDS,
        wait_seconds: float = DEFAULT_WAIT_SECONDS,
    ) -> None:
        self.state_dir = Path(state_dir)
        self.lease_seconds = float(lease_seconds)
        self.wait_seconds = float(wait_seconds)
        self._changed = threading.Condition()  # its lock is reentrant, and guards everything below
        self._workers = self._load()
        self._pairing: dict[str, _PairingToken] = {}
        self._seen: dict[str, float] = {}
        self._attempts: dict[str, _Attempt] = {}
        # Thread of a run -> the machine chosen for its next job. A run that dies leaves nothing behind.
        self._reserved: weakref.WeakKeyDictionary[threading.Thread, str] = weakref.WeakKeyDictionary()
        self.executor = RemoteWorkerExecutor(self)

    # Saved state

    @property
    def _state_file(self) -> Path:
        return self.state_dir / "workers.json"

    def _load(self) -> dict[str, WorkerRecord]:
        if not self._state_file.exists():
            return {}
        try:
            saved = json.loads(self._state_file.read_text(encoding="utf-8"))["workers"]
            records = [WorkerRecord(**item) for item in saved]
            if not all(_SHA256.fullmatch(record.token_sha256) and isinstance(record.revoked, bool) for record in records):
                raise ValueError("invalid worker")
        except (OSError, ValueError, KeyError, TypeError) as exc:
            raise ConfigError(
                code="YAM-DAT-007",
                origin=str(self._state_file),
                cause=f"Could not read the paired workers: {type(exc).__name__}.",
                hint="Restore the file, or delete it and pair the workers again.",
            ) from exc
        return {record.worker_id: record for record in records}

    def _save(self) -> None:
        if not self.state_dir.exists():
            self.state_dir.mkdir(parents=True, mode=0o700)
        payload = {"schema_version": "1.0", "workers": [asdict(record) for record in self._workers.values()]}
        _atomic_write_text(self._state_file, json.dumps(payload, indent=2, ensure_ascii=False) + "\n")

    # Pairing and management

    def create_pairing_token(
        self,
        *,
        worker_id: str | None = None,
        groups: Iterable[str] = (),
        allow_private: bool | None = None,
        ttl_seconds: int = PAIRING_SECONDS,
        inventory: InventoryConfig | None = None,
    ) -> dict[str, Any]:
        """Make a token that pairs one worker, once. What it may do is decided here, never by the worker."""
        groups = list(groups)
        if not all(isinstance(group, str) for group in groups):
            raise _bad_request("The groups must be a list of names.")
        try:
            _check_ids([*groups, *([worker_id] if worker_id is not None else [])], "name")
        except ValueError as exc:
            raise _bad_request(str(exc)) from exc
        if isinstance(ttl_seconds, bool) or not 1 <= ttl_seconds <= MAX_PAIRING_SECONDS:
            raise _bad_request(f"A pairing token lasts from 1 to {MAX_PAIRING_SECONDS} seconds.")
        machine = inventory.machines.get(worker_id) if inventory and worker_id else None
        if worker_id is not None and (worker_id.lower() == LOCAL_MACHINE or (machine and machine.kind != "worker")):
            raise _bad_request(f"Machine '{worker_id}' cannot be a worker.")
        if allow_private is None:
            allow_private = machine is not None and machine.allow_private
        token = secrets.token_urlsafe(32)
        with self._changed:
            now = time.monotonic()
            self._pairing = {key: item for key, item in self._pairing.items() if item.expires > now}
            self._pairing[_hash_token(token)] = _PairingToken(now + ttl_seconds, worker_id, tuple(groups), allow_private)
        return {
            "pairing_token": token,
            "expires_in_seconds": ttl_seconds,
            "worker_id": worker_id,
            "groups": groups,
            "allow_private": allow_private,
        }

    @staticmethod
    def _clean_name(name: str) -> str:
        name = name.strip()
        if not name or len(name) > 80 or not name.isprintable():
            raise _bad_request("A worker name needs from 1 to 80 visible characters.")
        return name

    def pair(self, pairing_token: str, name: str) -> dict[str, Any]:
        """Exchange a pairing token for the permanent token of a new worker."""
        key = _hash_token(pairing_token)
        with self._changed:
            pairing = self._pairing.get(key)
            if pairing is None or pairing.expires <= time.monotonic():
                self._pairing.pop(key, None)
                raise HubError(
                    401, "YAM-SEC-002", "That pairing token is not valid.", hint="Each one works once and for a short time. Ask for a new one."
                )
            name = self._clean_name(name or pairing.worker_id or "")
            worker_id = pairing.worker_id or self._id_from_name(name)
            taken = next((w for w in self._workers.values() if w.worker_id.lower() == worker_id.lower() and not w.revoked), None)
            if taken is not None or worker_id.lower() == LOCAL_MACHINE:
                raise HubError(
                    409, "YAM-CFG-012", f"There is already a machine '{worker_id}'.", hint="Choose another name, or revoke that worker first."
                )
            del self._pairing[key]
            token = secrets.token_urlsafe(32)
            self._workers = {k: w for k, w in self._workers.items() if k.lower() != worker_id.lower()}
            self._workers[worker_id] = WorkerRecord(
                worker_id, name, _hash_token(token), list(pairing.groups), pairing.allow_private, paired_at=_now()
            )
            self._seen.pop(worker_id, None)
            self._save()
        return {"worker_id": worker_id, "name": name, "token": token}

    @staticmethod
    def _id_from_name(name: str) -> str:
        worker_id = re.sub(r"[^A-Za-z0-9._-]+", "-", name).strip("-._")
        try:
            _check_ids([worker_id], "name")
        except ValueError:
            return f"worker-{uuid.uuid4().hex[:8]}"
        return worker_id

    def _record(self, worker_id: str) -> WorkerRecord:
        record = self._workers.get(worker_id)
        if record is None:
            raise HubError(404, "YAM-DAT-007", f"There is no worker '{worker_id[:80]}'.")
        return record

    def _describe(self, record: WorkerRecord) -> dict[str, Any]:
        info = asdict(record)
        del info["token_sha256"]
        lease = self._lease_of(record.worker_id)
        active = {"run_id": lease.job.run_id, "job_id": lease.job.job_id, "attempt_id": lease.job.attempt_id} if lease else None
        return {**info, "online": self._is_online(record), "active_job": active}

    def list_workers(self) -> list[dict[str, Any]]:
        with self._changed:
            return [self._describe(record) for record in self._workers.values()]

    def rename(self, worker_id: str, name: str) -> dict[str, Any]:
        """Change the visible name. The id, which the inventory uses, stays."""
        with self._changed:
            record = self._record(worker_id)
            record.name = self._clean_name(name)
            self._save()
            return self._describe(record)

    def revoke(self, worker_id: str) -> dict[str, Any]:
        """Refuse a worker from now on. Its job is lost, so that a retry can go to another one."""
        with self._changed:
            record = self._record(worker_id)
            record.revoked = True
            self._save()
            for attempt in list(self._attempts.values()):
                if attempt.worker_id == worker_id and attempt.state != "committing":
                    self._lose(attempt, f"Worker '{worker_id}' was revoked.")
            return self._describe(record)

    def extend_inventory(self, inventory: InventoryConfig) -> InventoryConfig:
        """Add the paired workers that the inventory does not name, with what their pairing token allowed."""
        machines, groups = dict(inventory.machines), inventory.all_groups()
        with self._changed:
            for record in self._workers.values():
                known = {name.lower() for name in machines}
                clash = record.worker_id in groups or set(record.groups) & set(machines)
                if not record.revoked and record.worker_id.lower() not in known and not clash:
                    machines[record.worker_id] = MachineConfig(groups=record.groups, allow_private=record.allow_private)
        return inventory.model_copy(update={"machines": machines})

    # What the workers ask

    def is_worker_token(self, token: str) -> bool:
        with self._changed:
            return self._find(token) is not None

    def _find(self, token: str) -> WorkerRecord | None:
        given = _hash_token(token)
        return next(
            (w for w in self._workers.values() if secrets.compare_digest(w.token_sha256, given) and not w.revoked), None
        )

    def authenticate(self, token: str) -> str:
        """Return the id of the worker with this token, and note that it is connected."""
        with self._changed:
            record = self._find(token)
            if record is None:
                raise HubError(401, "YAM-SEC-002", "This worker is not paired, or it was revoked.", hint="Pair it again with a new pairing token.")
            self._seen[record.worker_id] = time.monotonic()
            record.last_seen = _now()
            self._changed.notify_all()
            return record.worker_id

    def _note_capabilities(self, worker_id: str, raw: dict[str, Any]) -> WorkerRecord:
        try:
            capabilities = MachineCapabilities.model_validate(raw).model_dump(mode="json", exclude_unset=True)
        except ValidationError as exc:
            raise _bad_request(f"Invalid capabilities: {exc.errors()[0]['msg']}") from exc
        record = self._record(worker_id)
        if record.capabilities != capabilities:
            record.capabilities = capabilities
            self._save()
            self._changed.notify_all()
        return record

    def register(self, worker_id: str, capabilities: dict[str, Any]) -> dict[str, Any]:
        with self._changed:
            record = self._note_capabilities(worker_id, capabilities)
            self._save()  # also keeps `last_seen`
            return {"worker_id": worker_id, "name": record.name, "lease_seconds": self.lease_seconds}

    def poll(self, worker_id: str, capabilities: dict[str, Any], blobs: list[Any]) -> dict[str, Any] | None:
        """Give the next job to a worker that is free. ``blobs`` are the hashes of the files it already has."""
        there = {sha for sha in blobs if isinstance(sha, str)}
        with self._changed:
            record = self._note_capabilities(worker_id, capabilities)
            held = self._lease_of(worker_id)
            if held is not None:
                if held.state == "committing":
                    return None
                if not held.acknowledged:  # the answer with this job was lost on the way
                    held.deadline = time.monotonic() + self.lease_seconds
                    return held.request(self.lease_seconds)
                self._lose(held, f"Worker '{worker_id}' restarted in the middle of the job.")
            for attempt in self._attempts.values():
                if attempt.worker_id != worker_id or attempt.state != "queued" or attempt.result is not None:
                    continue
                if (problem := self._refusal(attempt, record)) is not None:
                    attempt.finish("failed", problem.to_dict())
                    self._changed.notify_all()
                    continue
                attempt.state = "leased"
                attempt.deadline = time.monotonic() + self.lease_seconds
                self._announce_inputs(attempt, there)
                return attempt.request(self.lease_seconds)
            return None

    @staticmethod
    def _refusal(attempt: _Attempt, record: WorkerRecord) -> YameliasError | None:
        """Check the job against what the worker reports now, whatever was planned before."""
        job, origin = attempt.job, f"jobs.{attempt.job.job_id}.runs_on"
        if job.private and not record.allow_private:
            return ConfigError(
                code="YAM-SEC-001",
                origin=origin,
                cause=f"Blocked sending private data to '{record.worker_id}': it was paired without allow_private.",
                hint="Revoke the worker and pair it with a token that allows private data, or use another machine.",
            )
        machine = MachineConfig(capabilities=MachineCapabilities.model_validate(record.capabilities or {}))
        problems = machine_problems(machine, job.required_extras, job.required_versions, job.requires_gpu)
        if attempt.environment is not None and _environment(record.capabilities) != attempt.environment:
            problems.append("its libraries or GPU changed after this job was planned")
        if not problems:
            return None
        return ConfigError(
            code="YAM-CFG-016", origin=origin, cause=f"Worker '{record.worker_id}' cannot run this job: {'; '.join(problems)}."
        )

    @staticmethod
    def _announce_inputs(attempt: _Attempt, there: set[str]) -> None:
        for item in attempt.inputs:
            item.pending = item.sha256 not in there
            data = {**item.source, "machine": attempt.worker_id, "sha256": item.sha256}
            attempt.emit("transferring" if item.pending else "cache_hit", data=data)

    def _lease_of(self, worker_id: str) -> _Attempt | None:
        for attempt in self._attempts.values():
            if attempt.worker_id == worker_id and attempt.state != "queued" and attempt.result is None:
                if not self._expire(attempt):
                    return attempt
        return None

    def _current(self, worker_id: str, attempt_id: str) -> _Attempt | None:
        """Return an attempt only while it belongs to this worker and nobody has replaced it."""
        attempt = self._attempts.get(attempt_id)
        if attempt is None or attempt.worker_id != worker_id or attempt.state == "queued" or attempt.result is not None:
            return None
        return None if self._expire(attempt) else attempt

    def _expire(self, attempt: _Attempt) -> bool:
        if attempt.state != "leased" or time.monotonic() <= attempt.deadline:
            return False
        self._lose(attempt, f"Worker '{attempt.worker_id}' stopped answering for more than {self.lease_seconds:g} s.")
        return True

    def _lose(self, attempt: _Attempt, cause: str) -> None:
        if attempt.result is None:
            error = StepExecutionError(
                code="YAM-RUN-020",
                stage=attempt.job.step,
                origin=attempt.job.job_id,
                cause=cause,
                hint="Set `retries:` on the job to run it again on another machine.",
            )
            attempt.finish("failed", error.to_dict())
            self._changed.notify_all()

    def heartbeat(self, worker_id: str, attempt_id: str, *, state: str = "", arrived: Iterable[Any] = ()) -> dict[str, Any]:
        """Keep the lease of a job alive, and tell the worker whether it must stop."""
        with self._changed:
            attempt = self._current(worker_id, attempt_id)
            if attempt is None:
                return {"cancel": True}
            attempt.acknowledged = True
            attempt.deadline = time.monotonic() + self.lease_seconds
            self._note_progress(attempt, set(arrived), running=state == "running")
            return {"cancel": False, "lease_seconds": self.lease_seconds}

    @staticmethod
    def _note_progress(attempt: _Attempt, arrived: set[Any], *, running: bool) -> None:
        for item in attempt.inputs:
            if item.pending and (running or item.sha256 in arrived):
                item.pending = False
                attempt.emit("arrived", data={**item.source, "machine": attempt.worker_id, "sha256": item.sha256})
        if running and attempt.started is None:
            attempt.started = time.monotonic()
            data = {"runs_on": attempt.job.runs_on, "machine": attempt.worker_id, "attempt_id": attempt.job.attempt_id}
            attempt.emit("started", data=data)

    @contextmanager
    def _scratch(self) -> Iterator[Path]:
        folder = self.state_dir / "tmp" / uuid.uuid4().hex[:12]
        folder.mkdir(parents=True)
        try:
            yield folder
        finally:
            shutil.rmtree(folder, ignore_errors=True)

    @contextmanager
    def open_blob(self, worker_id: str, sha256: str) -> Iterator[Path]:
        """Give the bytes to send for an input: the file, or a tar of the folder. Only the current job's are given."""
        with self._changed:
            lease = self._lease_of(worker_id)
            item = next((i for i in lease.inputs if i.sha256 == sha256), None) if lease else None
            if lease is None or item is None:
                raise HubError(404, "YAM-DAT-007", "The current job of this worker does not read that file.")
            lease.acknowledged = True
            for other in lease.inputs:
                if other.sha256 == sha256 and not other.pending:  # its own copy was damaged
                    other.pending = True
                    lease.emit("transferring", data={**other.source, "machine": worker_id, "sha256": sha256})
        if item.kind == "file":
            yield item.path
            return
        with self._scratch() as folder:
            files = {f.relative_to(item.path).as_posix(): f for f in item.path.rglob("*") if f.is_file()}
            yield pack_files(folder / "blob.tar", files)

    # Results

    def check_current(self, worker_id: str, attempt_id: str) -> None:
        with self._changed:
            if self._current(worker_id, attempt_id) is None:
                raise _superseded(attempt_id)

    def complete(self, worker_id: str, attempt_id: str, stream: BinaryIO, length: int, sha256: str) -> dict[str, Any]:
        """Receive the result of a job, check all of it, and only then commit it if the attempt is still current."""
        with self._scratch() as folder:
            archive = folder / "result.tar"
            self._receive(stream, length, sha256, archive)
            with self._changed:
                attempt = self._current(worker_id, attempt_id)
                if attempt is None:
                    raise _superseded(attempt_id)
            try:
                upload = _read_upload(archive, folder / "x", attempt)
            except YameliasError as exc:
                with self._changed:
                    if self._current(worker_id, attempt_id) is attempt:
                        attempt.finish("failed", exc.to_dict())
                        self._changed.notify_all()
                raise HubError(400, exc.code, exc.cause, origin=exc.origin) from exc
            with self._changed:
                if self._current(worker_id, attempt_id) is not attempt:
                    raise _superseded(attempt_id)
                self._note_progress(attempt, set(), running=upload.result["status"] == "ok")
                attempt.state = "committing"  # from here on, nothing else can end this attempt
            result = None
            try:
                result = _commit(attempt, upload)
            finally:
                with self._changed:
                    if result is None:
                        cause = f"Could not store the result of worker '{worker_id}'."
                        error = StepExecutionError(code="YAM-RUN-000", stage=attempt.job.step, origin=attempt.job.job_id, cause=cause)
                        attempt.finish("failed", error.to_dict())
                    else:
                        attempt.result = result
                    self._changed.notify_all()
        return {"accepted": True}

    @staticmethod
    def _receive(stream: BinaryIO, length: int, sha256: str, target: Path) -> None:
        digest, left = hashlib.sha256(), length
        with target.open("wb") as fh:
            while left > 0:
                chunk = stream.read(min(_COPY_BYTES, left))
                if not chunk:
                    raise ConnectionError("The worker disconnected before the end of its upload.")
                digest.update(chunk)
                fh.write(chunk)
                left -= len(chunk)
        if digest.hexdigest() != sha256:
            raise HubError(400, "YAM-DAT-007", "The upload was damaged on the way.", hint="Send it again.")

    # What the executor asks

    def _is_online(self, record: WorkerRecord) -> bool:
        seen = self._seen.get(record.worker_id)
        return seen is not None and not record.revoked and time.monotonic() - seen <= self.lease_seconds

    def machine_status(self, name: str) -> MachineStatus:
        with self._changed:
            record = self._workers.get(name)
            if record is None or record.revoked:
                return MachineStatus(available=False)
            has = MachineCapabilities.model_validate(record.capabilities) if record.capabilities is not None else None
            states = [a.state for a in self._attempts.values() if a.worker_id == name and a.result is None]
            queued = states.count("queued")
            reserved = list(self._reserved.values()).count(name)
            return MachineStatus(self._is_online(record), record.allow_private, has, len(states) - queued, queued + reserved)

    def reserve(self, choose: Callable[[], MachineAssignment]) -> MachineAssignment:
        """Choose a machine while nobody else can, and count the next job of this thread on it until it is queued."""
        with self._changed:
            self.release()
            chosen = choose()
            self._reserved[threading.current_thread()] = chosen.target_machine
            return chosen

    def release(self) -> None:
        """Forget the reservation of this thread, if there is one."""
        with self._changed:
            self._reserved.pop(threading.current_thread(), None)

    def _check_paired(self, name: str) -> WorkerRecord:
        record = self._workers.get(name)
        if record is None or record.revoked:
            raise StepExecutionError(
                code="YAM-RUN-019",
                stage="hub",
                origin=name,
                cause=f"Machine '{name}' has no paired worker.",
                hint=f"Create a token with `yamelias worker pair-token --worker-id {name}` and use it on that machine.",
            )
        return record

    def wait_for_machine(self, name: str, cancel_event: threading.Event | None = None) -> None:
        """Wait until a worker is connected. Return early if the run is cancelled."""
        deadline = time.monotonic() + self.wait_seconds
        with self._changed:
            while not (cancel_event is not None and cancel_event.is_set()):
                record = self._check_paired(name)
                if self._is_online(record) and record.capabilities is not None:
                    return
                if time.monotonic() >= deadline:
                    raise self._offline(name)
                self._changed.wait(_POLL_SECONDS)

    def _offline(self, name: str) -> StepExecutionError:
        return StepExecutionError(
            code="YAM-RUN-020",
            stage="hub",
            origin=name,
            cause=f"Worker '{name}' was not connected for {self.wait_seconds:g} s.",
            hint=f"Start it on that machine with `yamelias worker start` ('{name}').",
        )

    def run(self, attempt: _Attempt, cancel_event: threading.Event | None) -> JobResult:
        """Queue an attempt and wait for its result."""
        last_online = time.monotonic()
        with self._changed:
            record = self._check_paired(attempt.worker_id)
            attempt.environment = _environment(record.capabilities)
            self._attempts[attempt.job.attempt_id] = attempt
            self.release()  # from now on the attempt itself counts
            try:
                while attempt.result is None:
                    if cancel_event is not None and cancel_event.is_set() and attempt.state != "committing":
                        self._cancel(attempt)
                    elif attempt.state == "queued":
                        if self._is_online(record):
                            last_online = time.monotonic()
                        elif time.monotonic() - last_online >= self.wait_seconds:
                            attempt.finish("failed", self._offline(attempt.worker_id).to_dict())
                    else:
                        self._expire(attempt)
                    if attempt.result is None:
                        self._changed.wait(_POLL_SECONDS)
            finally:
                # From now on the worker is told to stop, and its result is refused.
                del self._attempts[attempt.job.attempt_id]
        return attempt.result

    @staticmethod
    def _cancel(attempt: _Attempt) -> None:
        cause = f"Job '{attempt.job.job_id}' was cancelled."
        error = StepExecutionError(code="YAM-RUN-011", stage=attempt.job.step, origin=attempt.job.job_id, cause=cause)
        attempt.finish("cancelled", error.to_dict())

    def cancel(self, matches: Callable[[JobSpec], bool]) -> int:
        with self._changed:
            found = [a for a in self._attempts.values() if a.result is None and a.state != "committing" and matches(a.job)]
            for attempt in found:
                self._cancel(attempt)
            self._changed.notify_all()
            return len(found)

    def close(self) -> None:
        """Stop the jobs in progress and keep when each worker was last seen."""
        with self._changed:
            self.cancel(lambda job: True)
            if self._workers and self._state_file.exists():
                self._save()


def _invalid_upload(cause: str) -> DataError:
    return DataError(code="YAM-DAT-007", origin="job_result", cause=f"The worker sent an invalid result: {cause}")


def _read_upload(archive: Path, target: Path, attempt: _Attempt) -> _Upload:
    """Extract and check the result of a worker. Nothing is written outside ``target``."""
    found = unpack_files(archive, target)
    raw = found.pop("result.json", None)
    if raw is None or raw.stat().st_size > MAX_RESULT_BYTES:
        raise _invalid_upload("result.json is missing or too large.")
    try:
        result = json.loads(raw.read_text(encoding="utf-8"))
    except (ValueError, RecursionError) as exc:
        raise _invalid_upload("result.json is not valid JSON.") from exc
    if not isinstance(result, dict) or result.get("status") not in {"ok", "failed"}:
        raise _invalid_upload("it has no valid status.")
    hashes, documents = result.get("artifacts"), result.get("documents")
    if not isinstance(hashes, dict) or not isinstance(documents, dict):
        raise _invalid_upload("'artifacts' and 'documents' must be objects.")
    if set(found) != {f"files/{name}" for name in hashes}:
        raise _invalid_upload("its files are not the ones it lists.")
    for name, expected in hashes.items():
        if sha256_file(found[f"files/{name}"]) != expected:
            raise _invalid_upload(f"'{name}' does not match its SHA-256.")
    for name in documents:
        if "/" in name or safe_relative_path(name).suffix not in {".json", ".yml"} or name in hashes:
            raise _invalid_upload(f"unexpected document '{name}'.")

    job_dir, inputs = Path(attempt.job.job_dir), attempt.input_paths()

    def output_path(text: str) -> str:
        # Any other path would let a worker make the hub read, save or send one of its own files.
        if not text.startswith(JOB_URI):
            raise DataError(code="YAM-SEC-004", origin="job_result", cause=f"Output {text[:200]!r} is not a file of the job.")
        return from_uri(text, job_dir, inputs)

    if result["status"] == "ok" and isinstance(problem := _validate_ok_payload({**result, "manifest_path": None}), str):
        raise _invalid_upload(problem)
    outputs = map_strings(result.get("outputs") or {}, output_path)
    local = map_strings(documents, lambda text: from_uri(text, job_dir, inputs))
    return _Upload(result, target / "files", outputs, local)


def _commit(attempt: _Attempt, upload: _Upload) -> JobResult:
    """Move a checked result into the folder of the job, as if the job had run here."""
    from yamelias.cli.workflow_worker import write_job_manifest

    job, result, job_dir = attempt.job, upload.result, Path(attempt.job.job_dir)
    job_dir.mkdir(parents=True, exist_ok=True)
    if upload.files.is_dir():
        for item in upload.files.iterdir():
            shutil.move(item, job_dir / item.name)
    for name, content in upload.documents.items():
        if name.endswith(".yml"):
            text = yaml.safe_dump(content, sort_keys=False, allow_unicode=True)
        else:
            text = json.dumps(content, indent=2, ensure_ascii=False) + "\n"
        (job_dir / name).write_text(text, encoding="utf-8")

    duration, code = result.get("duration_seconds"), result.get("exit_code")
    seconds = float(duration) if isinstance(duration, int | float) and math.isfinite(duration) else 0.0
    done = JobResult(
        job.job_id,
        "failed",
        job.attempt,
        code if isinstance(code, int) else -1,
        seconds,
        stdout_log=job_dir / "stdout.log",
        stderr_log=job_dir / "stderr.log",
    )
    if result["status"] == "failed":
        given = result.get("error") if isinstance(result.get("error"), dict) else {}
        error = {key: str(given[key])[:4000] for key in ("code", "stage", "origin", "cause", "hint") if given.get(key) is not None}
        return replace(done, error={"code": "YAM-RUN-000", "cause": "The job failed on its worker.", **error})

    manifest = upload.documents.get("job_manifest.json")
    extra = {key: value for key, value in manifest.items() if key not in _MANIFEST_BASE} if isinstance(manifest, dict) else {}
    # The hashes of the documents changed with their paths, so the manifest is written again.
    manifest_path = write_job_manifest(
        job_dir,
        job_id=job.job_id,
        step=job.step,
        run_id=job.run_id,
        attempt=job.attempt,
        outputs=upload.outputs,
        extra={**extra, "machine": attempt.worker_id},
    )
    rows = [{**row, "job_id": job.job_id} for row in result.get("leaderboard_rows") or []]
    metrics = dict(result.get("metrics") or {})
    payload = {
        "status": "ok",
        "outputs": upload.outputs,
        "metrics": metrics,
        "leaderboard_rows": rows,
        "manifest_path": str(manifest_path),
    }
    (job_dir / "job_result.json").write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return replace(
        done, status="ok", exit_code=0, outputs=upload.outputs, metrics=metrics, manifest_path=manifest_path, leaderboard_rows=rows
    )


class RemoteWorkerExecutor:
    """Runs jobs on the paired workers of a hub, behind the same interface as local processes (D2)."""

    def __init__(self, hub: WorkerHub) -> None:
        self._hub = hub

    def machine_status(self, name: str) -> MachineStatus:
        return self._hub.machine_status(name)

    def wait_for_machine(self, name: str, cancel_event: threading.Event | None = None) -> None:
        self._hub.wait_for_machine(name, cancel_event)

    def reserve(self, choose: Callable[[], MachineAssignment]) -> MachineAssignment:
        return self._hub.reserve(choose)

    def release(self) -> None:
        self._hub.release()

    def cancel(self, job_id: str) -> bool:
        return self._hub.cancel(lambda job: job.job_id == job_id) > 0

    def cancel_all(self) -> int:
        return self._hub.cancel(lambda job: True)

    def submit(
        self,
        job: JobSpec,
        resolved_inputs: dict[str, Any],
        *,
        event_log: EventLog | None = None,
        cancel_event: threading.Event | None = None,
    ) -> JobResult:
        """Send ``job`` to the worker ``job.target_machine`` and wait for its result."""
        if not job.target_machine:
            raise ConfigError(code="YAM-CFG-016", origin=f"jobs.{job.job_id}.runs_on", cause="This job has no target machine.")
        job = replace(job, attempt_id=job.attempt_id or uuid.uuid4().hex)
        collector = _InputCollector(job)
        resolved = collector.resolved(resolved_inputs)
        settings = collector.settings(job.with_config)
        attempt = _Attempt(job, job.target_machine, collector.inputs, settings, resolved, event_log, None)
        result = self._hub.run(attempt, cancel_event)
        data: dict[str, Any] = {
            "duration_seconds": result.duration_seconds, "machine": attempt.worker_id, "attempt_id": job.attempt_id
        }
        if result.status == "ok":
            data["outputs"] = result.outputs
            if job.cache_key:
                data["cache_key"] = job.cache_key
            attempt.emit("finished", data=data)
        else:
            if (result.error or {}).get("code") == "YAM-RUN-020":
                data["reason"] = "worker_lost"
            attempt.emit("cancelled" if result.status == "cancelled" else "failed", error=result.error, data=data)
        return result
