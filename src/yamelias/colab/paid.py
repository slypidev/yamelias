"""Run jobs on Colab with paid compute units, through the ``colab`` command of ``google-colab-cli`` (S5, D11).

Each job gets its own runtime, which is always given back at the end: a forgotten one keeps spending compute units.
The command has no JSON output, so what runs on Colab prints one marked line of JSON.
"""

from __future__ import annotations

import json
import math
import re
import shutil
import subprocess
import sys
import tempfile
import threading
import time
import uuid
from collections.abc import Callable
from dataclasses import replace
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from yamelias.colab.handover import (
    BUNDLE_ARCHIVE,
    RESULTS_ARCHIVE,
    Ticket,
    build_bundle,
    cancelled_result,
    checked_results,
    commit_results,
    emit_colab,
    job_script,
)
from yamelias.core.cache import unpack_files
from yamelias.core.errors import DataError, StepExecutionError, YameliasError
from yamelias.core.events import EventLog
from yamelias.core.executor import JobResult, JobSpec, stop_process_tree
from yamelias.core.inventory import InventoryConfig
from yamelias.core.manifest import sha256_file

# ``runner_fn(command, timeout=seconds, cancel_event=event or None)``. Without an event the command must not be cut short.
RunnerFn = Callable[..., "subprocess.CompletedProcess[str]"]

DEFAULT_ACCELERATOR = "T4"
# Accelerator of `colab new --gpu` -> how nvidia-smi names it.
GPU_NAMES = {
    "T4": r"\bT4\b",
    "L4": r"\bL4\b",
    "G4": r"\bRTX PRO 6000\b",
    "A100": r"\bA100\b",
    "H100": r"\bH100\b",
}
CHECKPOINT_DIR = "checkpoints"
CHECKPOINT_NOTE = "colab_sync.json"
# Colab closes every runtime after a day at most.
MAX_JOB_SECONDS = 24 * 3600.0
COMMAND_SECONDS = 180.0
PROVISION_SECONDS = 900.0
TRANSFER_SECONDS = 3600.0
STOP_TRIES = 3
MAX_MISSED_POLLS = 5
_MARK = "YAMELIAS_JSON "
_REMOTE_STATUS = "/content/yamelias_status.json"
_REMOTE_CHECKPOINT = "yamelias_checkpoint.tar"

_GPU_SCRIPT = """\
import json, subprocess
try:
    names = subprocess.run(["nvidia-smi", "--query-gpu=name", "--format=csv,noheader"], capture_output=True, text=True).stdout
except OSError:
    names = ""
print({mark!r} + json.dumps({{"gpu": names.strip()}}))
"""

# The job runs in its own process, so that this command returns at once and the kernel stays free for the next ones.
_START_SCRIPT = """\
import json, subprocess, sys
from pathlib import Path
Path("/content/yamelias_job.py").write_text({job!r}, encoding="utf-8")
Path("/content/yamelias_driver.py").write_text({driver!r}, encoding="utf-8")
Path({status!r}).unlink(missing_ok=True)
with open("/content/yamelias_run.log", "w") as log:
    process = subprocess.Popen(
        [sys.executable, "/content/yamelias_driver.py"], cwd="/content", stdin=subprocess.DEVNULL,
        stdout=log, stderr=subprocess.STDOUT, start_new_session=True,
    )
Path("/content/yamelias_pid").write_text(str(process.pid))
print({mark!r} + json.dumps({{"pid": process.pid}}))
"""

_DRIVER = """\
import json, os, runpy, traceback
state = "failed"
try:
    runpy.run_path("/content/yamelias_job.py", run_name="__main__")
    state = "done"
except BaseException:
    traceback.print_exc()
finally:
    with open("/content/yamelias_status.tmp", "w") as fh:
        json.dump({"state": state}, fh)
    os.replace("/content/yamelias_status.tmp", "/content/yamelias_status.json")
"""

_POLL_SCRIPT = """\
import hashlib, json, re, tarfile, time
from pathlib import Path

def alive():
    try:
        pid = Path("/content/yamelias_pid").read_text()
        return Path(f"/proc/{{pid}}/stat").read_text().rpartition(")")[2].split()[0] != "Z"
    except OSError:
        return False

def state():
    running = alive()  # asked first: the status is written before the process ends
    try:
        return json.loads(Path({status!r}).read_text())["state"]
    except OSError:
        return "running" if running else "lost"

def checkpoint(job, last):
    newest = {{}}
    for folder in job.rglob("checkpoint-*"):
        number = re.fullmatch(r"checkpoint-(\\d+)", folder.name)
        files = [path for path in folder.rglob("*") if path.is_file()] if number and folder.is_dir() else []
        # A checkpoint that changed just now may be half written.
        if files and time.time() - max(path.stat().st_mtime for path in files) >= 5:
            newest[folder.parent] = max(newest.get(folder.parent, (0, [])), (int(number[1]), files))
    files = sorted(path for _, found in newest.values() for path in found)
    signature = hashlib.sha256(repr([(str(p), p.stat().st_size, p.stat().st_mtime_ns) for p in files]).encode()).hexdigest()
    if not files or signature == last:
        return None
    target = Path("/content") / {archive!r}
    with tarfile.open(target, "w", format=tarfile.PAX_FORMAT) as tar:
        for path in files:
            tar.add(path, arcname=path.relative_to(job).as_posix())
    with target.open("rb") as fh:
        return {{"signature": signature, "sha256": hashlib.file_digest(fh, "sha256").hexdigest()}}

reply = {{"state": state()}}
if reply["state"] != "running":
    log = Path("/content/yamelias_run.log")
    reply["log"] = log.read_text(errors="replace")[-2000:] if log.is_file() else ""
    try:
        reply["job_ok"] = json.loads((Path({job_dir!r}) / "job_result.json").read_text())["status"] == "ok"
    except (OSError, ValueError, KeyError):
        reply["job_ok"] = False
if {want_checkpoint!r}:
    try:
        reply["checkpoint"] = checkpoint(Path({job_dir!r}), {last!r})
    except OSError as exc:
        reply["checkpoint_error"] = str(exc)
print({mark!r} + json.dumps(reply))
"""


class _Cancelled(Exception):
    pass


class _TimedOut(Exception):
    pass


def _unavailable(cause: str, hint: str | None = None, origin: str = "colab_paid") -> StepExecutionError:
    return StepExecutionError(code="YAM-RUN-023", stage="colab", origin=origin, cause=cause, hint=hint)


def run_command(command: list[str], *, timeout: float, cancel_event: threading.Event | None) -> subprocess.CompletedProcess[str]:
    """Run ``command`` and capture its output. It has no input, so a sign-in prompt fails instead of waiting forever.

    Without ``cancel_event``, Ctrl+C waits for the command: a runtime that is being created or closed must not be lost.
    """
    process = subprocess.Popen(
        command,
        stdin=subprocess.DEVNULL,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        encoding="utf-8",
        errors="replace",
        start_new_session=True,  # Ctrl+C in the terminal reaches only yamelias
    )
    deadline = time.monotonic() + timeout
    interrupted: KeyboardInterrupt | None = None
    try:
        while True:
            try:
                out, err = process.communicate(timeout=0.2)
                break
            except subprocess.TimeoutExpired:
                if time.monotonic() >= deadline:
                    raise subprocess.TimeoutExpired(command, timeout) from None
                if cancel_event is not None and cancel_event.is_set():
                    raise _Cancelled from None
            except KeyboardInterrupt as exc:
                if cancel_event is not None:
                    raise
                interrupted = exc
    finally:
        stop_process_tree(process)
    if interrupted is not None:
        raise interrupted
    return subprocess.CompletedProcess(command, process.returncode, out, err)


def _number(label: str, text: str) -> float | None:
    found = re.search(rf"{label}:\s*(-?[\d,]*\.?\d+)", text, re.IGNORECASE)
    value = float(found.group(1).replace(",", "")) if found else math.nan
    return value if math.isfinite(value) else None


class _Runtime:
    """One Colab runtime, for one job."""

    def __init__(
        self,
        job: JobSpec,
        *,
        cli_bin: str,
        runner_fn: RunnerFn,
        event_log: EventLog | None,
        cancel_event: threading.Event | None,
        scratch: Path,
        poll_seconds: float,
        sync_seconds: float,
    ) -> None:
        self.job = job
        self.name = f"yamelias-{job.attempt_id[:12]}"
        self._cli, self._run, self._log = cli_bin, runner_fn, event_log
        self._cancel = cancel_event if cancel_event is not None else threading.Event()
        self._scratch = scratch
        self._poll_seconds, self._sync_seconds = poll_seconds, sync_seconds
        self._deadline = math.inf
        self._signature = ""
        self._maybe_orphaned = False

    def emit(self, name: str, message: str, **data: Any) -> None:
        emit_colab(self._log, name, self.job, message, session=self.name, attempt_id=self.job.attempt_id, **data)

    # Commands

    def _check(self) -> None:
        if self._cancel.is_set():
            raise _Cancelled
        if time.monotonic() >= self._deadline:
            raise _TimedOut

    def _call(self, *args: str, timeout: float = COMMAND_SECONDS, must_finish: bool = False) -> subprocess.CompletedProcess[str]:
        """Run one `colab` command. One that ``must_finish`` ignores cancellation and the time limit of the job."""
        if not must_finish:
            self._check()
            timeout = min(timeout, max(0.1, self._deadline - time.monotonic()))
        try:
            reply = self._run([self._cli, *args], timeout=timeout, cancel_event=None if must_finish else self._cancel)
        except subprocess.TimeoutExpired as exc:
            if not must_finish:
                self._check()
            raise _unavailable(f"`colab {args[0]}` did not finish in {timeout:g} s.") from exc
        except OSError as exc:
            raise _unavailable(
                f"Could not run '{self._cli}': {type(exc).__name__}: {exc}",
                "Install it on Linux, macOS or WSL with `pip install google-colab-cli`, and sign in once with `colab usage`.",
            ) from exc
        if not must_finish:
            self._check()
        return reply

    def _must(self, *args: str, timeout: float = COMMAND_SECONDS, must_finish: bool = False) -> str:
        reply = self._call(*args, timeout=timeout, must_finish=must_finish)
        if reply.returncode != 0:
            raise _unavailable(f"`colab {args[0]}` failed with code {reply.returncode}: {_last_lines(reply)}")
        return reply.stdout or ""

    def _script(self, text: str, *, must_finish: bool = False, timeout: float = COMMAND_SECONDS) -> dict[str, Any]:
        """Run Python code on the runtime and return the JSON that it prints."""
        path = self._scratch / "step.py"
        path.write_text(text, encoding="utf-8")
        output = self._must(
            "exec", "-s", self.name, "-f", str(path), "--timeout", str(int(timeout)), timeout=timeout + 30, must_finish=must_finish
        )
        lines = [line for line in output.splitlines() if line.startswith(_MARK)]
        try:
            reply = json.loads(lines[-1].removeprefix(_MARK))
        except (IndexError, ValueError) as exc:
            raise _unavailable("Colab gave an unexpected answer.") from exc
        return reply if isinstance(reply, dict) else {}

    # Before spending anything

    def check_balance(self, accelerator: str) -> None:
        """Refuse to start without compute units, and warn that the job will spend them."""
        reply = self._call("usage")
        if reply.returncode != 0:
            raise _unavailable(
                f"Could not read your Colab balance: {_last_lines(reply)}", "Sign in with `colab usage` in a terminal, then try again."
            )
        balance, rate = _number("Current balance", reply.stdout or ""), _number("Usage rate", reply.stdout or "")
        if balance is None:
            raise _unavailable("`colab usage` did not tell the compute units left.", "Update google-colab-cli, and check `colab usage`.")
        if balance <= 0:
            raise _unavailable(
                f"There are no paid compute units left (balance: {balance:g}).",
                "Buy compute units with `colab pay`, or use a machine of kind 'colab_free'.",
            )
        self.emit(
            "cost_warning",
            f"This job will spend paid compute units on a {accelerator} until it ends. {balance:g} are left.",
            accelerator=accelerator,
            compute_units_left=balance,
            usage_rate_per_hour=rate,
        )

    # The job

    def start_clock(self) -> None:
        self._deadline = time.monotonic() + min(self.job.timeout_seconds or MAX_JOB_SECONDS, MAX_JOB_SECONDS)

    def provision(self, accelerator: str) -> None:
        """Create the runtime and check that Colab really gave the GPU."""
        self._check()
        self._maybe_orphaned = True  # until the command ends, nobody knows whether the runtime exists
        reply = self._call("new", "-s", self.name, "--gpu", accelerator, timeout=PROVISION_SECONDS, must_finish=True)
        self._maybe_orphaned = False
        if reply.returncode != 0:
            raise _unavailable(
                f"Colab did not give a runtime with a {accelerator}: {_last_lines(reply)}", "Try later, or set another colab_accelerator."
            )
        self._check()
        gpu = str(self._script(_GPU_SCRIPT.format(mark=_MARK)).get("gpu") or "")
        if not re.search(GPU_NAMES[accelerator], gpu, re.IGNORECASE):
            raise _unavailable(f"Colab gave {gpu or 'no GPU'} instead of a {accelerator}.", "Try later, or set another colab_accelerator.")
        usage = self._call("usage")
        rate = _number("Usage rate", usage.stdout or "") if usage.returncode == 0 else None
        left = _number("Current balance", usage.stdout or "") if usage.returncode == 0 else None
        hours = round(left / rate, 1) if rate and left and rate > 0 else None
        cost = f" It spends {rate:g} compute units per hour, enough for about {hours:g} h." if hours is not None else ""
        self.emit("runtime_ready", f"Colab gave a {gpu}.{cost}", gpu=gpu, usage_rate_per_hour=rate, hours_left=hours)

    def run(self, bundle: Path) -> Path:
        """Send the bundle, run it, and return the archive with its results."""
        self._must("upload", "-s", self.name, str(bundle), f"content/{BUNDLE_ARCHIVE}", timeout=TRANSFER_SECONDS)
        pid = self._script(_START_SCRIPT.format(job=job_script(self.job), driver=_DRIVER, status=_REMOTE_STATUS, mark=_MARK)).get("pid")
        if self._log is not None:
            data = {"runs_on": self.job.runs_on, "machine": self.job.target_machine, "attempt_id": self.job.attempt_id, "pid": pid}
            self._log.emit("started", job_id=self.job.job_id, attempt=self.job.attempt, step=self.job.step, data=data)
        status = self._watch()
        if status.get("state") != "done" or status.get("job_ok") is False:
            self.rescue_checkpoints()
        if status.get("state") != "done":
            raise StepExecutionError(
                code="YAM-RUN-000",
                stage=self.job.step,
                origin=self.job.job_id,
                cause=f"The job stopped on Colab without results. {str(status.get('log') or '')[-1500:]}".strip(),
            )
        archive = self._scratch / RESULTS_ARCHIVE
        self._must("download", "-s", self.name, f"content/{RESULTS_ARCHIVE}", str(archive), timeout=TRANSFER_SECONDS)
        return archive

    def _poll(self, *, want_checkpoint: bool, must_finish: bool = False) -> dict[str, Any]:
        script = _POLL_SCRIPT.format(
            status=_REMOTE_STATUS,
            archive=_REMOTE_CHECKPOINT,
            want_checkpoint=want_checkpoint,
            job_dir=f"/content/yamelias_{self.job.attempt_id[:12]}/job",
            last=self._signature,
            mark=_MARK,
        )
        return self._script(script, must_finish=must_finish)

    def _watch(self) -> dict[str, Any]:
        """Wait for the job, copying its checkpoints from time to time. A few answers may get lost on the way."""
        synced, missed = time.monotonic(), 0
        while True:
            self._cancel.wait(max(0.0, min(self._poll_seconds, self._deadline - time.monotonic())))
            self._check()
            want = time.monotonic() - synced >= self._sync_seconds
            try:
                status = self._poll(want_checkpoint=want)
            except StepExecutionError as exc:
                missed += 1
                if missed >= MAX_MISSED_POLLS:
                    raise StepExecutionError(
                        code="YAM-RUN-020",
                        stage=self.job.step,
                        origin=self.job.job_id,
                        cause=f"Colab stopped answering: {exc.cause}",
                        hint="Set `retries:` on the job to run it again.",
                    ) from exc
                continue
            missed = 0
            if want:
                synced = time.monotonic()
                self._sync_checkpoint(status)
            if status.get("state") != "running":
                return status

    # Checkpoints

    def _sync_checkpoint(self, status: dict[str, Any], *, must_finish: bool = False) -> None:
        """Copy the newest checkpoints here. The job goes on if that fails."""
        offer = status.get("checkpoint")
        if not isinstance(offer, dict):
            if status.get("checkpoint_error"):
                self.emit("checkpoint_failed", f"Could not copy a checkpoint: {status['checkpoint_error']}")
            return
        archive = self._scratch / _REMOTE_CHECKPOINT
        try:
            source = f"content/{_REMOTE_CHECKPOINT}"
            self._must("download", "-s", self.name, source, str(archive), timeout=TRANSFER_SECONDS, must_finish=must_finish)
            if sha256_file(archive) != offer.get("sha256"):
                raise DataError(code="YAM-DAT-007", origin=CHECKPOINT_DIR, cause="The checkpoint does not match its SHA-256.")
            files = store_checkpoint(archive, Path(self.job.job_dir), self.job.attempt_id)
        except (YameliasError, OSError) as exc:
            self.emit("checkpoint_failed", f"Could not copy a checkpoint: {exc}")
            return
        finally:
            archive.unlink(missing_ok=True)
        self._signature = str(offer.get("signature") or "")
        self.emit("checkpoint_synced", f"Copied a checkpoint with {files} files.", files=files, sha256=offer["sha256"])

    def rescue_checkpoints(self) -> None:
        """Copy the last checkpoints before closing a runtime whose job did not end well."""
        try:
            self._sync_checkpoint(self._poll(want_checkpoint=True, must_finish=True), must_finish=True)
        except YameliasError as exc:
            self.emit("checkpoint_failed", f"Could not copy a checkpoint: {exc.cause}")

    # The end

    def teardown(self) -> None:
        """Give the runtime back, whatever happened before, and record whether it worked."""
        interrupted: KeyboardInterrupt | None = None
        released, detail = False, ""
        for tried in range(STOP_TRIES):
            try:
                if tried:
                    time.sleep(min(self._poll_seconds, 5.0))
                reply = self._call("stop", "-s", self.name, must_finish=True)
            except KeyboardInterrupt as exc:  # try again: leaving now would keep spending
                interrupted, detail = exc, "interrupted"
                continue
            except YameliasError as exc:
                detail = exc.cause
                continue
            detail = _last_lines(reply)
            gone = "not found" in f"{reply.stdout}{reply.stderr}".lower()
            released = reply.returncode == 0 or (gone and not self._maybe_orphaned)
            if released or gone:
                break
        if released:
            self.emit("colab_teardown", "The Colab runtime was closed.", success=True)
        else:
            message = (
                f"Could not confirm that the Colab runtime '{self.name}' was closed, and it may still spend compute units. "
                "Check `colab sessions`, and close it with `colab stop -s <name>`."
            )
            self.emit("colab_teardown", message, success=False, detail=detail)
            print(f"Warning: {message}", file=sys.stderr)
        if interrupted is not None:
            raise interrupted


def _last_lines(reply: subprocess.CompletedProcess[str]) -> str:
    text = " ".join(f"{reply.stderr or ''}\n{reply.stdout or ''}".split())
    return text[-500:] or "no message"


def store_checkpoint(archive: Path, job_dir: Path, attempt_id: str) -> int:
    """Replace ``checkpoints/`` with the content of an untrusted tar, all of it or nothing. Return how many files it has."""
    target = job_dir / CHECKPOINT_DIR
    fresh, old = (job_dir / f".colab_{word}_{uuid.uuid4().hex[:8]}" for word in ("checkpoint", "old"))
    try:
        found = unpack_files(archive, fresh)
        note = {"attempt_id": attempt_id, "synced_at": datetime.now(UTC).isoformat(), "files": len(found)}
        (fresh / CHECKPOINT_NOTE).write_text(json.dumps(note, indent=2) + "\n", encoding="utf-8")
        if target.exists():
            target.rename(old)
        fresh.rename(target)
    finally:
        if old.exists() and not target.exists():
            old.rename(target)
        shutil.rmtree(old, ignore_errors=True)
        shutil.rmtree(fresh, ignore_errors=True)
    return len(found)


class ColabPaidExecutor:
    """Creates a runtime for each job, runs it there and closes it. It never keeps one waiting for work (D11)."""

    def __init__(
        self,
        inventory: InventoryConfig | None = None,
        *,
        cli_bin: str = "colab",
        runner_fn: RunnerFn = run_command,
        platform: str | None = None,
        poll_seconds: float = 15.0,
        checkpoint_sync_seconds: float = 300.0,
    ) -> None:
        self._inventory = inventory
        self._cli_bin = cli_bin
        self._runner = runner_fn
        self._platform = platform or sys.platform
        self._poll_seconds = max(0.0, poll_seconds)
        self._sync_seconds = max(0.0, checkpoint_sync_seconds)
        self._paid_attempts: set[str] = set()

    def has_paid_runtime(self) -> bool:
        """Tell whether a runtime may exist now: it is being created, used or closed. Stopping now could leave it open."""
        return bool(self._paid_attempts)

    def _accelerator(self, job: JobSpec) -> str:
        machine = self._inventory.machines.get(job.target_machine or "") if self._inventory else None
        wanted = ((machine.colab_accelerator if machine else None) or DEFAULT_ACCELERATOR).strip().upper()
        if wanted not in GPU_NAMES:
            raise _unavailable(
                f"Colab has no GPU '{wanted}'.", f"Use one of: {', '.join(GPU_NAMES)}.", origin=f"machines.{job.target_machine}.colab_accelerator"
            )
        return wanted

    def submit(
        self,
        job: JobSpec,
        resolved_inputs: dict[str, Any],
        *,
        event_log: EventLog | None = None,
        cancel_event: threading.Event | None = None,
    ) -> JobResult:
        """Run ``job`` on a new runtime. Raise ``YAM-RUN-023`` when Colab cannot run it; other problems are its result."""
        if self._platform == "win32":
            raise _unavailable(
                "google-colab-cli does not work on Windows.",
                "Run yamelias from Linux, macOS or WSL, or use a machine of kind 'colab_free' and carry the bundle by hand.",
            )
        accelerator = self._accelerator(job)
        job = replace(job, job_dir=Path(job.job_dir).resolve(), attempt_id=job.attempt_id or uuid.uuid4().hex)
        started = time.monotonic()
        with tempfile.TemporaryDirectory(prefix="yamelias_colab_") as scratch:
            runtime = _Runtime(
                job,
                cli_bin=self._cli_bin,
                runner_fn=self._runner,
                event_log=event_log,
                cancel_event=cancel_event,
                scratch=Path(scratch),
                poll_seconds=self._poll_seconds,
                sync_seconds=self._sync_seconds,
            )
            try:
                runtime.check_balance(accelerator)
                bundle, ticket = build_bundle(job, resolved_inputs)  # a job that cannot be packed costs nothing
                runtime.start_clock()
                # Noted before the last look at ``cancel_event``: who cancels and then asks can never miss a runtime.
                self._paid_attempts.add(job.attempt_id)
                try:
                    runtime.provision(accelerator)
                    archive = runtime.run(bundle)
                except _TimedOut:
                    runtime.rescue_checkpoints()
                    raise
                finally:
                    try:
                        runtime.teardown()
                    finally:
                        self._paid_attempts.discard(job.attempt_id)
                result = self._accept(archive, job, ticket)
            except _Cancelled:
                return cancelled_result(job, event_log)
            except _TimedOut:
                result = self._timed_out(job)
        return self._finish(replace(result, duration_seconds=round(time.monotonic() - started, 4)), job, event_log)

    @staticmethod
    def _accept(archive: Path, job: JobSpec, ticket: Ticket) -> JobResult:
        with checked_results(archive, Path(job.job_dir), ticket) as results:
            return commit_results(results, Path(job.job_dir), ticket)

    @staticmethod
    def _timed_out(job: JobSpec) -> JobResult:
        limit = min(job.timeout_seconds or MAX_JOB_SECONDS, MAX_JOB_SECONDS)
        error = StepExecutionError(
            code="YAM-RUN-012",
            stage=job.step,
            origin=job.job_id,
            cause=f"Job '{job.job_id}' exceeded timeout of {limit:g}s on Colab.",
            hint="Increase timeout_minutes on this job or reduce workload size.",
        )
        return JobResult(job.job_id, "failed", job.attempt, -1, 0.0, error=error.to_dict())

    @staticmethod
    def _finish(result: JobResult, job: JobSpec, event_log: EventLog | None) -> JobResult:
        data: dict[str, Any] = {
            "duration_seconds": result.duration_seconds, "machine": job.target_machine, "attempt_id": job.attempt_id
        }
        if result.status == "ok":
            data["outputs"] = result.outputs
            if job.cache_key:
                data["cache_key"] = job.cache_key
        if event_log is not None:
            event_log.emit(
                "finished" if result.status == "ok" else "failed",
                job_id=job.job_id, attempt=job.attempt, step=job.step, error=result.error, data=data,
            )
        return result
