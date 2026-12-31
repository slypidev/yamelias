"""Worker: asks a hub for jobs, runs each one in its own process, and sends the result back (S5, D10).

It only opens connections to the hub, so it needs no open port. Files are checked by SHA-256 before use and kept in
``<state-dir>/.cache/blobs``, so the same input is not sent twice.
"""

from __future__ import annotations

import hashlib
import http.client
import importlib.metadata
import json
import re
import shutil
import threading
import time
import uuid
from collections.abc import Callable
from pathlib import Path
from typing import Any, NoReturn
from urllib.parse import quote, urlsplit

import yaml

from yamelias.core.cache import (
    CRITICAL_LIBRARIES,
    link_or_copy,
    map_strings,
    pack_files,
    safe_relative_path,
    sha256_path,
    unpack_files,
)
from yamelias.core.errors import ConfigError, DataError, StepExecutionError, YameliasError
from yamelias.core.executor import JobResult, JobSpec, LocalProcessExecutor, from_uri, to_uri
from yamelias.core.manifest import sha256_file

DEFAULT_STATE_DIR = Path("~/.yamelias/worker")
DEFAULT_POLL_SECONDS = 2.0
TIMEOUT_SECONDS = 30.0
# The hub checks a whole result, or packs a whole folder, before it answers.
SLOW_TIMEOUT_SECONDS = 900.0
MAX_HEARTBEAT_SECONDS = 5.0
MAX_RETRY_SECONDS = 30.0
TRANSFER_TRIES = 3
MAX_REPORTED_BLOBS = 2000
MAX_DOCUMENT_BYTES = 8 * 1024**2
_COPY_BYTES = 1024 * 1024
_SHA256 = re.compile(r"[0-9a-f]{64}")
_ATTEMPT_ID = re.compile(r"[0-9a-f]{32}")
_VERSION = re.compile(r"\d+\.\d+(?:[.\-+a-zA-Z].*)?")
# Main packages of each extra in pyproject.toml: with all of them, the extra counts as installed.
EXTRA_PACKAGES: dict[str, tuple[str, ...]] = {
    "mysql": ("PyMySQL",),
    "preprocessing": ("clean-text", "contractions", "emoji", "langdetect", "nltk", "Unidecode", "wordcloud"),
    "topic": ("gensim", "pyLDAvis", "scikit-learn", "spacy"),
    "classification": ("joblib", "lightgbm", "scikit-learn", "scikit-optimize", "scipy", "xgboost"),
    "optuna": ("optuna",),
    "embeddings": ("sentence-transformers",),
    "llm": ("accelerate", "peft", "scikit-learn", "torch", "transformers"),
    "dl": ("scikit-learn", "torch"),
    "rag": ("faiss-cpu", "sentence-transformers"),
}


def _version(package: str) -> str | None:
    try:
        return importlib.metadata.version(package)
    except importlib.metadata.PackageNotFoundError:
        return None


def detect_capabilities() -> dict[str, Any]:
    """Describe this machine as an inventory does: GPU, memory, installed extras and library versions."""
    from yamelias.core.benchmark import detect_hardware

    hardware = detect_hardware("auto")
    versions = {name: found for name in CRITICAL_LIBRARIES if (found := _version(name)) and _VERSION.fullmatch(found)}
    found = {
        # A card that no library can use does not count.
        "gpu": hardware.resolved_device == "cuda",
        "gpu_name": hardware.gpu_name,
        "vram_gb": hardware.gpu_vram_gb,
        "ram_gb": hardware.ram_total_gb,
        "extras": [extra for extra, packages in EXTRA_PACKAGES.items() if all(_version(name) for name in packages)],
        "library_versions": versions,
    }
    return {key: value for key, value in found.items() if value is not None}


class HubRequestError(YameliasError):
    """The hub refused a request."""

    stage = "worker"

    def __init__(self, http_status: int, code: str, cause: str, *, hint: str | None = None) -> None:
        super().__init__(code, cause, hint=hint)
        self.http_status = http_status


class HubClient:
    """Makes the requests to one hub. Each one opens its own connection, so any thread can use it."""

    def __init__(self, url: str, token: str | None = None) -> None:
        parts = urlsplit(url.strip())
        try:
            port = parts.port
        except ValueError:
            port = -1
        if parts.scheme not in {"http", "https"} or not parts.hostname or port == -1 or parts.path.strip("/") or parts.query:
            raise ConfigError(
                code="YAM-CFG-012", origin="--hub", cause="That is not the address of a hub.", hint="Write it like http://192.168.1.10:8765."
            )
        if token is not None and not (token.isascii() and token.isprintable() and token.strip()):
            raise ConfigError(code="YAM-CFG-012", origin="--token", cause="That token has characters that no token has.")
        self.url = f"{parts.scheme}://{parts.netloc}"
        self._https, self._host, self._port, self._token = parts.scheme == "https", parts.hostname, port, token

    def _connect(self, timeout: float) -> http.client.HTTPConnection:
        kind = http.client.HTTPSConnection if self._https else http.client.HTTPConnection
        return kind(self._host, self._port, timeout=timeout)

    def _unreachable(self, exc: Exception) -> NoReturn:
        raise StepExecutionError(
            code="YAM-RUN-022",
            stage="worker",
            origin=self.url,
            cause=f"Could not talk to the hub: {type(exc).__name__}: {exc}",
            hint="Check the address, that `yamelias serve` is running there with --allow-lan, and the firewall.",
        ) from exc

    def _open(
        self, connection: http.client.HTTPConnection, method: str, path: str, body: Any, headers: dict[str, str]
    ) -> http.client.HTTPResponse:
        """Send a request and return its answer, or raise the error that the hub explains."""
        if self._token is not None:
            headers = {**headers, "Authorization": f"Bearer {self._token}"}
        try:
            connection.request(method, path, body=body, headers=headers)
        except ConnectionError:
            if connection.sock is None:
                raise  # it never connected
            # The hub may have answered without reading everything: its answer says why.
        response = connection.getresponse()
        if response.status == 200:
            return response
        try:
            error = json.loads(response.read(MAX_DOCUMENT_BYTES))["error"]
            code, cause, hint = str(error["code"]), str(error["cause"]), error.get("hint")
        except (ValueError, KeyError, TypeError):
            code, cause, hint = "YAM-RUN-022", f"The hub answered with status {response.status}.", "Is that the address of a yamelias hub?"
        raise HubRequestError(response.status, code, cause, hint=hint)

    def call(self, method: str, path: str, payload: dict[str, Any] | None = None) -> dict[str, Any]:
        """Make a JSON request."""
        body = json.dumps(payload or {}).encode("utf-8") if method == "POST" else None
        connection = self._connect(TIMEOUT_SECONDS)
        try:
            with self._open(connection, method, path, body, {"Content-Type": "application/json"} if body else {}) as response:
                return json.loads(response.read())
        except (OSError, http.client.HTTPException, ValueError) as exc:
            self._unreachable(exc)
        finally:
            connection.close()

    def download(self, sha256: str, target: Path) -> str:
        """Save an input of the current job, and return the SHA-256 of the bytes received."""
        connection = self._connect(SLOW_TIMEOUT_SECONDS)
        digest = hashlib.sha256()
        try:
            with self._open(connection, "GET", f"/api/worker/blobs/{sha256}", None, {}) as response, target.open("wb") as fh:
                while chunk := response.read(_COPY_BYTES):
                    digest.update(chunk)
                    fh.write(chunk)
            return digest.hexdigest()
        except (OSError, http.client.HTTPException) as exc:
            self._unreachable(exc)
        finally:
            connection.close()

    def upload(self, attempt_id: str, archive: Path) -> dict[str, Any]:
        """Send the result of a job."""
        headers = {
            "Content-Type": "application/x-tar",
            "Content-Length": str(archive.stat().st_size),
            "X-Yamelias-SHA256": sha256_file(archive),
        }
        connection = self._connect(SLOW_TIMEOUT_SECONDS)
        try:
            with archive.open("rb") as body:
                with self._open(connection, "POST", f"/api/worker/jobs/{attempt_id}/complete", body, headers) as response:
                    return json.loads(response.read())
        except (OSError, http.client.HTTPException, ValueError) as exc:
            self._unreachable(exc)
        finally:
            connection.close()


def pair_worker(hub_url: str, pairing_token: str, name: str) -> dict[str, Any]:
    """Exchange a pairing token for the permanent token of this machine."""
    reply = HubClient(hub_url).call("POST", "/api/worker/pair", {"pairing_token": pairing_token, "name": name})
    return {key: reply[key] for key in ("worker_id", "name", "token")}


def manage_worker(
    hub_url: str, token: str, action: str, worker_id: str | None = None, body: dict[str, Any] | None = None
) -> dict[str, Any]:
    """Make one request of the owner of the hub: ``list``, ``pair-token``, ``rename`` or ``revoke``."""
    client = HubClient(hub_url, token)
    if action == "list":
        return client.call("GET", "/api/workers")
    target = f"{quote(worker_id, safe='')}/{action}" if worker_id is not None else action
    return client.call("POST", f"/api/workers/{target}", {key: value for key, value in (body or {}).items() if value is not None})


class BlobStore:
    """Files and folders received by this machine, named by their SHA-256."""

    def __init__(self, state_dir: Path) -> None:
        self.root = state_dir / ".cache" / "blobs"
        self.root.mkdir(parents=True, exist_ok=True)

    def names(self) -> list[str]:
        """Return the newest hashes. They are checked again before use."""
        found = []
        for path in self.root.iterdir():
            if _SHA256.fullmatch(path.name):
                try:
                    found.append((path.stat().st_mtime, path.name))
                except OSError:
                    continue
        return [name for _, name in sorted(found, reverse=True)[:MAX_REPORTED_BLOBS]]

    def get(self, sha256: str) -> Path | None:
        """Return a stored file or folder, or None if it is missing or damaged."""
        path = self.root / sha256
        if not path.exists():
            return None
        if sha256_path(path) == sha256:
            return path
        self._remove(path)
        return None

    @staticmethod
    def _remove(path: Path) -> None:
        if path.is_dir():
            shutil.rmtree(path, ignore_errors=True)
        else:
            path.unlink(missing_ok=True)

    def keep(self, source: Path, sha256: str) -> Path:
        """Store something whose hash is already checked. ``source`` is moved, and must be on the same disk."""
        target = self.root / sha256
        try:
            source.rename(target)
        except OSError:
            if not target.exists():
                raise
            self._remove(source)  # another worker of this machine stored it first
        return target

    def add_copy(self, source: Path) -> None:
        """Store an output of this machine, since its next job may read it."""
        sha256 = sha256_path(source)
        if not (self.root / sha256).exists():
            self.keep(link_or_copy(source, self.root / f".new-{uuid.uuid4().hex}"), sha256)

    def fetch(self, client: HubClient, sha256: str, kind: str) -> Path:
        """Download an input, and store it only if its content has the right hash."""
        for _ in range(TRANSFER_TRIES):
            new = self.root / f".new-{uuid.uuid4().hex}"
            folder = self.root / f"{new.name}-files"
            try:
                received = client.download(sha256, new)
                if kind == "dir":
                    unpack_files(new, folder)
                    if sha256_path(folder) == sha256:
                        return self.keep(folder, sha256)
                elif received == sha256:
                    return self.keep(new, sha256)
            finally:
                self._remove(new)
                self._remove(folder)
        raise DataError(code="YAM-DAT-007", origin="worker", cause=f"An input arrived damaged {TRANSFER_TRIES} times ({sha256[:12]}).")


class _Lease(threading.Thread):
    """Keeps telling the hub that a job is alive, and learns from it when the job must stop."""

    def __init__(self, client: HubClient, attempt_id: str, lease_seconds: float, stop: threading.Event) -> None:
        super().__init__(name=f"yamelias-lease-{attempt_id[:8]}", daemon=True)
        self._client, self._attempt_id, self._lease_seconds, self._stop_worker = client, attempt_id, lease_seconds, stop
        self._sending = threading.Lock()
        self._done = threading.Event()
        self._state = "preparing"
        self._arrived: list[str] = []
        self._confirmed = time.monotonic()
        self.cancel = threading.Event()
        self.lost = False  # the hub no longer wants the result

    def report(self, *, state: str | None = None, arrived: str | None = None) -> None:
        """Send a heartbeat now, with some news."""
        with self._sending:
            self._state = state or self._state
            if arrived is not None:
                self._arrived.append(arrived)
            body = {"attempt_id": self._attempt_id, "state": self._state, "arrived": self._arrived}
            sent = time.monotonic()
            try:
                reply = self._client.call("POST", "/api/worker/heartbeat", body)
            except HubRequestError as exc:
                stop = exc.http_status < 500
            except YameliasError:
                # Without the hub the lease ends there too, and somebody else may already be running this job.
                stop = time.monotonic() - self._confirmed > self._lease_seconds
            else:
                self._confirmed = sent
                stop = bool(reply.get("cancel"))
            if stop:
                self.lost = True
                self.cancel.set()

    def run(self) -> None:
        interval = min(self._lease_seconds / 3, MAX_HEARTBEAT_SECONDS)
        due = time.monotonic() + interval
        while not self._done.wait(min(0.2, interval)):
            if self._stop_worker.is_set():
                self.cancel.set()
            if time.monotonic() >= due:
                self.report()
                due = time.monotonic() + interval

    def finish(self) -> None:
        self._done.set()
        self.join(TIMEOUT_SECONDS)


class OutboundWorker:
    """Runs the jobs of one hub, one at a time, until ``stop`` is set."""

    def __init__(
        self,
        hub_url: str,
        token: str,
        *,
        state_dir: str | Path = DEFAULT_STATE_DIR,
        work_dir: str | Path | None = None,
        poll_interval: float = DEFAULT_POLL_SECONDS,
        capabilities: dict[str, Any] | None = None,
        say: Callable[[str], None] = lambda message: None,
    ) -> None:
        self.client = HubClient(hub_url, token)
        state = Path(state_dir).expanduser().resolve()
        self.work_dir = Path(work_dir).expanduser().resolve() if work_dir else state / "work"
        self.work_dir.mkdir(parents=True, exist_ok=True)
        self.blobs = BlobStore(state)
        self.poll_interval = poll_interval
        self.capabilities = capabilities if capabilities is not None else detect_capabilities()
        self.stop = threading.Event()
        self.jobs_done = 0
        self._say = say

    def register(self) -> dict[str, Any]:
        """Tell the hub what this machine has. It fails if the hub cannot be reached or does not know the token."""
        reply = self.client.call("POST", "/api/worker/register", {"capabilities": self.capabilities})
        # The hub sees a worker that is silent for a whole lease as gone.
        self.poll_interval = min(self.poll_interval, float(reply["lease_seconds"]) / 3)
        return reply

    def run(self) -> None:
        """Ask for jobs until stopped. Only a refused token ends it: a hub that is away may come back."""
        wait = self.poll_interval
        while not self.stop.is_set():
            try:
                job = self.client.call("POST", "/api/worker/poll", {"capabilities": self.capabilities, "blobs": self.blobs.names()})["job"]
                wait = self.poll_interval
                if job is not None:
                    self.run_job(job)
                    continue
            except YameliasError as exc:
                if isinstance(exc, HubRequestError) and exc.http_status < 500:
                    raise
                self._say(f"{exc.cause} Trying again.")
                wait = min(max(wait, 0.1) * 2, MAX_RETRY_SECONDS)
            self.stop.wait(wait)

    def run_job(self, job: dict[str, Any]) -> None:
        """Run one job and send its result, unless the hub gives it up before."""
        attempt_id = str(job["attempt_id"])
        if not _ATTEMPT_ID.fullmatch(attempt_id):
            raise DataError(code="YAM-SEC-004", origin="worker", cause="The hub sent an unsafe attempt id.")
        self._say(f"Running job '{job['job_id']}' ({job['step']}).")
        folder = self.work_dir / attempt_id[:12]
        shutil.rmtree(folder, ignore_errors=True)
        (folder / "job").mkdir(parents=True)
        lease = _Lease(self.client, attempt_id, float(job["lease_seconds"]), self.stop)
        lease.start()
        try:
            inputs: dict[str, Path] = {}
            try:
                self._prepare(job, folder, lease, inputs)
                result = self._execute(job, folder / "job", lease, inputs)
            except KeyboardInterrupt:
                self.stop.set()
                result = self._failed(job, StepExecutionError("YAM-RUN-020", "The worker was stopped by its user.", stage="worker"))
            except YameliasError as exc:
                result = self._failed(job, exc)
            except (OSError, KeyError, TypeError, ValueError) as exc:
                cause = f"The worker could not run the job: {type(exc).__name__}: {exc}"
                result = self._failed(job, StepExecutionError("YAM-RUN-000", cause, stage="worker"))
            if lease.lost:
                self._say(f"Job '{job['job_id']}' was cancelled by the hub.")
                return
            if result.status == "cancelled":  # this worker is closing
                result = self._failed(job, StepExecutionError("YAM-RUN-020", "The worker was stopped.", stage="worker"))
            self._deliver(job, self._package(folder, result, inputs), lease)
            self.jobs_done += 1
            self._say(f"Job '{job['job_id']}' ended: {result.status}.")
        finally:
            lease.finish()
            shutil.rmtree(folder, ignore_errors=True)

    @staticmethod
    def _failed(job: dict[str, Any], exc: YameliasError) -> JobResult:
        return JobResult(str(job["job_id"]), "failed", int(job["attempt"]), -1, 0.0, error=exc.to_dict())

    def _prepare(self, job: dict[str, Any], folder: Path, lease: _Lease, inputs: dict[str, Path]) -> None:
        """Put every input in the folder of the job, from the local store or from the hub."""
        for item in job["inputs"]:
            if lease.cancel.is_set():
                return
            number, name, sha256 = str(item["number"]), str(item["name"]), str(item["sha256"])
            if not number.isdecimal() or "/" in name or not _SHA256.fullmatch(sha256):
                raise DataError(code="YAM-SEC-004", origin="worker", cause="The hub sent an unsafe input name.")
            stored = self.blobs.get(sha256)
            if stored is None:
                stored = self.blobs.fetch(self.client, sha256, str(item["kind"]))
                lease.report(arrived=sha256)
            inputs[number] = link_or_copy(stored, folder / "inputs" / number / safe_relative_path(name))

    def _execute(self, job: dict[str, Any], job_dir: Path, lease: _Lease, inputs: dict[str, Path]) -> JobResult:
        if lease.cancel.is_set():
            return JobResult(str(job["job_id"]), "cancelled", int(job["attempt"]), -1, 0.0)

        def local(value: Any) -> Any:
            return map_strings(value, lambda text: from_uri(text, job_dir, inputs))

        timeout = job.get("timeout_seconds")
        spec = JobSpec(
            job_id=str(job["job_id"]),
            step=str(job["step"]),
            run_id=str(job["run_id"]),
            job_dir=job_dir,
            with_config=local(job["with_config"]),
            attempt=int(job["attempt"]),
            timeout_seconds=float(timeout) if timeout is not None else None,
            attempt_id=str(job["attempt_id"]),
        )
        lease.report(state="running")
        return LocalProcessExecutor().submit(spec, local(job["resolved_inputs"]), cancel_event=lease.cancel)

    def _package(self, folder: Path, result: JobResult, inputs: dict[str, Path]) -> Path:
        """Write the archive with the files of a job, without any path of this machine."""
        job_dir = folder / "job"
        numbers = {str(path): number for number, path in inputs.items()}

        def portable(value: Any) -> Any:
            return map_strings(value, lambda text: to_uri(text, job_dir, numbers))

        documents, files = {}, {}
        for path in sorted(job_dir.rglob("*")):
            name = path.relative_to(job_dir).as_posix()
            inside_checkpoint = any(part.startswith("checkpoint-") for part in name.split("/")[:-1])
            if path.is_symlink() or not path.is_file() or inside_checkpoint or name in {"job_request.json", "job_result.json"}:
                continue
            content = self._read_document(path) if path.parent == job_dir else None
            if content is not None and (changed := portable(content)) != content:
                documents[name] = changed
            else:
                files[name] = path
        if result.status == "ok":
            self._remember_outputs(result, set(documents))
        payload = {
            "status": result.status,
            "exit_code": result.exit_code,
            "duration_seconds": result.duration_seconds,
            "outputs": portable(result.outputs),
            "metrics": result.metrics,
            "leaderboard_rows": result.leaderboard_rows,
            "error": result.error,
            "documents": documents,
            "artifacts": {name: sha256_file(path) for name, path in files.items()},
        }
        summary = folder / "result.json"
        summary.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")
        return pack_files(folder / "result.tar", {"result.json": summary, **{f"files/{name}": path for name, path in files.items()}})

    @staticmethod
    def _read_document(path: Path) -> Any:
        """Return the content of a small JSON or settings file, which may name paths of this machine."""
        if path.suffix not in {".json", ".yml"} or path.stat().st_size > MAX_DOCUMENT_BYTES:
            return None
        try:
            text = path.read_text(encoding="utf-8")
            content = json.loads(text) if path.suffix == ".json" else yaml.safe_load(text)
            return json.loads(json.dumps(content))  # it must survive the trip
        except (OSError, ValueError, TypeError, RecursionError, yaml.YAMLError):
            return None

    def _remember_outputs(self, result: JobResult, rewritten: set[str]) -> None:
        paths: list[Path] = []
        map_strings(result.outputs, lambda text: paths.append(Path(text)))
        for path in paths:
            if path.exists() and path.name not in rewritten:
                self.blobs.add_copy(path)

    def _deliver(self, job: dict[str, Any], archive: Path, lease: _Lease) -> None:
        for left in reversed(range(TRANSFER_TRIES)):
            try:
                self.client.upload(str(job["attempt_id"]), archive)
                return
            except HubRequestError as exc:
                if exc.http_status == 401:
                    raise
                if exc.http_status == 409 or not left:
                    self._say(f"The hub refused the result of '{job['job_id']}': {exc.cause}")
                    return
            except YameliasError as exc:
                if not left:
                    self._say(f"Could not send the result of '{job['job_id']}': {exc.cause}")
                    return
            if lease.cancel.wait(1.0) and lease.lost:
                return
