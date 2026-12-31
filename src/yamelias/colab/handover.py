"""Hand one workflow job over to Google Colab and take its result back (S5, D11).

Colab free forbids automation, so a person carries the bundle there and the results back. Colab paid uses the same
bundle and the same checks. A result only counts for the attempt that it was packed for.
"""

from __future__ import annotations

import bz2
import contextlib
import gzip
import importlib.metadata
import json
import lzma
import os
import re
import shutil
import stat
import sys
import tarfile
import threading
import tomllib
import uuid
import zipfile
import zlib
from collections.abc import Callable, Generator, Iterable, Iterator, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import IO, Any, Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field, ValidationError

from yamelias.core.cache import (
    MAX_ARCHIVE_MEMBERS,
    SemanticCache,
    _atomic_write_text,
    map_strings,
    safe_job_dirname,
    safe_job_relpath,
    safe_relative_path,
    sha256_path,
    untrusted_tar_members,
)
from yamelias.core.config import _SECRET_TOKEN_PREFIXES
from yamelias.core.errors import ConfigError, DataError, StepExecutionError, YameliasError
from yamelias.core.events import EventLog
from yamelias.core.executor import (
    INPUT_URI,
    JOB_URI,
    JobResult,
    JobSpec,
    _validate_ok_payload,
    from_uri,
)
from yamelias.core.manifest import sha256_file
from yamelias.core.registry import workflow_steps

AWAITING = "awaiting_handover"
BUNDLE_DIR = "colab_bundle"
BUNDLE_ARCHIVE = "colab_bundle.tar.gz"
RESULTS_ARCHIVE = "colab_results.tar.gz"
TICKET_FILE = "colab_handover.json"
CLAIMED_TICKET = "colab_handover.importing.json"
MAX_RESULTS_BYTES = 8 * 1024**3
MAX_UNPACKED_BYTES = 16 * 1024**3
MAX_MEMBERS = MAX_ARCHIVE_MEMBERS
MAX_DOCUMENT_BYTES = 8 * 1024 * 1024
_COPY_BYTES = 1024 * 1024
# An .xz file says how much memory it needs, up to 4 GB. The strongest usual setting needs 65 MB.
_XZ_MEMORY_BYTES = 128 * 1024**2
# An archive can never replace the files that decide whether it is accepted.
_RESERVED = frozenset({BUNDLE_DIR, BUNDLE_ARCHIVE, RESULTS_ARCHIVE, TICKET_FILE, CLAIMED_TICKET, "job_request.json"})
# The same rules as for the workers of a hub: files are sent, and each machine downloads its own models.
_FILE_SETTINGS = frozenset({"file", "font_path"})
_MODEL_SETTINGS = frozenset({"base_model", "model_name", "sentence_model"})
_SECRET_KEYS = frozenset(
    {"password", "passwd", "secret", "token", "api_key", "apikey", "access_token", "auth_token", "api_token", "hf_token", "private_key"}
)
_URL_LOGIN = re.compile(r"(?<=://)[^/\s@]+@")
# A model saved by one version of these may not load in another.
_PINNED = ("scikit-learn", "joblib")
# What some settings of a step need besides the extras of the step.
_OPTIONAL_EXTRAS = {"classification": ("optuna", "embeddings"), "deep_learning": ("embeddings",)}
_EXTRA_MARKER = re.compile(r"""\s*(?:and\s+)?extra\s*==\s*['"]([^'"]+)['"]""")


class Ticket(BaseModel):
    """What this computer remembers of a job that was handed over. It never leaves this computer."""

    model_config = ConfigDict(extra="forbid")

    job_id: str
    step: str
    run_id: str
    attempt: int
    attempt_id: str
    state: Literal["pending", "imported", "failed"] = "pending"
    cache_key: str | None = None
    notebook: str
    inputs: dict[str, str] = Field(default_factory=dict)  # path inside the bundle -> path here
    # Written by the runner: identifies the settings and inputs of the job, whatever machine runs it.
    resume_key: str | None = None
    use_cache: bool = False
    plugins: dict[str, str] = Field(default_factory=dict)


def emit_colab(event_log: EventLog | None, name: str, job: JobSpec | Ticket, message: str, **data: Any) -> None:
    """Record something that only happens on Colab, as a ``progress`` event whose ``status`` is its name."""
    if event_log is not None:
        event_log.emit("progress", job_id=job.job_id, attempt=job.attempt, step=job.step, status=name, message=message, data=data)


# Packing the bundle


def _redacted(value: Any, key: str = "") -> Any:
    """Hide literal secrets. Steps name an environment variable instead, and those names are kept."""
    if isinstance(value, dict):
        return {name: _redacted(item, str(name).lower()) for name, item in value.items()}
    if isinstance(value, list | tuple):
        return [_redacted(item, key) for item in value]
    if not isinstance(value, str) or not value:
        return value
    if key in _SECRET_KEYS or (len(value) >= 16 and value.startswith(_SECRET_TOKEN_PREFIXES)):
        return "***"
    return _URL_LOGIN.sub("***@", value)


def _optional_extras(job: JobSpec) -> tuple[str, ...]:
    if job.step == "deep_learning" and job.with_config.get("representation") != "sentence_transformer":
        return ()
    return _OPTIONAL_EXTRAS.get(job.step, ())


def _secret_names(value: Any, key: str = "") -> set[str]:
    if isinstance(value, dict):
        return {found for name, item in value.items() for found in _secret_names(item, str(name))}
    if isinstance(value, list):
        return {found for item in value for found in _secret_names(item, key)}
    return {value} if isinstance(value, str) and key.endswith("_env") else set()


class _InputCollector:
    """Copies every file that a job reads into the bundle, and replaces its path by the one it has there."""

    def __init__(self, job: JobSpec, bundle: Path) -> None:
        self._job, self._bundle = job, bundle
        self.inputs: dict[str, str] = {}
        self.listed: list[dict[str, str]] = []

    def _add(self, raw: str, name: str) -> str:
        path = Path(raw).resolve()
        if not path.exists():
            raise StepExecutionError(
                code="YAM-RUN-013", stage=self._job.step, origin=self._job.job_id, cause=f"Input '{name}' does not exist: {path}"
            )
        sha256 = sha256_path(path)
        relative = f"inputs/{sha256[:16]}/{safe_job_dirname(path.name)}"
        if relative in self.inputs:
            return relative
        target = self._bundle / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        if path.is_dir():
            shutil.copytree(path, target)
        else:
            shutil.copyfile(path, target)
        if sha256_path(target) != sha256:
            raise DataError(code="YAM-DAT-007", origin=name, cause=f"'{path}' changed while it was being packed.")
        self.inputs[relative] = str(path)
        self.listed.append({"path": relative, "sha256": sha256, "kind": "dir" if path.is_dir() else "file", "input": name})
        return relative

    def resolved(self, inputs: Mapping[str, Any]) -> dict[str, Any]:
        return {slot: map_strings(value, lambda raw, slot=slot: self._add(raw, slot)) for slot, value in inputs.items()}

    def settings(self, value: Any, name: str = "with") -> Any:
        """Do the same with the files named in ``with:``."""
        if isinstance(value, dict):
            return {k: v if k.startswith("__") else self.settings(v, f"{name}.{k}") for k, v in value.items()}
        if isinstance(value, list):
            return [self.settings(item, name) for item in value]
        key = name.rpartition(".")[2]
        if not isinstance(value, str) or not value.strip() or key not in _FILE_SETTINGS | _MODEL_SETTINGS:
            return value
        if key in _FILE_SETTINGS:
            return self._add(value, name) if Path(value).is_file() else value
        if Path(value).exists():
            raise ConfigError(
                code="YAM-CFG-016",
                origin=f"jobs.{self._job.job_id}.{name}",
                cause=f"'{value}' is a folder of this computer, and settings do not send folders to Colab.",
                hint="Use a Hugging Face model id, which Colab downloads itself, or run the job on another machine.",
            )
        return value


def _declared_requirements() -> list[str]:
    """Return what yamelias needs, as ``name; extra == "x"`` lines, from the source tree or the installed package."""
    project_file = Path(__file__).resolve().parents[3] / "pyproject.toml"
    if project_file.is_file():
        project = tomllib.loads(project_file.read_text(encoding="utf-8")).get("project") or {}
        if project.get("name") == "yamelias":
            lines = list(project.get("dependencies") or [])
            for extra, needs in (project.get("optional-dependencies") or {}).items():
                for need in needs:
                    name, _, marker = need.partition(";")
                    lines.append(f"{name.strip()}; {f'{marker.strip()} and ' if marker.strip() else ''}extra == '{extra}'")
            return lines
    try:
        return importlib.metadata.requires("yamelias") or []
    except importlib.metadata.PackageNotFoundError as exc:
        raise StepExecutionError(
            code="YAM-RUN-000",
            origin="colab",
            cause="Could not find out which libraries yamelias needs.",
            hint="Install yamelias with pip, or run it from its source folder.",
        ) from exc


def bundle_requirements(extras: Iterable[str]) -> list[str]:
    """Return the libraries that Colab installs to run a step with these extras."""
    declared, wanted, found = _declared_requirements(), list(extras), {}
    for extra in [None, *wanted]:
        for line in declared:
            needed_by = _EXTRA_MARKER.search(line)
            if (needed_by.group(1) if needed_by else None) != extra:
                continue
            need = _EXTRA_MARKER.sub("", line).strip().rstrip(";").strip()
            name = re.split(r"[^A-Za-z0-9._-]", need, maxsplit=1)[0].lower()
            if name == "yamelias":  # an extra made of other extras
                wanted.extend(e.strip() for e in re.findall(r"\[(.*?)\]", need)[0].split(",") if e.strip() not in wanted)
                continue
            if name in _PINNED:
                with contextlib.suppress(importlib.metadata.PackageNotFoundError):
                    need = f"{name}=={importlib.metadata.version(name)}"
            found[need] = None
    return list(found)


def _pack_code(target: Path) -> None:
    """Send the code of yamelias itself, so that Colab runs the same version and needs no access to a repository."""
    package = Path(__file__).resolve().parents[1]
    with zipfile.ZipFile(target, "w", zipfile.ZIP_DEFLATED) as archive:
        for path in sorted(package.rglob("*")):
            if path.is_file() and "__pycache__" not in path.parts:
                archive.write(path, f"yamelias/{path.relative_to(package).as_posix()}")


_SETUP = """\
import hashlib, json, os, shutil, subprocess, sys, tarfile, zipfile
from pathlib import Path

ATTEMPT_ID = {attempt_id!r}
BASE = Path("/content") if Path("/content").is_dir() else Path.cwd()
WORK = BASE / {work!r}
RESULTS = BASE / {results!r}
secrets = {{}}

def newest_bundle():
    found = sorted(BASE.glob("colab_bundle*.tar.gz"), key=lambda path: path.stat().st_mtime)
    return found[-1] if found else None

if newest_bundle() is None:
    try:
        from google.colab import files
        files.upload()
    except ImportError:
        pass
if newest_bundle() is None:
    raise FileNotFoundError(f"Upload {bundle} to {{BASE}} first.")
shutil.rmtree(WORK, ignore_errors=True)
with tarfile.open(newest_bundle()) as tar:
    tar.extractall(WORK, filter="data")"""

_VERIFY = """\
manifest = json.loads((WORK / "bundle_manifest.json").read_text(encoding="utf-8"))
if manifest["attempt_id"] != ATTEMPT_ID:
    raise RuntimeError("This notebook and colab_bundle.tar.gz come from different attempts. Download both again.")
for name, expected in manifest["files"].items():
    with (WORK / name).open("rb") as fh:
        if hashlib.file_digest(fh, "sha256").hexdigest() != expected:
            raise RuntimeError(f"{name} does not match its SHA-256. Upload the bundle again.")
with zipfile.ZipFile(WORK / "yamelias_code.zip") as code:
    code.extractall(WORK / "code")
print(f"Verified {len(manifest['files'])} files.")"""

_INSTALL = """\
subprocess.run([sys.executable, "-m", "pip", "install", "-q", "-r", str(WORK / "requirements.txt")], check=True)"""

_SECRETS = """\
# Tokens stay in Colab Secrets (the key icon). They are never written to this notebook or to the results.
for name in {names!r}:
    try:
        from google.colab import userdata
        secrets[name] = str(userdata.get(name) or "")
    except Exception:
        pass"""

_RUN = """\
JOB = WORK / "job"
JOB.mkdir(exist_ok=True)
env = {**os.environ, "PYTHONUTF8": "1", "PYTHONPATH": str(WORK / "code"), **{k: v for k, v in secrets.items() if v}}
worker = [sys.executable, "-m", "yamelias.cli.workflow_worker", "job_request.json", "job/job_result.json"]
with open(JOB / "stdout.log", "w", encoding="utf-8") as out, open(JOB / "stderr.log", "w", encoding="utf-8") as err:
    exit_code = subprocess.run(worker, cwd=WORK, env=env, stdout=out, stderr=err).returncode
print("The job ended well." if exit_code == 0 else "The job failed:")
if exit_code:
    print((JOB / "stderr.log").read_text(encoding="utf-8", errors="replace")[-4000:])"""

_PACK = """\
packer = [sys.executable, "-m", "yamelias.colab.handover", str(WORK), str(RESULTS)]
subprocess.run(packer, cwd=WORK, env=env, check=True)
print(f"Results are in {RESULTS}")"""

_DOWNLOAD = """\
try:
    from google.colab import files
    files.download(str(RESULTS))
except ImportError:
    pass"""


def job_script(job: JobSpec) -> str:
    """Return the code that runs a bundle: verify it, install the libraries, run the job and pack its results."""
    setup = _SETUP.format(
        attempt_id=job.attempt_id, work=f"yamelias_{job.attempt_id[:12]}", results=RESULTS_ARCHIVE, bundle=BUNDLE_ARCHIVE
    )
    return "\n\n".join([setup, _VERIFY, _INSTALL, _RUN, _PACK]) + "\n"


def _cell(cell_id: str, text: str, kind: str = "code") -> dict[str, Any]:
    cell: dict[str, Any] = {"cell_type": kind, "id": cell_id, "metadata": {}, "source": text.splitlines(keepends=True)}
    return {**cell, "execution_count": None, "outputs": []} if kind == "code" else cell


def job_notebook(job: JobSpec, secret_names: Iterable[str]) -> dict[str, Any]:
    """Return an nbformat v4.5 notebook without outputs or tokens that runs the bundle of ``job``."""
    setup = _SETUP.format(
        attempt_id=job.attempt_id, work=f"yamelias_{job.attempt_id[:12]}", results=RESULTS_ARCHIVE, bundle=BUNDLE_ARCHIVE
    )
    intro = (
        f"# yamelias: job `{job.job_id}` ({job.step})\n\n"
        "1. Choose a GPU in **Runtime > Change runtime type** if the job needs one.\n"
        f"2. Choose **Runtime > Run all**, and pick `{BUNDLE_ARCHIVE}` when asked.\n"
        f"3. Take `{RESULTS_ARCHIVE}` back to yamelias and import it.\n"
    )
    cells = [
        _cell("intro", intro, "markdown"),
        _cell("setup", setup),
        _cell("verify", _VERIFY),
        _cell("install", _INSTALL),
        _cell("secrets", _SECRETS.format(names=sorted(secret_names))),
        _cell("run", _RUN),
        _cell("pack", _PACK),
        _cell("download", _DOWNLOAD),
    ]
    metadata = {
        "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
        "language_info": {"name": "python"},
    }
    if job.requires_gpu:
        metadata["accelerator"] = "GPU"  # type: ignore[assignment]
    return {"nbformat": 4, "nbformat_minor": 5, "metadata": metadata, "cells": cells}


def _anonymous(info: tarfile.TarInfo) -> tarfile.TarInfo:
    info.uid = info.gid = 0
    info.uname = info.gname = ""
    return info


def _write_json(path: Path, payload: Any) -> None:
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def _tar_gz(target: Path, files: Iterable[tuple[str, Path]]) -> Path:
    """Write the archive under another name first, so that nobody can download half of it."""
    partial = target.with_name(f".{target.name}.{uuid.uuid4().hex[:8]}")
    try:
        with tarfile.open(partial, "w:gz", compresslevel=6) as tar:
            for name, path in files:
                tar.add(path, arcname=name, recursive=False, filter=_anonymous)
        os.replace(partial, target)
    finally:
        partial.unlink(missing_ok=True)
    return target


def build_bundle(job: JobSpec, resolved_inputs: Mapping[str, Any]) -> tuple[Path, Ticket]:
    """Write ``colab_bundle/`` and its archive in the folder of the job: everything Colab needs to run it."""
    if job.step not in workflow_steps():
        raise ConfigError(
            code="YAM-CFG-016",
            origin=f"jobs.{job.job_id}.runs_on",
            cause=f"Step '{job.step}' comes from a plugin, and Colab does not have your plugins.",
            hint="Run this job on this computer or on a paired worker.",
        )
    job_dir = Path(job.job_dir)
    bundle = job_dir / BUNDLE_DIR
    shutil.rmtree(bundle, ignore_errors=True)
    bundle.mkdir(parents=True)
    collector = _InputCollector(job, bundle)
    inputs = collector.resolved(resolved_inputs)
    settings = collector.settings(job.with_config)
    if isinstance(settings.get("__runtime__"), dict):
        settings["__runtime__"] = {**settings["__runtime__"], "experiments_dir": "experiments"}
    request = {
        "job_id": job.job_id,
        "step": job.step,
        "run_id": job.run_id,
        "attempt": job.attempt,
        "attempt_id": job.attempt_id,
        "job_dir": "job",
        "with_config": _redacted(settings),
        "resolved_inputs": inputs,
    }
    _write_json(bundle / "job_request.json", request)
    extras = dict.fromkeys(
        [*workflow_steps()[job.step].extras, *job.required_extras, *_optional_extras(job)]
    )
    (bundle / "requirements.txt").write_text("\n".join(bundle_requirements(extras)) + "\n", encoding="utf-8")
    _pack_code(bundle / "yamelias_code.zip")
    files = {path.relative_to(bundle).as_posix(): path for path in sorted(bundle.rglob("*")) if path.is_file()}
    manifest = {
        "schema_version": "1.0",
        "job_id": job.job_id,
        "attempt_id": job.attempt_id,
        "inputs": collector.listed,
        "files": {name: sha256_file(path) for name, path in files.items()},
    }
    _write_json(bundle / "bundle_manifest.json", manifest)
    notebook = f"run_{safe_job_dirname(job.job_id)}_colab.ipynb"
    _write_json(bundle / notebook, job_notebook(job, {"HF_TOKEN", *_secret_names(job.with_config)}))
    for name in ("bundle_manifest.json", notebook):
        files[name] = bundle / name
    archive = _tar_gz(job_dir / BUNDLE_ARCHIVE, files.items())
    ticket = Ticket(
        job_id=job.job_id,
        step=job.step,
        run_id=job.run_id,
        attempt=job.attempt,
        attempt_id=job.attempt_id,
        cache_key=job.cache_key,
        notebook=notebook,
        inputs=collector.inputs,
    )
    return archive, ticket


# Packing the results, on Colab


def pack_colab_results(work: Path, archive: Path) -> Path:
    """Pack what a job left in ``work/job``, without any path of this machine. It also packs why a job failed."""
    work = work.resolve()
    job = work / "job"
    request = json.loads((work / "job_request.json").read_text(encoding="utf-8"))
    bundled = {item["path"] for item in json.loads((work / "bundle_manifest.json").read_text(encoding="utf-8"))["inputs"]}

    def inside(text: str) -> str | None:
        """Return the path of an existing file relative to ``work``, or None when the text is something else."""
        if not text or len(text) > 4096 or "\n" in text or "\0" in text:
            return None
        path = Path(os.path.normpath(work / text))
        return path.relative_to(work).as_posix() if path.is_relative_to(work) and path != work and path.exists() else None

    def output_name(text: str) -> str:
        name = inside(text)
        if name is None or not name.startswith("job/"):
            raise DataError(code="YAM-DAT-007", origin="outputs", cause=f"Output {text[:200]!r} is not a file of the job.")
        return name.removeprefix("job/")

    def document_text(text: str) -> str:
        name = inside(text)
        if name is not None and name.startswith("job/"):
            return JOB_URI + name.removeprefix("job/")
        return INPUT_URI + name if name in bundled else text

    result_file = job / "job_result.json"
    if result_file.is_file():
        result = json.loads(result_file.read_text(encoding="utf-8"))
    else:
        log = job / "stderr.log"
        tail = log.read_text(encoding="utf-8", errors="replace")[-800:] if log.is_file() else ""
        cause = f"The job ended without a result. Stderr: {tail}"
        result = {"status": "failed", "error": StepExecutionError("YAM-RUN-000", cause, stage=request["step"]).to_dict()}
    if result.get("status") == "ok":
        result["outputs"] = map_strings(result.get("outputs") or {}, output_name)
    result.pop("manifest_path", None)

    rewritten = work / "rewritten"
    shutil.rmtree(rewritten, ignore_errors=True)
    rewritten.mkdir()
    files: dict[str, Path] = {}
    for path in sorted(job.rglob("*")):
        name = path.relative_to(job).as_posix()
        in_checkpoint = any(part.startswith("checkpoint-") for part in name.split("/")[:-1])
        if path.is_symlink() or not path.is_file() or in_checkpoint or name == "job_result.json":
            continue
        content = _read_document(path) if path.parent == job else None
        if content is not None and (changed := map_strings(content, document_text)) != content:
            path = _write_document(rewritten / name, changed)
        files[name] = path
    _write_json(rewritten / "job_result.json", result)
    files["job_result.json"] = rewritten / "job_result.json"
    manifest = {
        "schema_version": "1.0",
        "job_id": request["job_id"],
        "run_id": request["run_id"],
        "attempt_id": request["attempt_id"],
        "files": {name: sha256_file(path) for name, path in files.items()},
    }
    _write_json(rewritten / "results_manifest.json", manifest)
    return _tar_gz(archive, [*files.items(), ("results_manifest.json", rewritten / "results_manifest.json")])


def _read_document(path: Path) -> Any:
    """Return the content of a small JSON or settings file, which may name files of the machine that wrote it."""
    if path.suffix not in {".json", ".yml"} or path.stat().st_size > MAX_DOCUMENT_BYTES:
        return None
    try:
        text = path.read_text(encoding="utf-8")
        content = json.loads(text) if path.suffix == ".json" else yaml.safe_load(text)
        return json.loads(json.dumps(content))  # it must survive the trip
    except (OSError, ValueError, TypeError, RecursionError, yaml.YAMLError):
        return None


def _write_document(path: Path, content: Any) -> Path:
    if path.suffix == ".yml":
        path.write_text(yaml.safe_dump(content, sort_keys=False, allow_unicode=True), encoding="utf-8")
    else:
        _write_json(path, content)
    return path


# Reading the results, here


def _refused(cause: str) -> DataError:
    return DataError(code="YAM-SEC-004", origin=RESULTS_ARCHIVE, cause=cause)


def _damaged(cause: str) -> DataError:
    return DataError(
        code="YAM-DAT-007", origin=RESULTS_ARCHIVE, cause=cause, hint="Download the results from Colab again, without changing them."
    )


class _XzReader:
    """Reads one .xz stream with a memory limit, which ``lzma.open`` does not have."""

    def __init__(self, raw: IO[bytes]) -> None:
        self._raw = raw
        self._xz = lzma.LZMADecompressor(format=lzma.FORMAT_XZ, memlimit=_XZ_MEMORY_BYTES)

    def read(self, size: int) -> bytes:
        while not self._xz.eof:
            fresh = self._raw.read(64 * 1024) if self._xz.needs_input else b""
            if self._xz.needs_input and not fresh:
                raise EOFError("the compressed data ends too early")
            if data := self._xz.decompress(fresh, max_length=size):
                return data
        return b""


@contextlib.contextmanager
def _open_uncompressed(archive: Path) -> Iterator[Any]:
    """Open a tar that may be compressed, without reading it whole. The result only has to be read forward."""
    with archive.open("rb") as raw:
        magic = raw.read(6)
        raw.seek(0)
        if magic.startswith(b"\x1f\x8b"):
            with gzip.GzipFile(fileobj=raw) as source:
                yield source
        elif magic.startswith(b"BZh"):
            with bz2.BZ2File(raw) as source:
                yield source
        else:
            yield _XzReader(raw) if magic == b"\xfd7zXZ\x00" else raw


def _tar_members(archive: Path, max_bytes: int, max_members: int) -> Generator[tuple[str, int, IO[bytes]], None, None]:
    with _open_uncompressed(archive) as raw:
        for member, source in untrusted_tar_members(raw, max_bytes=max_bytes, max_members=max_members, origin=RESULTS_ARCHIVE):
            if member.isdir():
                safe_relative_path(member.name)
                continue
            if source is None or member.type not in {tarfile.REGTYPE, tarfile.AREGTYPE}:
                raise _refused(f"Refused archive entry {member.name[:200]!r}: links and devices are not allowed.")
            yield member.name, member.size, source


def _zip_members(archive: Path, max_members: int) -> Generator[tuple[str, int, IO[bytes]], None, None]:
    with zipfile.ZipFile(archive) as pack:
        if len(pack.infolist()) > max_members:
            raise _refused(f"The archive has more than {max_members} entries.")
        for member in pack.infolist():
            # ``orig_filename``: zipfile itself hides what follows a null byte, and changes backslashes on Windows.
            name = member.orig_filename
            if member.is_dir():
                safe_relative_path(name.rstrip("/"))
                continue
            kind = stat.S_IFMT(member.external_attr >> 16)
            if kind not in {0, stat.S_IFREG} or member.flag_bits & 0x1:
                raise _refused(f"Refused archive entry {name[:200]!r}: links, devices and encrypted files are not allowed.")
            if member.compress_type not in {zipfile.ZIP_STORED, zipfile.ZIP_DEFLATED}:
                # ``zipfile`` expands the other methods without any limit on the memory they take.
                raise _refused(f"Refused archive entry {name[:200]!r}: only the usual 'deflate' compression is allowed.")
            with pack.open(member) as source:
                yield name, member.file_size, source


def unpack_results(
    archive: Path, target: Path, *, max_bytes: int = MAX_UNPACKED_BYTES, max_members: int = MAX_MEMBERS
) -> dict[str, Path]:
    """Extract an untrusted .tar.gz or .zip into the new folder ``target``. Only plain files with safe names are accepted."""
    if not archive.is_file():
        raise DataError(code="YAM-DAT-007", origin=str(archive), cause="The results archive does not exist.")
    if archive.stat().st_size > MAX_RESULTS_BYTES:
        raise _refused("The results archive is too large.")
    target.mkdir(parents=True)
    found: dict[str, Path] = {}
    seen: set[str] = set()
    left = max_bytes
    try:
        is_zip = zipfile.is_zipfile(archive)
        members = _zip_members(archive, max_members) if is_zip else _tar_members(archive, max_bytes, max_members)
        with contextlib.closing(members):  # an open archive cannot be deleted on Windows
            for name, size, source in members:
                relative = safe_relative_path(name)
                top = relative.parts[0].lower()
                if name.lower() in seen or top in _RESERVED or top.startswith(".colab"):
                    raise _refused(f"Refused archive entry {name[:200]!r}: it is repeated, or its name is reserved.")
                left -= size
                if left < 0:
                    raise _refused("The results are too large once extracted.")
                seen.add(name.lower())
                path = target / relative
                path.parent.mkdir(parents=True, exist_ok=True)
                with path.open("xb") as fh:
                    written = 0
                    while chunk := source.read(_COPY_BYTES):
                        written += len(chunk)
                        if written > size:  # the size in a header can be false
                            raise _refused(f"Archive entry {name[:200]!r} is larger than it says.")
                        fh.write(chunk)
                found[name] = path
    except (tarfile.TarError, zipfile.BadZipFile, zlib.error, NotImplementedError, OSError, EOFError, ValueError) as exc:
        raise _damaged(f"Could not read the archive: {type(exc).__name__}: {exc}") from exc
    return found


@dataclass(frozen=True)
class CheckedResults:
    """Results that were extracted and checked, and are not in the folder of the job yet."""

    folder: Path
    status: str
    outputs: dict[str, Any]
    metrics: dict[str, Any]
    rows: list[dict[str, Any]]
    error: dict[str, Any] | None


def _load_object(path: Path | None, what: str) -> dict[str, Any]:
    if path is None or path.stat().st_size > MAX_DOCUMENT_BYTES * 2:
        raise _damaged(f"{what} is missing or too large.")
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (ValueError, RecursionError) as exc:
        raise _damaged(f"{what} is not valid JSON.") from exc
    if not isinstance(data, dict):
        raise _damaged(f"{what} must be a JSON object.")
    return data


def _superseded(cause: str, hint: str) -> StepExecutionError:
    return StepExecutionError(code="YAM-RUN-021", origin="attempt_id", cause=cause, hint=hint)


def _error_fields(raw: Any) -> dict[str, Any]:
    given = raw if isinstance(raw, dict) else {}
    texts = {key: str(given[key])[:4000] for key in ("code", "stage", "origin", "cause", "hint") if given.get(key) is not None}
    return {"code": "YAM-RUN-000", "cause": "The job failed on Colab.", **texts}


@contextlib.contextmanager
def checked_results(archive: Path, job_dir: Path, ticket: Ticket) -> Iterator[CheckedResults]:
    """Extract and check the results of the attempt in ``ticket``. Nothing changes in ``job_dir`` until they are committed."""
    job_dir = job_dir.resolve()
    staging = job_dir / f".colab_import_{uuid.uuid4().hex[:12]}"
    try:
        found = unpack_results(archive, staging)
        manifest = _load_object(found.pop("results_manifest.json", None), "results_manifest.json")
        if manifest.get("attempt_id") != ticket.attempt_id or manifest.get("job_id") != ticket.job_id:
            raise _superseded(
                "These results are from another attempt or another job, so they were refused.",
                f"Import the results of the current bundle of job '{ticket.job_id}'.",
            )
        hashes = manifest.get("files")
        if not isinstance(hashes, dict) or set(hashes) != set(found):
            raise _damaged("The files of the archive are not the ones it lists.")
        for name, expected in hashes.items():
            if sha256_file(found[name]) != expected:
                raise _damaged(f"'{name}' does not match its SHA-256.")
        result = _load_object(found.get("job_result.json"), "job_result.json")
        yield _read_result(result, staging, job_dir, ticket)
    finally:
        shutil.rmtree(staging, ignore_errors=True)


def _read_result(result: dict[str, Any], staging: Path, job_dir: Path, ticket: Ticket) -> CheckedResults:
    if result.get("status") == "failed":
        return CheckedResults(staging, "failed", {}, {}, [], _error_fields(result.get("error")))
    if result.get("status") != "ok":
        raise _damaged("job_result.json has no valid status.")
    checked = _validate_ok_payload({**result, "manifest_path": None})
    if isinstance(checked, str):
        raise _damaged(checked)
    outputs, metrics, _, rows = checked

    def output_path(text: str) -> str:
        # Any other path would let the archive make yamelias read, save or send another file of this computer.
        relative = safe_relative_path(text)
        if not (staging / relative).exists():
            raise _damaged(f"Output {text[:200]!r} is not in the archive.")
        return str(job_dir / relative)

    outputs = map_strings(outputs, output_path)
    inputs = {name: Path(path) for name, path in ticket.inputs.items()}
    for path in [p for p in staging.iterdir() if p.is_file() and p.name not in {"job_result.json", "job_manifest.json"}]:
        content = _read_document(path)
        if content is not None and (changed := map_strings(content, lambda text: from_uri(text, job_dir, inputs))) != content:
            _write_document(path, changed)
    manifest = _read_document(staging / "job_manifest.json") if (staging / "job_manifest.json").is_file() else None
    if isinstance(manifest, dict):
        manifest = map_strings(manifest, lambda text: from_uri(text, job_dir, inputs))
        manifest["artifacts"] = _artifact_hashes(outputs, staging, job_dir)  # the documents changed with their paths
        _write_json(staging / "job_manifest.json", {**manifest, "outputs": outputs, "machine": "colab"})
    rows = [{**row, "job_id": ticket.job_id} for row in rows]
    return CheckedResults(staging, "ok", outputs, metrics, rows, None)


def _artifact_hashes(outputs: dict[str, Any], staging: Path, job_dir: Path) -> dict[str, str]:
    hashes = {}
    for name, value in outputs.items():
        listed = {name: value} if isinstance(value, str) else {f"{name}[{i}]": item for i, item in enumerate(value)} if isinstance(value, list) else {}
        for key, item in listed.items():
            path = staging / Path(item).relative_to(job_dir) if isinstance(item, str) else staging
            if path.is_file() and path.name != "job_manifest.json":
                hashes[key] = sha256_file(path)
    return hashes


def commit_results(results: CheckedResults, job_dir: Path, ticket: Ticket) -> JobResult:
    """Move checked results into the folder of the job, as if it had run here."""
    job_dir = job_dir.resolve()
    (results.folder / "results_manifest.json").unlink(missing_ok=True)
    manifest = job_dir / "job_manifest.json" if (results.folder / "job_manifest.json").is_file() else None
    payload = {
        "status": results.status,
        "outputs": results.outputs,
        "metrics": results.metrics,
        "leaderboard_rows": results.rows,
        "manifest_path": str(manifest) if manifest else None,
        **({"error": results.error} if results.error else {}),
    }
    _write_json(results.folder / "job_result.json", payload)
    _write_json(results.folder / "leaderboard_rows.json", results.rows)
    for item in list(results.folder.iterdir()):
        target = job_dir / item.name
        if target.is_dir():
            shutil.rmtree(target)
        os.replace(item, target)
    return JobResult(
        ticket.job_id,
        "ok" if results.status == "ok" else "failed",
        ticket.attempt,
        0 if results.status == "ok" else 1,
        0.0,
        outputs=results.outputs,
        metrics=results.metrics,
        error=results.error,
        stdout_log=job_dir / "stdout.log",
        stderr_log=job_dir / "stderr.log",
        manifest_path=manifest,
        leaderboard_rows=results.rows,
    )


# The ticket of a pending job


def load_ticket(job_dir: Path) -> Ticket | None:
    """Return the ticket of a job that was handed over, or None."""
    try:
        return Ticket.model_validate_json((job_dir / TICKET_FILE).read_text(encoding="utf-8"))
    except (OSError, ValidationError, ValueError):
        return None


def handed_over(job_dir: Path, resume_key: str) -> Ticket | None:
    """Return the ticket of the same job, with the same settings and inputs, if its bundle or its results are still good."""
    ticket = load_ticket(job_dir)
    if ticket is None or ticket.resume_key != resume_key:
        return None
    if ticket.state == "pending":
        return pending_ticket(job_dir)
    return ticket if ticket.state == "imported" else None


def save_ticket(job_dir: Path, ticket: Ticket) -> None:
    _atomic_write_text(job_dir / TICKET_FILE, ticket.model_dump_json(indent=2) + "\n")


def pending_ticket(job_dir: Path) -> Ticket | None:
    """Return the ticket of a job whose bundle is ready and whose results have not arrived."""
    ticket = load_ticket(job_dir)
    return ticket if ticket is not None and ticket.state == "pending" and (job_dir / BUNDLE_ARCHIVE).is_file() else None


def instructions(ticket: Ticket, run_dir: Path) -> str:
    """Tell a person how to run the job on Colab and bring its results back."""
    return (
        f"Extract {ticket.notebook} from {BUNDLE_ARCHIVE}, open it in Google Colab, choose Run all and upload {BUNDLE_ARCHIVE} when asked. "
        f'Then run: yamelias colab import-results "{run_dir}" --job "{ticket.job_id}" --results {RESULTS_ARCHIVE}, '
        "and resume the run."
    )


def announce_handover(event_log: EventLog | None, job_dir: Path, ticket: Ticket) -> None:
    run_dir = event_log.path.parent if event_log is not None else job_dir
    emit_colab(
        event_log,
        "handover_ready",
        ticket,
        instructions(ticket, run_dir),
        bundle_path=str(job_dir / BUNDLE_ARCHIVE),
        notebook=ticket.notebook,
        attempt_id=ticket.attempt_id,
    )


def show_handovers(summary: dict[str, Any]) -> dict[str, Any]:
    """Mark in the summary of a run the jobs that wait for a person to run them on Colab."""
    run_dir = Path(summary["run_dir"])
    for job_id, info in summary["jobs"].items():
        if info.get("status") != "queued":
            continue
        try:
            ticket = pending_ticket(run_dir / "jobs" / safe_job_relpath(job_id))
        except YameliasError:
            continue
        if ticket is not None:
            info.update(status=AWAITING, colab_bundle_available=True, colab_notebook=ticket.notebook, attempt_id=ticket.attempt_id)
            summary["counts"]["queued"] -= 1
            summary["counts"][AWAITING] = summary["counts"].get(AWAITING, 0) + 1
    return summary


def _open_job(run_dir: Path, job_id: str) -> tuple[Path, Ticket]:
    if not (run_dir / "events.jsonl").is_file():
        raise DataError(
            code="YAM-DAT-007", origin=str(run_dir), cause="This is not the folder of a run.", hint="Pass experiments/<workflow>/runs/<run_id>."
        )
    job_dir = run_dir / "jobs" / safe_job_relpath(job_id)
    ticket = load_ticket(job_dir)
    if ticket is None or ticket.state != "pending" or ticket.job_id != job_id:
        raise _superseded(f"Job '{job_id}' is not waiting for results from Colab.", "Check its state with `yamelias status <run>`.")
    return job_dir, ticket


def check_importable(run_dir: str | Path, job_id: str) -> Path:
    """Return the folder of a job that waits for results, or raise."""
    return _open_job(Path(run_dir).resolve(), job_id)[0]


@contextlib.contextmanager
def _claimed(job_dir: Path, ticket: Ticket) -> Iterator[None]:
    """Let only one import commit, and only while the attempt is still the current one."""
    claimed = job_dir / CLAIMED_TICKET
    late = _superseded("Another import or a new attempt replaced this one.", "Check the run with `yamelias status <run>`.")
    try:
        fd = os.open(claimed, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
        os.close(fd)
    except OSError as exc:
        raise late from exc
    try:
        current = load_ticket(job_dir)
        if current is None or current.attempt_id != ticket.attempt_id or current.state != "pending":
            raise late
        yield
    finally:
        claimed.unlink(missing_ok=True)


def import_colab_results(run_dir: str | Path, job_id: str, archive: str | Path) -> JobResult:
    """Check the results that a person brought from Colab, and finish the job with them.

    ``yamelias run --resume`` then continues with the jobs that depend on it.
    """
    run_dir = Path(run_dir).resolve()
    job_dir, ticket = _open_job(run_dir, job_id)
    log = EventLog(run_dir / "events.jsonl", run_id=run_dir.name)
    with checked_results(Path(archive), job_dir, ticket) as results, _claimed(job_dir, ticket):
        done = commit_results(results, job_dir, ticket)
        save_ticket(job_dir, ticket.model_copy(update={"state": "imported" if done.status == "ok" else "failed"}))
    data: dict[str, Any] = {"machine": "colab", "attempt_id": ticket.attempt_id}
    if done.status == "ok":
        data["outputs"] = done.outputs
        if ticket.cache_key:
            data["cache_key"] = ticket.cache_key
            if ticket.use_cache:
                _store_in_cache(run_dir, job_dir, ticket, done)
    log.emit(
        "finished" if done.status == "ok" else "failed",
        job_id=ticket.job_id, attempt=ticket.attempt, step=ticket.step, error=done.error, data=data,
    )
    return done


def _store_in_cache(run_dir: Path, job_dir: Path, ticket: Ticket, done: JobResult) -> None:
    if run_dir.parent.name != "runs" or ticket.cache_key is None:
        return  # a run that was moved has no cache next to it
    with contextlib.suppress(OSError):  # the run itself keeps the result
        SemanticCache(run_dir.parents[2] / ".cache").store(
            ticket.cache_key,
            step=ticket.step,
            job_dir=job_dir,
            outputs=done.outputs,
            metrics=done.metrics,
            leaderboard_rows=done.leaderboard_rows,
            plugins=ticket.plugins,
        )


class ColabFreeExecutor:
    """Prepares a bundle for a person to run on Colab free, and never talks to Colab itself (D11)."""

    def submit(
        self,
        job: JobSpec,
        resolved_inputs: dict[str, Any],
        *,
        event_log: EventLog | None = None,
        cancel_event: threading.Event | None = None,
    ) -> JobResult:
        if cancel_event is not None and cancel_event.is_set():
            return cancelled_result(job, event_log)
        job_dir = Path(job.job_dir).resolve()
        _, ticket = build_bundle(job, resolved_inputs)
        save_ticket(job_dir, ticket)
        announce_handover(event_log, job_dir, ticket)
        return JobResult(job.job_id, AWAITING, job.attempt, 0, 0.0)  # type: ignore[arg-type]


def cancelled_result(job: JobSpec, event_log: EventLog | None) -> JobResult:
    error = StepExecutionError(
        code="YAM-RUN-011", stage=job.step, origin=job.job_id, cause=f"Job '{job.job_id}' was cancelled."
    ).to_dict()
    if event_log is not None:
        event_log.emit("cancelled", job_id=job.job_id, attempt=job.attempt, step=job.step, error=error)
    return JobResult(job.job_id, "cancelled", job.attempt, -1, 0.0, error=error)


def main(argv: list[str] | None = None, say: Callable[[str], None] = print) -> int:
    """Pack the results of a bundle. The notebook runs this on Colab."""
    args = sys.argv[1:] if argv is None else argv
    if len(args) != 2:
        sys.stderr.write("Usage: python -m yamelias.colab.handover <bundle folder> <results.tar.gz>\n")
        return 2
    say(str(pack_colab_results(Path(args[0]), Path(args[1]))))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
