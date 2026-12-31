"""3-zone workflow storage layout, hardlink-or-copy staging, and semantic cache (C3, C4)."""

from __future__ import annotations

import hashlib
import importlib.metadata
import json
import lzma
import os
import re
import shutil
import tarfile
import threading
import time
import uuid
import zlib
from collections.abc import Callable, Iterator, Mapping
from datetime import UTC, datetime
from pathlib import Path
from typing import IO, Any

from yamelias.core.errors import ConfigError, DataError
from yamelias.core.manifest import sha256_file

OPERATIONAL_FIELDS: frozenset[str] = frozenset(
    {
        "n_jobs",
        "runs_on",
        "retries",
        "timeout_minutes",
        "continue_on_error",
        "benchmark",
        "parallel_stages",
        "cache_pipelines",
        "experiments_dir",
    }
)

_STEP_CRITICAL_LIBS: dict[str, tuple[str, ...]] = {
    "classification": ("scikit-learn", "joblib"),
    "llm": ("torch", "transformers", "peft"),
    "deep_learning": ("torch", "scikit-learn"),
    "rag": ("faiss-cpu", "sentence-transformers"),
}
# Libraries whose version decides the result of some step: a worker reports the ones it has.
CRITICAL_LIBRARIES: tuple[str, ...] = tuple(dict.fromkeys(lib for libs in _STEP_CRITICAL_LIBS.values() for lib in libs))
_UNSAFE_DIR_CHARS = re.compile(r'[<>:"/\\|?*\x00-\x1f]+')
_WINDOWS_DEVICE = re.compile(r"(?:con|prn|aux|nul|com\d|lpt\d)(?:\.|$)", re.IGNORECASE)
_ATOMIC_WRITE_LOCK = threading.Lock()
MAX_ARCHIVE_MEMBERS = 20_000
# What ``tarfile`` may load to find one entry. Real headers, even with long names, need a few KB.
MAX_TAR_HEADER_BYTES = 64 * 1024
# Room for the headers and the padding of each entry, besides its content.
_TAR_ENTRY_OVERHEAD = 4096
_SKIP_BYTES = 1024 * 1024


def _atomic_write_text(target: Path, text: str) -> Path:
    """Write ``text`` to ``target`` via a unique temp file and atomic replace (Windows/thread safe)."""
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp = target.parent / f".{target.name}.{os.getpid()}.{uuid.uuid4().hex[:8]}.tmp"
    try:
        tmp.write_text(text, encoding="utf-8")
        with _ATOMIC_WRITE_LOCK:
            for attempt in range(10):
                try:
                    os.replace(tmp, target)
                    return target
                except PermissionError:
                    if attempt == 9:
                        raise
                    time.sleep(0.005 * (attempt + 1))
    finally:
        if tmp.exists():
            tmp.unlink(missing_ok=True)
    return target


def workflow_root(experiments_dir: str | Path, workflow_name: str) -> Path:
    return Path(experiments_dir) / workflow_name


def runs_root(experiments_dir: str | Path, workflow_name: str) -> Path:
    return workflow_root(experiments_dir, workflow_name) / "runs"


def cache_root(experiments_dir: str | Path) -> Path:
    return Path(experiments_dir) / ".cache"


def safe_job_dirname(job_id: str) -> str:
    """Map a job or matrix cell ID onto a cross-platform safe directory name under ``jobs/``."""
    cleaned = _UNSAFE_DIR_CHARS.sub("_", job_id).strip(". ")
    if cleaned == job_id and cleaned and ".." not in cleaned:
        return cleaned
    short = hashlib.sha256(job_id.encode("utf-8")).hexdigest()[:8]
    prefix = cleaned.replace("..", "_")[:80] or "job"
    return f"{prefix}_{short}"


def safe_job_relpath(job_id: str) -> Path:
    """Map a scoped job ID onto nested safe folders: ``bench/train`` becomes ``bench/train`` under ``jobs/``.

    Only slashes before the first ``[`` are scopes: matrix values such as model names may contain slashes too.
    """
    scoped, bracket, cell = job_id.partition("[")
    segments = scoped.split("/")
    if any(segment.strip() in {"", ".", ".."} for segment in segments):
        raise ConfigError(
            code="YAM-CFG-015",
            origin=f"jobs.{job_id}",
            cause=f"Unsafe job id {job_id!r}: it has an empty, '.' or '..' segment.",
        )
    segments[-1] += bracket + cell
    return Path(*(safe_job_dirname(segment) for segment in segments))


def write_latest_pointer(wf_root: Path, *, run_id: str, run_dir: Path) -> Path:
    """Atomically write a Windows-safe ``latest.json`` pointer for ``wf_root``."""
    target = wf_root / "latest.json"
    payload = {
        "run_id": run_id,
        "run_dir": str(run_dir.resolve()),
        "updated_at": datetime.now(UTC).isoformat(),
    }
    return _atomic_write_text(target, json.dumps(payload, indent=2, ensure_ascii=False) + "\n")


def sha256_path(path: str | Path) -> str:
    """Hash raw bytes of a file or deterministically hash every file inside a directory."""
    p = Path(path)
    if p.is_file():
        return sha256_file(p)
    if p.is_dir():
        digest = hashlib.sha256()
        # Sort by text: Windows and Linux order paths differently, and both must get the same hash.
        for rel, child in sorted((f.relative_to(p).as_posix(), f) for f in p.rglob("*") if f.is_file()):
            digest.update(rel.encode("utf-8"))
            digest.update(b"\0")
            digest.update(sha256_file(child).encode("ascii"))
            digest.update(b"\n")
        return digest.hexdigest()
    return hashlib.sha256(f"missing:{p}".encode()).hexdigest()


def link_or_copy(src: str | Path, dst: str | Path) -> Path:
    """Hardlink a file (or tree of files) when possible, falling back to ``shutil.copy2``."""
    src_path, dst_path = Path(src), Path(dst)
    if src_path.is_dir():
        dst_path.mkdir(parents=True, exist_ok=True)
        for child in sorted(src_path.rglob("*")):
            rel = child.relative_to(src_path)
            target = dst_path / rel
            if child.is_dir():
                target.mkdir(parents=True, exist_ok=True)
            else:
                link_or_copy(child, target)
        return dst_path
    dst_path.parent.mkdir(parents=True, exist_ok=True)
    if dst_path.exists():
        dst_path.unlink()
    try:
        os.link(src_path, dst_path)
    except OSError:
        shutil.copy2(src_path, dst_path)
    return dst_path


def safe_relative_path(name: str) -> Path:
    """Return an untrusted POSIX path as a relative one, or raise if it could leave its folder on any system."""
    for part in name.split("/"):
        if part in {"", ".", ".."} or part[-1] in ". " or _UNSAFE_DIR_CHARS.search(part) or _WINDOWS_DEVICE.match(part):
            raise DataError(
                code="YAM-SEC-004", origin="artifact", cause=f"Unsafe file path {name[:200]!r}: it could leave the folder it belongs to."
            )
    return Path(*name.split("/"))


def pack_files(archive: Path, files: Mapping[str, Path]) -> Path:
    """Write ``files`` (name inside the archive -> file) to a plain tar. The same files always give the same bytes."""
    with tarfile.open(archive, "w", format=tarfile.PAX_FORMAT) as tar:
        for name, path in sorted(files.items()):
            safe_relative_path(name)
            info = tarfile.TarInfo(name)
            with path.open("rb") as fh:
                info.size = os.fstat(fh.fileno()).st_size
                tar.addfile(info, fh)
    return archive


class _GuardedReader:
    """The part of a file that ``tarfile`` needs to read an untrusted archive, going only forward and with limits.

    ``tarfile`` loads extended headers whole, whatever size they declare, so that size is refused before reading them.
    """

    def __init__(self, source: Any, max_bytes: int, origin: str) -> None:
        self._source, self._max_bytes, self._origin = source, max_bytes, origin
        self._position = 0
        self._header_left: int | None = MAX_TAR_HEADER_BYTES

    def refused(self, cause: str) -> DataError:
        return DataError(code="YAM-SEC-004", origin=self._origin, cause=cause)

    def expect_header(self, expected: bool) -> None:
        """Say whether the next reads look for an entry, or read the content of the one that was found."""
        self._header_left = MAX_TAR_HEADER_BYTES if expected else None

    def _take(self, size: int) -> bytes:
        data = b""
        try:
            while len(data) < size and (chunk := self._source.read(size - len(data))):
                data += chunk
        except (zlib.error, lzma.LZMAError) as exc:
            raise OSError(f"damaged compressed data: {exc}") from exc
        self._position += len(data)
        if self._position > self._max_bytes:
            raise self.refused("The archive is too large once extracted.")
        return data

    def read(self, size: int = -1) -> bytes:
        if self._header_left is not None:
            if not 0 <= size <= self._header_left:
                raise self.refused("Refused an archive entry whose headers are too large.")
            self._header_left -= size
        elif size < 0:
            raise self.refused("Refused an archive entry without a valid size.")
        return self._take(size)

    def seek(self, offset: int) -> int:
        if offset < self._position:
            raise self.refused("Refused an archive whose entries overlap.")
        while self._position < offset and self._take(min(_SKIP_BYTES, offset - self._position)):
            pass
        return self._position

    def tell(self) -> int:
        return self._position


def untrusted_tar_members(
    source: Any, *, max_bytes: int, max_members: int = MAX_ARCHIVE_MEMBERS, origin: str = "artifact"
) -> Iterator[tuple[tarfile.TarInfo, IO[bytes] | None]]:
    """Yield each entry of an untrusted tar with its content, which is None for anything but a file.

    ``source`` only needs ``read`` and gives the tar without compression. ``max_bytes`` limits the content of all files.
    Every entry counts for ``max_members``. The caller still has to check names, types and sizes.
    """
    reader = _GuardedReader(source, max_bytes + (max_members + 1) * _TAR_ENTRY_OVERHEAD, origin)
    count = 0
    try:
        with tarfile.open(fileobj=reader, mode="r:") as tar:  # type: ignore[call-overload]
            while (member := tar.next()) is not None:
                tar.members.clear()  # it would keep the headers of every entry
                count += 1
                if count > max_members:
                    raise reader.refused(f"The archive has more than {max_members} entries.")
                if member.size < 0:
                    raise reader.refused(f"Refused archive entry {member.name[:200]!r}: its size is not valid.")
                reader.expect_header(False)
                yield member, tar.extractfile(member) if member.isreg() and not member.issparse() else None
                reader.expect_header(True)
    except RecursionError as exc:  # each extended header can be followed by another one
        raise reader.refused("Refused an archive entry with too many headers.") from exc
    except ValueError as exc:
        raise tarfile.ReadError(f"invalid header: {exc}") from exc


def unpack_files(archive: Path, target: Path, *, max_members: int = MAX_ARCHIVE_MEMBERS) -> dict[str, Path]:
    """Extract an untrusted tar into the new folder ``target``. Only plain files with safe names are accepted."""
    target.mkdir(parents=True)
    found: dict[str, Path] = {}
    seen: set[str] = set()
    limit = archive.stat().st_size
    try:
        with archive.open("rb") as raw:
            for member, source in untrusted_tar_members(raw, max_bytes=limit, max_members=max_members):
                relative = safe_relative_path(member.name)
                # Links could lead outside, and a sparse file can claim to be far bigger than the archive.
                plain = member.type in {tarfile.REGTYPE, tarfile.AREGTYPE} and not member.issparse() and member.size <= limit
                if not plain or member.name.lower() in seen:
                    raise DataError(
                        code="YAM-SEC-004", origin="artifact", cause=f"Refused archive entry {member.name[:200]!r}: only plain files are allowed, once each."
                    )
                seen.add(member.name.lower())
                path = target / relative
                path.parent.mkdir(parents=True, exist_ok=True)
                with path.open("xb") as fh:
                    shutil.copyfileobj(source, fh)  # type: ignore[arg-type]
                found[member.name] = path
    except (tarfile.TarError, OSError, EOFError) as exc:
        raise DataError(code="YAM-DAT-007", origin="artifact", cause=f"Could not read the archive: {type(exc).__name__}: {exc}") from exc
    return found


def map_strings(value: Any, change: Callable[[str], Any]) -> Any:
    """Return a copy of a JSON-like value with ``change`` applied to every string that is not a key."""
    if isinstance(value, dict):
        return {key: map_strings(item, change) for key, item in value.items()}
    if isinstance(value, list | tuple):
        return [map_strings(item, change) for item in value]
    return change(value) if isinstance(value, str) else value


def _strip_operational(value: Any) -> Any:
    if isinstance(value, dict):
        return {k: _strip_operational(v) for k, v in sorted(value.items()) if k not in OPERATIONAL_FIELDS}
    if isinstance(value, list):
        return [_strip_operational(item) for item in value]
    return value


def _major_minor(pkg_name: str) -> str | None:
    try:
        ver = importlib.metadata.version(pkg_name)
    except importlib.metadata.PackageNotFoundError:
        return None
    parts = ver.split(".")
    return ".".join(parts[:2]) if len(parts) >= 2 else ver


def resolve_device_class(requested_device: str) -> str:
    """Resolve ``cpu`` vs ``cuda`` for semantic cache keys without requiring heavy imports."""
    if requested_device == "cpu":
        return "cpu"
    if requested_device == "cuda":
        return "cuda"
    try:
        import torch

        return "cuda" if torch.cuda.is_available() else "cpu"
    except Exception:
        return "cpu"


def is_environment_sensitive(step_name: str, device_sensitive: bool) -> bool:
    """Return True when the device or the libraries of a machine can change the result of a step."""
    return device_sensitive or step_name in _STEP_CRITICAL_LIBS


def compute_semantic_cache_key(
    *,
    step_name: str,
    step_version: str,
    with_config: dict[str, Any],
    input_digests: dict[str, Any],
    random_state: int,
    device_class: str = "cpu",
    device_sensitive: bool = False,
    redact_samples: bool = False,
    strip_operational: bool = True,
    library_versions: Mapping[str, str] | None = None,
) -> str:
    """Hash scientific inputs into a deterministic 64-char SHA-256 semantic cache key (C4).

    ``device_class`` and ``library_versions`` describe the machine that runs the job. Without versions, it is this one.
    """
    libs = {}
    for pkg in _STEP_CRITICAL_LIBS.get(step_name, ()):
        found = _major_minor(pkg) if library_versions is None else library_versions.get(pkg)
        if found is not None:
            libs[pkg] = ".".join(found.split(".")[:2])
    payload: dict[str, Any] = {
        "schema": "semantic_cache_v1",
        "step_name": step_name,
        "step_version": step_version,
        "with": _strip_operational(with_config) if strip_operational else with_config,
        "inputs": input_digests,
        "random_state": int(random_state),
        "libs": libs,
        "redact_samples": bool(redact_samples),
    }
    if device_sensitive:
        payload["device_class"] = device_class
    raw = json.dumps(payload, sort_keys=True, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()


def extract_with_file_digests(step_name: str, with_config: dict[str, Any]) -> dict[str, Any]:
    """Hash local files referenced inside ``with:`` config (e.g. datasets, llm.data, font_path, local models)."""
    digests: dict[str, Any] = {}
    if step_name == "preprocessing":
        datasets = with_config.get("datasets")
        if isinstance(datasets, list):
            file_hashes = [
                sha256_path(ds["file"])
                for ds in datasets
                if isinstance(ds, dict) and isinstance(ds.get("file"), str) and ds["file"].strip()
            ]
            if file_hashes:
                digests["with.datasets.files"] = file_hashes
    elif step_name == "llm":
        data = with_config.get("data")
        if isinstance(data, dict) and isinstance(data.get("file"), str) and data["file"].strip():
            digests["with.data.file"] = sha256_path(data["file"])
        bm = with_config.get("base_model")
        if isinstance(bm, str) and bm.strip() and Path(bm).exists():
            digests["with.base_model"] = sha256_path(bm)
    elif step_name == "deep_learning":
        model = with_config.get("sentence_model")
        used = with_config.get("representation") == "sentence_transformer"
        if used and isinstance(model, str) and model.strip() and Path(model).exists():
            digests["with.sentence_model"] = sha256_path(model)
    elif step_name == "wordclouds":
        fp = with_config.get("font_path")
        if isinstance(fp, str) and fp.strip() and Path(fp).exists():
            digests["with.font_path"] = sha256_path(fp)
    elif step_name == "rag":
        for sec in ("embedding", "generator"):
            sub = with_config.get(sec)
            if isinstance(sub, dict):
                mn = sub.get("model_name")
                if isinstance(mn, str) and mn.strip() and Path(mn).exists():
                    digests[f"with.{sec}.model_name"] = sha256_path(mn)
        retrieval = with_config.get("retrieval")
        if isinstance(retrieval, dict) and isinstance(retrieval.get("reranker"), dict):
            rr_mn = retrieval["reranker"].get("model_name")
            if isinstance(rr_mn, str) and rr_mn.strip() and Path(rr_mn).exists():
                digests["with.retrieval.reranker.model_name"] = sha256_path(rr_mn)
    return digests


def _to_relative_paths(value: Any, base_root: Path) -> Any:
    """Convert paths inside ``base_root`` to pure POSIX relative strings (CWD-independent)."""
    resolved_base = base_root.resolve()
    if isinstance(value, str) and value:
        try:
            return Path(value).resolve().relative_to(resolved_base).as_posix()
        except ValueError:
            return value
    if isinstance(value, list):
        return [_to_relative_paths(v, resolved_base) for v in value]
    if isinstance(value, dict):
        return {k: _to_relative_paths(v, resolved_base) for k, v in value.items()}
    return value


def from_relative_paths(value: Any, target_root: Path) -> Any:
    """Resolve stored POSIX relative paths against ``target_root`` (CWD-independent)."""
    resolved_target = target_root.resolve()
    if isinstance(value, str) and value:
        p = Path(value)
        return str((resolved_target / p).resolve()) if not p.is_absolute() else value
    if isinstance(value, list):
        return [from_relative_paths(v, resolved_target) for v in value]
    if isinstance(value, dict):
        return {k: from_relative_paths(v, resolved_target) for k, v in value.items()}
    return value


def _collect_paths(value: Any, out: list[Path]) -> None:
    if isinstance(value, str) and value:
        p = Path(value)
        if p.exists():
            out.append(p)
    elif isinstance(value, list):
        for item in value:
            _collect_paths(item, out)
    elif isinstance(value, dict):
        for item in value.values():
            _collect_paths(item, out)


class SemanticCache:
    """Disposable content-addressed cache in ``experiments/.cache/`` using hardlink-or-copy."""

    def __init__(self, root: str | Path) -> None:
        self.root = Path(root)

    def entry_dir(self, cache_key: str) -> Path:
        return self.root / "jobs" / cache_key

    def lookup(self, cache_key: str) -> dict[str, Any] | None:
        entry_file = self.entry_dir(cache_key) / "cache_entry.json"
        if not entry_file.is_file():
            return None
        try:
            entry = json.loads(entry_file.read_text(encoding="utf-8"))
        except (OSError, UnicodeDecodeError, json.JSONDecodeError):
            return None
        art_root = self.entry_dir(cache_key) / "artifacts"
        for rel, expected_sha in (entry.get("artifact_hashes") or {}).items():
            candidate = art_root / rel
            if not candidate.exists() or sha256_path(candidate) != expected_sha:
                return None
        return entry

    def _publish_staged_entry(self, cache_key: str, staging_dir: Path, target_dir: Path) -> Path:
        """Atomically publish ``staging_dir`` to ``target_dir``, handling concurrent writers safely."""
        with _ATOMIC_WRITE_LOCK:
            if target_dir.exists():
                if self.lookup(cache_key) is not None:
                    return target_dir / "cache_entry.json"
                corrupt = target_dir.parent / f".corrupt_{cache_key}_{os.getpid()}_{uuid.uuid4().hex[:8]}"
                try:
                    os.rename(target_dir, corrupt)
                except OSError:
                    if self.lookup(cache_key) is not None:
                        return target_dir / "cache_entry.json"
                    raise
                shutil.rmtree(corrupt, ignore_errors=True)
            try:
                os.rename(staging_dir, target_dir)
            except OSError:
                if self.lookup(cache_key) is not None:
                    return target_dir / "cache_entry.json"
                raise
        return target_dir / "cache_entry.json"

    def store(
        self,
        cache_key: str,
        *,
        step: str,
        job_dir: Path,
        outputs: dict[str, Any],
        metrics: dict[str, Any] | None = None,
        leaderboard_rows: list[dict[str, Any]] | None = None,
        plugins: dict[str, str] | None = None,
    ) -> Path:
        """Persist job outputs into ``.cache/jobs/<cache_key>/`` atomically with SHA-256 verification."""
        ed = self.entry_dir(cache_key)
        ed.parent.mkdir(parents=True, exist_ok=True)
        staging = ed.parent / f".staging_{cache_key}_{os.getpid()}_{uuid.uuid4().hex[:8]}"
        art_root = staging / "artifacts"
        art_root.mkdir(parents=True, exist_ok=True)
        resolved_job = job_dir.resolve()

        try:
            paths: list[Path] = []
            _collect_paths(outputs, paths)
            settings_file = resolved_job / "settings.yml"
            if settings_file.is_file():
                paths.append(settings_file)

            artifact_hashes: dict[str, str] = {}
            seen: set[str] = set()
            for src in paths:
                try:
                    rel = src.resolve().relative_to(resolved_job).as_posix()
                except ValueError:
                    continue
                if rel in seen or rel == "job_manifest.json":
                    continue
                seen.add(rel)
                dst = art_root / rel
                link_or_copy(src, dst)
                artifact_hashes[rel] = sha256_path(dst)

            rel_outputs = _to_relative_paths(outputs, resolved_job)
            entry_payload = {
                "schema_version": "1.0",
                "cache_key": cache_key,
                "step": step,
                "stored_at": datetime.now(UTC).isoformat(),
                "outputs_rel": rel_outputs,
                "metrics": dict(metrics or {}),
                "leaderboard_rows": list(leaderboard_rows or []),
                "plugins": dict(plugins or {}),
                "artifact_hashes": artifact_hashes,
            }
            (staging / "cache_entry.json").write_text(
                json.dumps(entry_payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
            )
            return self._publish_staged_entry(cache_key, staging, ed)
        finally:
            if staging.exists():
                shutil.rmtree(staging, ignore_errors=True)

    def materialize(
        self,
        cache_key: str,
        target_job_dir: Path,
        *,
        job_id: str | None = None,
        run_id: str | None = None,
    ) -> tuple[dict[str, Any], dict[str, Any], list[dict[str, Any]]]:
        """Materialize a verified cache entry into ``target_job_dir`` via hardlink-or-copy."""
        entry = self.lookup(cache_key)
        if entry is None:
            raise KeyError(f"Cache entry '{cache_key}' is missing or corrupted.")
        art_root = self.entry_dir(cache_key) / "artifacts"
        target_dir = target_job_dir.resolve()
        if target_dir.exists():
            shutil.rmtree(target_dir)
        target_dir.mkdir(parents=True, exist_ok=True)
        for rel in (entry.get("artifact_hashes") or {}):
            link_or_copy(art_root / rel, target_dir / rel)
        outputs = from_relative_paths(entry.get("outputs_rel") or {}, target_dir)
        lb_rows = [
            ({**row, "job_id": job_id} if job_id is not None else dict(row))
            for row in (entry.get("leaderboard_rows") or [])
        ]
        (target_dir / "leaderboard_rows.json").write_text(
            json.dumps(lb_rows, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
        )
        manifest_payload: dict[str, Any] = {
            "schema_version": "1.0",
            "job_id": job_id or target_dir.name,
            "step": entry.get("step"),
            "run_id": run_id,
            "cached": True,
            "cache_key": cache_key,
            "outputs": outputs,
            "artifacts": dict(entry.get("artifact_hashes") or {}),
        }
        if entry.get("plugins"):
            manifest_payload["plugins"] = dict(entry["plugins"])
        manifest_path = target_dir / "job_manifest.json"
        manifest_path.write_text(json.dumps(manifest_payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        if (entry.get("outputs_rel") or {}).get("manifest") == "job_manifest.json":
            outputs["manifest"] = str(manifest_path)
        return outputs, dict(entry.get("metrics") or {}), lb_rows
