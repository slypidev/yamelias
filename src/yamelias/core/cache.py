"""3-zone workflow storage layout, hardlink-or-copy staging, and semantic cache (C3, C4)."""

from __future__ import annotations

import hashlib
import importlib.metadata
import json
import os
import re
import shutil
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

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
    "rag": ("faiss-cpu", "sentence-transformers"),
}
_UNSAFE_DIR_CHARS = re.compile(r'[<>:"/\\|?*\x00-\x1f]+')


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


def write_latest_pointer(wf_root: Path, *, run_id: str, run_dir: Path) -> Path:
    """Atomically write a Windows-safe ``latest.json`` pointer for ``wf_root``."""
    wf_root.mkdir(parents=True, exist_ok=True)
    target = wf_root / "latest.json"
    tmp = wf_root / f".latest.{os.getpid()}.tmp"
    payload = {
        "run_id": run_id,
        "run_dir": str(run_dir.resolve()),
        "updated_at": datetime.now(UTC).isoformat(),
    }
    tmp.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    os.replace(tmp, target)
    return target


def sha256_path(path: str | Path) -> str:
    """Hash raw bytes of a file or deterministically hash every file inside a directory."""
    p = Path(path)
    if p.is_file():
        return sha256_file(p)
    if p.is_dir():
        digest = hashlib.sha256()
        for child in sorted(f for f in p.rglob("*") if f.is_file()):
            rel = child.relative_to(p).as_posix()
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
) -> str:
    """Hash scientific inputs into a deterministic 64-char SHA-256 semantic cache key (C4)."""
    libs = {
        pkg: ver
        for pkg in _STEP_CRITICAL_LIBS.get(step_name, ())
        if (ver := _major_minor(pkg)) is not None
    }
    payload: dict[str, Any] = {
        "schema": "semantic_cache_v1",
        "step_name": step_name,
        "step_version": step_version,
        "with": _strip_operational(with_config),
        "inputs": input_digests,
        "random_state": int(random_state),
        "libs": libs,
        "redact_samples": bool(redact_samples),
    }
    if device_sensitive:
        payload["device_class"] = device_class
    raw = json.dumps(payload, sort_keys=True, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()


def _rewrite_paths(value: Any, old_root: Path, new_root: Path) -> Any:
    if isinstance(value, str):
        try:
            rel = Path(value).resolve().relative_to(old_root.resolve())
            return str((new_root / rel).resolve())
        except ValueError:
            return value
    if isinstance(value, list):
        return [_rewrite_paths(v, old_root, new_root) for v in value]
    if isinstance(value, dict):
        return {k: _rewrite_paths(v, old_root, new_root) for k, v in value.items()}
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

    def store(
        self,
        cache_key: str,
        *,
        step: str,
        job_dir: Path,
        outputs: dict[str, Any],
        metrics: dict[str, Any] | None = None,
        leaderboard_rows: list[dict[str, Any]] | None = None,
    ) -> Path:
        """Persist job outputs into ``.cache/jobs/<cache_key>/`` with SHA-256 verification."""
        ed = self.entry_dir(cache_key)
        art_root = ed / "artifacts"
        art_root.mkdir(parents=True, exist_ok=True)
        resolved_job = job_dir.resolve()

        paths: list[Path] = []
        _collect_paths(outputs, paths)
        for meta_name in ("settings.yml", "job_manifest.json"):
            mp = resolved_job / meta_name
            if mp.is_file():
                paths.append(mp)

        artifact_hashes: dict[str, str] = {}
        seen: set[str] = set()
        for src in paths:
            try:
                rel = src.resolve().relative_to(resolved_job).as_posix()
            except ValueError:
                continue
            if rel in seen:
                continue
            seen.add(rel)
            dst = art_root / rel
            link_or_copy(src, dst)
            artifact_hashes[rel] = sha256_path(dst)

        rel_outputs = _rewrite_paths(outputs, resolved_job, Path("."))
        entry_payload = {
            "schema_version": "1.0",
            "cache_key": cache_key,
            "step": step,
            "stored_at": datetime.now(UTC).isoformat(),
            "outputs_rel": rel_outputs,
            "metrics": dict(metrics or {}),
            "leaderboard_rows": list(leaderboard_rows or []),
            "artifact_hashes": artifact_hashes,
        }
        entry_file = ed / "cache_entry.json"
        tmp = ed / f".cache_entry.{os.getpid()}.tmp"
        tmp.write_text(json.dumps(entry_payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        os.replace(tmp, entry_file)
        return entry_file

    def materialize(
        self,
        cache_key: str,
        target_job_dir: Path,
    ) -> tuple[dict[str, Any], dict[str, Any], list[dict[str, Any]]]:
        """Materialize a verified cache entry into ``target_job_dir`` via hardlink-or-copy."""
        entry = self.lookup(cache_key)
        if entry is None:
            raise KeyError(f"Cache entry '{cache_key}' is missing or corrupted.")
        art_root = self.entry_dir(cache_key) / "artifacts"
        target_dir = target_job_dir.resolve()
        target_dir.mkdir(parents=True, exist_ok=True)
        for rel in (entry.get("artifact_hashes") or {}):
            link_or_copy(art_root / rel, target_dir / rel)
        outputs = _rewrite_paths(entry.get("outputs_rel") or {}, Path("."), target_dir)
        return outputs, dict(entry.get("metrics") or {}), list(entry.get("leaderboard_rows") or [])
