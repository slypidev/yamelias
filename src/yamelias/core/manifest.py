"""Run reproducibility manifests and deterministic SHA-256 hashing."""

from __future__ import annotations

import hashlib
import json
import platform
import subprocess
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pandas as pd

from yamelias import __version__
from yamelias.core.config import PipelineConfig, redact_config


def sha256_file(path: str | Path) -> str:
    """Compute SHA-256 hex digest of a file in fixed-size chunks."""
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(65536), b""):
            digest.update(chunk)
    return digest.hexdigest()


def sha256_dataframe(df: pd.DataFrame) -> str:
    """Compute a deterministic SHA-256 hex digest for a DataFrame's contents."""
    ordered = df.reindex(sorted(df.columns), axis=1)
    row_hashes = pd.util.hash_pandas_object(ordered, index=False).to_numpy()
    digest = hashlib.sha256()
    digest.update(",".join(map(str, ordered.columns)).encode("utf-8"))
    digest.update(row_hashes.tobytes())
    return digest.hexdigest()


def _best_effort_git_sha() -> str | None:
    try:
        out = subprocess.check_output(
            ["git", "rev-parse", "HEAD"],
            stderr=subprocess.DEVNULL,
            text=True,
        ).strip()
        return out or None
    except Exception:
        return None


def write_manifest(
    run_dir: str | Path,
    *,
    config: PipelineConfig,
    input_hash: str | None = None,
    artifacts: dict[str, str] | None = None,
    plugins: dict[str, str] | None = None,
    model_metadata: dict[str, Any] | None = None,
    extra: dict[str, Any] | None = None,
) -> Path:
    """Write a redacted reproducibility manifest.json inside ``run_dir``."""
    target_dir = Path(run_dir)
    target_dir.mkdir(parents=True, exist_ok=True)
    payload: dict[str, Any] = {
        "yamelias_version": __version__,
        "python_version": platform.python_version(),
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "git_sha": _best_effort_git_sha(),
        "random_state": config.runtime.random_state,
        "input_hash": input_hash,
        "config": redact_config(config),
        "artifacts": artifacts or {},
        "plugins": plugins or {},
    }
    if model_metadata:
        payload["model_metadata"] = model_metadata
    if extra:
        payload["extra"] = extra
    manifest_path = target_dir / "manifest.json"
    manifest_path.write_text(json.dumps(payload, indent=2, sort_keys=True), encoding="utf-8")
    return manifest_path
