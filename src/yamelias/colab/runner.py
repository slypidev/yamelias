"""Private Google Colab step bundler and nbformat v4.5 notebook generator (for colab-mcp / Colab UI)."""

from __future__ import annotations

import json
import shutil
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal

import pandas as pd
import yaml

from yamelias.core.config import (
    ColabConfig,
    PipelineConfig,
    check_llm_data_file,
    load_and_validate_config,
    redact_config,
)
from yamelias.core.errors import StepExecutionError
from yamelias.core.manifest import sha256_file
from yamelias.core.registry import BUILTIN_STEPS
from yamelias.core.storage import StorageAdapter

StageName = Literal["preprocessing", "topic_modeling", "classification", "llm", "deep_learning", "rag"]


@dataclass(frozen=True)
class ColabBundle:
    bundle_dir: Path
    stage: StageName
    config_path: Path
    notebook_path: Path
    manifest_path: Path
    snapshot_path: Path | None = None
    data_path: Path | None = None  # the file of llm.data
    files_sha256: dict[str, str] = field(default_factory=dict)


def _code_cell(lines: list[str]) -> dict[str, Any]:
    return {
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": [line if line.endswith("\n") else f"{line}\n" for line in lines],
    }


def _md_cell(lines: list[str]) -> dict[str, Any]:
    return {
        "cell_type": "markdown",
        "metadata": {},
        "source": [line if line.endswith("\n") else f"{line}\n" for line in lines],
    }


_STAGE_REQUIRED_EXTRAS: dict[StageName, list[str]] = {
    name: list(spec.extras)
    for name, spec in BUILTIN_STEPS.items()
    if spec.supports_colab
}  # type: ignore[misc]


def generate_colab_notebook(
    *,
    stage: StageName,
    colab_config: ColabConfig,
    bundled_config_name: str = "bundle_config.yml",
    snapshot_name: str | None = "corpus_snapshot.parquet",
) -> dict[str, Any]:
    """Generate a clean, output-cleared nbformat v4.5 notebook for private Colab / colab-mcp execution.

    Security invariants:
    - Never embeds credentials or GitHub PATs in notebook source or URLs.
    - Reads a fine-grained read-only PAT at runtime from Colab Secrets or ``getpass`` and passes it
      via an ephemeral ``GIT_ASKPASS`` script with ``-c credential.helper=`` disabled, deleting the
      temp directory immediately after ``git clone``.
    - Clears all cell outputs so notebooks saved to Google Drive cannot leak sensitive data.
    """
    extras = list(colab_config.extras)
    for req_extra in _STAGE_REQUIRED_EXTRAS.get(stage, []):
        if req_extra not in extras:
            extras.append(req_extra)
    extras_suffix = f"[{','.join(extras)}]" if extras else ""
    install_target = f".{extras_suffix}"
    drive_base = f"/content/drive/{colab_config.drive_root}" if colab_config.drive_root else None

    cells: list[dict[str, Any]] = []

    intro_lines = [
        f"# yamelias — Private Colab Runner (`{stage}`)",
        "",
        "- Store a **fine-grained read-only** GitHub PAT in Colab Secrets under "
        f"`{colab_config.token_secret_name}` (or enter it interactively when prompted).",
        (
            f"- Upload `{bundled_config_name}`"
            + (f" and `{snapshot_name}`" if snapshot_name else "")
            + f" into `{drive_base}/bundles/{stage}/` (or `/content`, which the run cell syncs into Drive automatically)."
            if drive_base
            else (
                f"- Upload `{bundled_config_name}`"
                + (f" and `{snapshot_name}`" if snapshot_name else "")
                + " into `/content` (or run via your connected `colab-mcp` browser session)."
            )
        ),
        *(
            [
                f"- Models, manifests, wordclouds, and reports persist directly to Google Drive at "
                f"`{drive_base}/experiments` (zero local disk usage)."
            ]
            if drive_base
            else []
        ),
        "- Clear cell outputs before saving this notebook to Google Drive.",
    ]
    cells.append(_md_cell(intro_lines))

    if drive_base:
        drive_lines = [
            "from pathlib import Path",
            "from google.colab import drive",
            "",
            "drive.mount('/content/drive')",
            f"DRIVE_BASE = Path({drive_base!r})",
            f"BUNDLE_DIR = DRIVE_BASE / 'bundles' / {stage!r}",
            "EXP_DIR = DRIVE_BASE / 'experiments'",
            "BUNDLE_DIR.mkdir(parents=True, exist_ok=True)",
            "EXP_DIR.mkdir(parents=True, exist_ok=True)",
            "print(f'Google Drive mounted. Models & reports will save to: {EXP_DIR}')",
        ]
        cells.append(_code_cell(drive_lines))

    clone_lines = [
        "import getpass, os, stat, subprocess, tempfile",
        "from pathlib import Path",
        "",
        f"REPO_URL = {colab_config.repo_url!r}",
        f"BRANCH = {colab_config.branch!r}",
        f"SECRET_NAME = {colab_config.token_secret_name!r}",
        "REPO_DIR = Path('/content/yamelias')",
        "",
        "def _get_pat() -> str:",
        "    try:",
        "        from google.colab import userdata",
        "        tok = userdata.get(SECRET_NAME)",
        "        if tok:",
        "            return str(tok).strip()",
        "    except Exception:",
        "        pass",
        "    return getpass.getpass(f'Enter fine-grained read-only PAT ({SECRET_NAME}): ').strip()",
        "",
        "if not REPO_DIR.exists():",
        "    token = _get_pat()",
        "    with tempfile.TemporaryDirectory() as tmpdir:",
        "        askpass = Path(tmpdir) / 'askpass.sh'",
        "        askpass.write_text('#!/bin/sh\\nprintf \"%s\\n\" \"$YAMELIAS_GIT_PAT\"\\n', encoding='utf-8')",
        "        os.chmod(askpass, stat.S_IRWXU)",
        "        env = dict(os.environ)",
        "        env['GIT_ASKPASS'] = str(askpass)",
        "        env['GIT_TERMINAL_PROMPT'] = '0'",
        "        env['YAMELIAS_GIT_PAT'] = token",
        "        try:",
        "            subprocess.run(",
        "                ['git', '-c', 'credential.helper=', 'clone', '--depth', '1', '--branch', BRANCH, REPO_URL, str(REPO_DIR)],",
        "                env=env,",
        "                check=True,",
        "            )",
        "        finally:",
        "            env.pop('YAMELIAS_GIT_PAT', None)",
        "            del token",
        "",
        f"subprocess.run(['pip', 'install', '-q', '-e', {install_target!r}], cwd=str(REPO_DIR), check=True)",
    ]
    cells.append(_code_cell(clone_lines))

    hf_export_lines = [
        "run_env = dict(os.environ)",
        "try:",
        "    from google.colab import userdata",
        "    hf_tok = userdata.get('HF_TOKEN')",
        "    if hf_tok:",
        "        run_env['HF_TOKEN'] = str(hf_tok).strip()",
        "except Exception:",
        "    pass",
    ]

    if drive_base:
        run_lines = [
            "import os, shutil, subprocess",
            "from pathlib import Path",
            "",
            f"BUNDLE_DIR = Path({drive_base!r}) / 'bundles' / {stage!r}",
            "BUNDLE_DIR.mkdir(parents=True, exist_ok=True)",
            f"DRIVE_CONFIG = BUNDLE_DIR / {bundled_config_name!r}",
            f"LOCAL_CONFIG = Path('/content') / {bundled_config_name!r}",
            "if not DRIVE_CONFIG.exists() and LOCAL_CONFIG.exists():",
            "    shutil.copy2(LOCAL_CONFIG, DRIVE_CONFIG)",
            *(
                [
                    f"DRIVE_SNAP = BUNDLE_DIR / {snapshot_name!r}",
                    f"LOCAL_SNAP = Path('/content') / {snapshot_name!r}",
                    "if not DRIVE_SNAP.exists() and LOCAL_SNAP.exists():",
                    "    shutil.copy2(LOCAL_SNAP, DRIVE_SNAP)",
                ]
                if snapshot_name
                else []
            ),
            "if not DRIVE_CONFIG.exists():",
            f"    raise FileNotFoundError(f'Upload {bundled_config_name} (and snapshot) to {{BUNDLE_DIR}} or /content first.')",
            *(
                [
                    "if not DRIVE_SNAP.exists():",
                    f"    raise FileNotFoundError(f'Upload {snapshot_name} to {{BUNDLE_DIR}} or /content first.')",
                ]
                if snapshot_name
                else []
            ),
            "",
            *hf_export_lines,
            "try:",
            f"    subprocess.run(['yamelias', 'run', str(DRIVE_CONFIG), '--only', {stage!r}], env=run_env, check=True)",
            "finally:",
            "    run_env.pop('HF_TOKEN', None)",
        ]
        cells.append(_code_cell(run_lines))
        cells.append(
            _code_cell(
                [
                    "from pathlib import Path",
                    "",
                    f"EXP_DIR = Path({drive_base!r}) / 'experiments'",
                    "runs = sorted(p.name for p in EXP_DIR.glob('run_*') if p.is_dir())",
                    "print(f'Persisted {len(runs)} run(s) on Google Drive under {EXP_DIR}:', runs[-5:])",
                ]
            )
        )
    else:
        run_lines = [
            "import os, subprocess",
            "from pathlib import Path",
            "",
            f"BUNDLE_CONFIG = Path('/content') / {bundled_config_name!r}",
            f"if missing := [n for n in {[n for n in (bundled_config_name, snapshot_name) if n]!r} if not (Path('/content') / n).exists()]:",
            "    raise FileNotFoundError(f'Upload {missing} to /content first.')",
            "",
            *hf_export_lines,
            "try:",
            f"    subprocess.run(['yamelias', 'run', str(BUNDLE_CONFIG), '--only', {stage!r}], env=run_env, check=True)",
            "finally:",
            "    run_env.pop('HF_TOKEN', None)",
        ]
        cells.append(_code_cell(run_lines))
        pack_outputs_lines = [
            "import zipfile",
            "from pathlib import Path",
            "",
            f"OUT_ZIP = Path('/content') / 'yamelias_{stage}_outputs.zip'",
            "EXP_DIR = Path('/content/experiments')",
            "with zipfile.ZipFile(OUT_ZIP, 'w', compression=zipfile.ZIP_DEFLATED) as zf:",
            "    for item in EXP_DIR.rglob('*'):",
            "        if item.is_file() and item.name != '.env' and not item.name.endswith('.key'):",
            "            zf.write(item, item.relative_to(EXP_DIR.parent))",
            "print(f'Packed outputs to {OUT_ZIP}')",
        ]
        cells.append(_code_cell(pack_outputs_lines))

    metadata: dict[str, Any] = {
        "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
        "language_info": {"name": "python"},
    }
    if colab_config.accelerator == "gpu":
        metadata["accelerator"] = "GPU"
    elif colab_config.accelerator == "tpu":
        metadata["accelerator"] = "TPU"

    return {
        "nbformat": 4,
        "nbformat_minor": 5,
        "metadata": metadata,
        "cells": cells,
    }


def _with_stage_extras(colab_config: ColabConfig, cfg: PipelineConfig, stage: StageName) -> ColabConfig:
    """Add what the settings of a stage need besides the extras of the stage."""
    embeds = stage == "deep_learning" and cfg.deep_learning.representation == "sentence_transformer"
    if not embeds or "embeddings" in colab_config.extras:
        return colab_config
    return colab_config.model_copy(update={"extras": [*colab_config.extras, "embeddings"]})


def _bundle_llm_data(cfg: PipelineConfig, bundle_dir: Path) -> Path | None:
    """Copy the file of ``llm.data`` into the bundle, if there is one."""
    if cfg.llm.data is None:
        return None
    check_llm_data_file(cfg.llm)
    source = Path(cfg.llm.data.file)
    target = bundle_dir / f"llm_data{source.suffix.lower()}"
    if source.resolve() != target.resolve():
        shutil.copyfile(source, target)
    return target


def _bundle_snapshot(
    cfg: PipelineConfig, stage: StageName, bundle_dir: Path, snapshot_df: pd.DataFrame | None
) -> Path | None:
    """Write the corpus into the bundle: ``snapshot_df``, or the one in the configured storage."""
    if snapshot_df is None:
        if stage == "preprocessing":
            return None
        try:
            snapshot_df = StorageAdapter(cfg.storage).read()
        except Exception as exc:
            raise StepExecutionError(
                code="YAM-RUN-009",
                origin=f"colab.pack.{stage}",
                cause=f"Could not read corpus snapshot from configured storage for stage '{stage}': {exc}",
                hint="Run preprocessing locally first (or pass snapshot_df) so the Colab bundle includes corpus_snapshot.parquet.",
            ) from exc
    snapshot_path = bundle_dir / "corpus_snapshot.parquet"
    snapshot_df.to_parquet(snapshot_path, index=False)
    return snapshot_path


class ColabStepRunner:
    """Pack a single yamelias pipeline stage into a secure, runnable private Colab notebook bundle."""

    def __init__(self, colab_config: ColabConfig | None = None) -> None:
        self._explicit_colab_config = colab_config

    def resolve_config(self, cfg: PipelineConfig) -> ColabConfig:
        """Return explicit runner ColabConfig if provided, otherwise the pipeline YAML's colab section."""
        return self._explicit_colab_config if self._explicit_colab_config is not None else cfg.colab

    def pack_step_bundle(
        self,
        config_path: str | Path,
        *,
        stage: StageName,
        output_dir: str | Path,
        snapshot_df: pd.DataFrame | None = None,
    ) -> ColabBundle:
        """Create a redacted step bundle + nbformat v4.5 notebook ready for Colab / colab-mcp.

        With ``llm.data``, the LLM stage does not read the corpus: its file is bundled instead of a snapshot.
        """
        cfg: PipelineConfig = load_and_validate_config(config_path, check_files=False)
        colab_cfg = _with_stage_extras(self.resolve_config(cfg), cfg, stage)

        bundle_dir = Path(output_dir).resolve()
        bundle_dir.mkdir(parents=True, exist_ok=True)

        data_path = _bundle_llm_data(cfg, bundle_dir) if stage == "llm" else None
        snapshot_path = _bundle_snapshot(cfg, stage, bundle_dir, snapshot_df) if data_path is None else None
        input_path = data_path or snapshot_path

        drive_base = f"/content/drive/{colab_cfg.drive_root}" if colab_cfg.drive_root else None
        remote_dir = f"{drive_base}/bundles/{stage}" if drive_base else "/content"
        redacted = redact_config(cfg)
        redacted["storage"] = {
            "backend": "parquet",
            "path": f"{remote_dir}/corpus_snapshot.parquet",
            "write_mode": "replace",
        }
        if data_path is not None:
            redacted["llm"]["data"]["file"] = f"{remote_dir}/{data_path.name}"
        redacted["runtime"]["experiments_dir"] = (
            f"{drive_base}/experiments" if drive_base else "/content/experiments"
        )

        bundled_cfg_path = bundle_dir / "bundle_config.yml"
        bundled_cfg_path.write_text(
            yaml.safe_dump(redacted, sort_keys=False, allow_unicode=True),
            encoding="utf-8",
        )

        notebook_dict = generate_colab_notebook(
            stage=stage,
            colab_config=colab_cfg,
            bundled_config_name=bundled_cfg_path.name,
            snapshot_name=input_path.name if input_path is not None else None,
        )
        notebook_path = bundle_dir / f"run_{stage}_colab.ipynb"
        notebook_path.write_text(
            json.dumps(notebook_dict, indent=2, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )

        files_sha: dict[str, str] = {
            bundled_cfg_path.name: sha256_file(bundled_cfg_path),
            notebook_path.name: sha256_file(notebook_path),
        }
        if input_path is not None:
            files_sha[input_path.name] = sha256_file(input_path)

        manifest_path = bundle_dir / "bundle_manifest.json"
        manifest_path.write_text(
            json.dumps(
                {
                    "stage": stage,
                    "accelerator": colab_cfg.accelerator,
                    "repo_url": colab_cfg.repo_url,
                    "branch": colab_cfg.branch,
                    "drive_root": colab_cfg.drive_root,
                    "files_sha256": files_sha,
                },
                indent=2,
            )
            + "\n",
            encoding="utf-8",
        )

        return ColabBundle(
            bundle_dir=bundle_dir,
            stage=stage,
            config_path=bundled_cfg_path,
            notebook_path=notebook_path,
            manifest_path=manifest_path,
            snapshot_path=snapshot_path,
            data_path=data_path,
            files_sha256=files_sha,
        )
