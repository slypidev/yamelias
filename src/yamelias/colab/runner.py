"""Private Google Colab step bundler, nbformat v4 notebook generator, and CLI runner."""

from __future__ import annotations

import json
import shutil
import subprocess
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Literal

import pandas as pd
import yaml

from yamelias.core.config import ColabConfig, PipelineConfig, load_and_validate_config, redact_config
from yamelias.core.errors import StepExecutionError
from yamelias.core.manifest import sha256_file
from yamelias.core.storage import StorageAdapter

StageName = Literal["preprocessing", "topic_modeling", "classification"]
SubprocessRunner = Callable[..., subprocess.CompletedProcess[str]]


@dataclass(frozen=True)
class ColabBundle:
    bundle_dir: Path
    stage: StageName
    config_path: Path
    notebook_path: Path
    manifest_path: Path
    snapshot_path: Path | None = None
    files_sha256: dict[str, str] = field(default_factory=dict)


@dataclass(frozen=True)
class ColabRunResult:
    stage: StageName
    bundle_dir: Path
    exit_code: int
    stdout: str
    stderr: str
    commands: list[list[str]] = field(default_factory=list)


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


def generate_colab_notebook(
    *,
    stage: StageName,
    colab_config: ColabConfig,
    bundled_config_name: str = "bundle_config.yml",
    snapshot_name: str | None = "corpus_snapshot.parquet",
) -> dict[str, Any]:
    """Generate a clean, output-cleared nbformat v4.5 notebook for private Colab execution.

    Security invariants:
    - Never embeds credentials or GitHub PATs in notebook source or URLs.
    - Reads fine-grained read-only PAT at runtime from Colab Secrets or ``getpass`` and passes it
      via an ephemeral ``GIT_ASKPASS`` script deleted immediately after ``git clone``.
    - Clears all cell outputs so notebooks saved to Google Drive cannot leak sensitive data.
    """
    extras_suffix = f"[{','.join(colab_config.extras)}]" if colab_config.extras else ""
    install_target = f".{extras_suffix}"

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
        "                ['git', 'clone', '--depth', '1', '--branch', BRANCH, REPO_URL, str(REPO_DIR)],",
        "                env=env,",
        "                check=True,",
        "            )",
        "        finally:",
        "            env.pop('YAMELIAS_GIT_PAT', None)",
        "            del token",
        "",
        f"subprocess.run(['pip', 'install', '-q', '-e', {install_target!r}], cwd=str(REPO_DIR), check=True)",
    ]

    run_lines = [
        "import subprocess",
        "from pathlib import Path",
        "",
        f"BUNDLE_CONFIG = Path('/content') / {bundled_config_name!r}",
        "if not BUNDLE_CONFIG.exists():",
        f"    raise FileNotFoundError(f'Upload {bundled_config_name} (and snapshot if required) to /content first.')",
        "",
        f"subprocess.run(['yamelias', 'run', str(BUNDLE_CONFIG), '--only', {stage!r}], check=True)",
    ]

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

    intro_lines = [
        f"# yamelias — Private Colab Runner (`{stage}`)",
        "",
        "- Store a **fine-grained read-only** GitHub PAT in Colab Secrets under "
        f"`{colab_config.token_secret_name}` (or enter it interactively when prompted).",
        f"- Upload `{bundled_config_name}`"
        + (f" and `{snapshot_name}`" if snapshot_name else "")
        + " into `/content` (or connect via `colab-mcp`).",
        "- Clear cell outputs before saving this notebook to Google Drive.",
    ]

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
        "cells": [
            _md_cell(intro_lines),
            _code_cell(clone_lines),
            _code_cell(run_lines),
            _code_cell(pack_outputs_lines),
        ],
    }


class ColabStepRunner:
    """Pack and execute a single yamelias pipeline stage on private Google Colab."""

    def __init__(self, colab_config: ColabConfig | None = None) -> None:
        self.colab_config = colab_config or ColabConfig()

    def pack_step_bundle(
        self,
        config_path: str | Path,
        *,
        stage: StageName,
        output_dir: str | Path,
        snapshot_df: pd.DataFrame | None = None,
    ) -> ColabBundle:
        """Create a redacted step bundle + nbformat v4 notebook ready for Colab / colab-mcp."""
        cfg: PipelineConfig = load_and_validate_config(config_path, check_files=False)
        colab_cfg = cfg.colab if self.colab_config is None else self.colab_config
        # Honor config_path's colab section unless runner was initialized with a custom ColabConfig
        if colab_cfg == ColabConfig() and cfg.colab != ColabConfig():
            colab_cfg = cfg.colab

        bundle_dir = Path(output_dir).resolve()
        bundle_dir.mkdir(parents=True, exist_ok=True)

        snapshot_path: Path | None = None
        if snapshot_df is not None:
            snapshot_path = bundle_dir / "corpus_snapshot.parquet"
            snapshot_df.to_parquet(snapshot_path, index=False)
        elif stage != "preprocessing":
            try:
                adapter = StorageAdapter(cfg.storage)
                existing_df = adapter.read()
                snapshot_path = bundle_dir / "corpus_snapshot.parquet"
                existing_df.to_parquet(snapshot_path, index=False)
            except Exception:
                snapshot_path = None

        redacted = redact_config(cfg)
        redacted["storage"] = {
            "backend": "parquet",
            "path": "/content/corpus_snapshot.parquet",
            "write_mode": "replace",
        }
        redacted["runtime"]["experiments_dir"] = "/content/experiments"

        bundled_cfg_path = bundle_dir / "bundle_config.yml"
        bundled_cfg_path.write_text(
            yaml.safe_dump(redacted, sort_keys=False, allow_unicode=True),
            encoding="utf-8",
        )

        notebook_dict = generate_colab_notebook(
            stage=stage,
            colab_config=colab_cfg,
            bundled_config_name=bundled_cfg_path.name,
            snapshot_name=snapshot_path.name if snapshot_path is not None else None,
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
        if snapshot_path is not None:
            files_sha[snapshot_path.name] = sha256_file(snapshot_path)

        manifest_path = bundle_dir / "bundle_manifest.json"
        manifest_path.write_text(
            json.dumps(
                {
                    "stage": stage,
                    "accelerator": colab_cfg.accelerator,
                    "repo_url": colab_cfg.repo_url,
                    "branch": colab_cfg.branch,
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
            files_sha256=files_sha,
        )

    def run_via_cli(
        self,
        bundle: ColabBundle,
        *,
        colab_binary: str = "colab",
        subprocess_runner: SubprocessRunner | None = None,
        dry_run: bool = False,
    ) -> ColabRunResult:
        """Execute a packed step bundle via ``google-colab-cli`` (optional prefix e.g. WSL)."""
        prefix = list(self.colab_config.command_prefix)
        provision_cmd = [*prefix, colab_binary, "new", "--accelerator", self.colab_config.accelerator]
        exec_cmd = [
            *prefix,
            colab_binary,
            "exec",
            "--",
            "yamelias",
            "run",
            bundle.config_path.name,
            "--only",
            bundle.stage,
        ]
        commands = [provision_cmd, exec_cmd]

        if dry_run:
            return ColabRunResult(
                stage=bundle.stage,
                bundle_dir=bundle.bundle_dir,
                exit_code=0,
                stdout="",
                stderr="",
                commands=commands,
            )

        runner = subprocess_runner
        if runner is None:
            probe_bin = prefix[0] if prefix else colab_binary
            if shutil.which(probe_bin) is None:
                raise StepExecutionError(
                    code="YAM-RUN-009",
                    origin="colab.run_via_cli",
                    cause=f"Required Colab CLI executable '{probe_bin}' was not found on PATH.",
                    hint=(
                        "Install google-colab-cli on Linux/macOS/WSL, set colab.command_prefix "
                        "(e.g. ['wsl', '-d', 'Ubuntu', '--']) on Windows, or run the generated "
                        f"notebook '{bundle.notebook_path.name}' directly via colab-mcp."
                    ),
                )
            runner = subprocess.run

        stdout_parts: list[str] = []
        stderr_parts: list[str] = []
        for cmd in commands:
            completed = runner(
                cmd,
                cwd=str(bundle.bundle_dir),
                capture_output=True,
                text=True,
                check=False,
            )
            if completed.stdout:
                stdout_parts.append(completed.stdout)
            if completed.stderr:
                stderr_parts.append(completed.stderr)
            if completed.returncode != 0:
                raise StepExecutionError(
                    code="YAM-RUN-009",
                    origin="colab.run_via_cli",
                    cause=f"Colab CLI command failed with exit code {completed.returncode}: {' '.join(cmd)}",
                    hint=completed.stderr.strip() or "Verify Colab CLI OAuth authentication via 'colab sessions'.",
                )

        return ColabRunResult(
            stage=bundle.stage,
            bundle_dir=bundle.bundle_dir,
            exit_code=0,
            stdout="\n".join(stdout_parts),
            stderr="\n".join(stderr_parts),
            commands=commands,
        )
