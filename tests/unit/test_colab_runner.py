import json
import os
import subprocess
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import pandas as pd
import yaml
from click.testing import CliRunner
from pydantic import ValidationError

from yamelias.cli.main import cli
from yamelias.colab.runner import ColabStepRunner
from yamelias.core.config import ColabConfig
from yamelias.core.errors import StepExecutionError


class TestColabRunner(unittest.TestCase):
    def test_colab_config_blocks_credentials_in_url_and_unsafe_git_refs(self):
        with self.assertRaises(ValidationError):
            ColabConfig(repo_url="https://ghp_secret@github.com/slypidev/yamelias.git")
        with self.assertRaises(ValidationError):
            ColabConfig(repo_url="http://github.com/slypidev/yamelias.git")
        with self.assertRaises(ValidationError):
            ColabConfig(branch="--upload-pack=evil")
        with self.assertRaises(ValidationError):
            ColabConfig(branch="main;rm -rf /")
        with self.assertRaises(ValidationError):
            ColabConfig(extras=["optuna;evil"])

    def test_pack_step_bundle_redacts_secrets_and_generates_clean_nbformat_v4(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            cfg_path = root / "pipeline.yml"
            cfg_path.write_text(
                yaml.safe_dump(
                    {
                        "runtime": {"n_jobs": 2, "random_state": 42},
                        "storage": {
                            "backend": "mysql",
                            "host": "db.internal",
                            "user": "yamelias_user",
                            "password": "${YAMELIAS_TEST_SECRET_PW}",
                            "name": "yamelias",
                        },
                        "colab": {
                            "repo_url": "https://github.com/slypidev/yamelias.git",
                            "branch": "main",
                            "accelerator": "gpu",
                            "extras": ["optuna", "embeddings"],
                            "token_secret_name": "YAMELIAS_GH_TOKEN",
                        },
                        "classification": {"enabled": True},
                    }
                ),
                encoding="utf-8",
            )
            snapshot_df = pd.DataFrame(
                {"title": ["t1"], "content": ["clinical trial data"], "label": ["real"]}
            )

            with patch.dict(os.environ, {"YAMELIAS_TEST_SECRET_PW": "SUPER_SECRET_PASSWORD_123"}):
                runner = ColabStepRunner()
                bundle = runner.pack_step_bundle(
                    cfg_path,
                    stage="classification",
                    output_dir=root / "bundle",
                    snapshot_df=snapshot_df,
                )

            # Secret password must NEVER appear anywhere in bundled files
            for p in (bundle.config_path, bundle.notebook_path, bundle.manifest_path):
                content = p.read_text(encoding="utf-8")
                self.assertNotIn("SUPER_SECRET_PASSWORD_123", content)

            self.assertIsNotNone(bundle.snapshot_path)
            assert bundle.snapshot_path is not None
            self.assertTrue(bundle.snapshot_path.is_file())

            # Notebook must be valid nbformat 4 with cleared outputs and ephemeral GIT_ASKPASS
            nb = json.loads(bundle.notebook_path.read_text(encoding="utf-8"))
            self.assertEqual(nb["nbformat"], 4)
            self.assertEqual(nb["metadata"].get("accelerator"), "GPU")
            code_cells = [c for c in nb["cells"] if c["cell_type"] == "code"]
            self.assertGreaterEqual(len(code_cells), 3)
            for cell in code_cells:
                self.assertEqual(cell["outputs"], [])
                self.assertIsNone(cell["execution_count"])
            joined_src = "\n".join("".join(c["source"]) for c in code_cells)
            self.assertIn("GIT_ASKPASS", joined_src)
            self.assertNotIn(".git-credentials", joined_src)

    def test_run_via_cli_uses_command_prefix_and_handles_missing_or_failed_cli(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            cfg_path = root / "pipeline.yml"
            cfg_path.write_text(
                yaml.safe_dump({"storage": {"backend": "sqlite", "path": str(root / "c.db")}}),
                encoding="utf-8",
            )
            colab_cfg = ColabConfig(
                accelerator="gpu",
                command_prefix=["wsl", "-d", "Ubuntu", "--"],
            )
            runner = ColabStepRunner(colab_cfg)
            bundle = runner.pack_step_bundle(cfg_path, stage="classification", output_dir=root / "bundle")

            seen_cmds: list[list[str]] = []

            def fake_subproc(cmd, **kwargs):
                seen_cmds.append(list(cmd))
                return subprocess.CompletedProcess(cmd, 0, stdout="ok", stderr="")

            res = runner.run_via_cli(bundle, subprocess_runner=fake_subproc)
            self.assertEqual(res.exit_code, 0)
            self.assertEqual(len(seen_cmds), 2)
            self.assertEqual(seen_cmds[0][:5], ["wsl", "-d", "Ubuntu", "--", "colab"])
            self.assertIn("--only", seen_cmds[1])
            self.assertIn("classification", seen_cmds[1])

            # Non-zero exit raises structured YAM-RUN-009
            def failing_subproc(cmd, **kwargs):
                return subprocess.CompletedProcess(cmd, 2, stdout="", stderr="auth expired")

            with self.assertRaises(StepExecutionError) as err_ctx:
                runner.run_via_cli(bundle, subprocess_runner=failing_subproc)
            self.assertEqual(err_ctx.exception.code, "YAM-RUN-009")

            # Missing binary raises YAM-RUN-009 when not dry-run
            runner_no_prefix = ColabStepRunner(ColabConfig())
            with patch("yamelias.colab.runner.shutil.which", return_value=None):
                with self.assertRaises(StepExecutionError) as miss_ctx:
                    runner_no_prefix.run_via_cli(bundle)
                self.assertEqual(miss_ctx.exception.code, "YAM-RUN-009")

    def test_colab_cli_pack_and_dry_run_commands(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            cfg_path = root / "pipeline.yml"
            cfg_path.write_text(
                yaml.safe_dump({"storage": {"backend": "sqlite", "path": str(root / "c.db")}}),
                encoding="utf-8",
            )
            cli_runner = CliRunner()
            pack_res = cli_runner.invoke(
                cli,
                ["colab", "pack", str(cfg_path), "--stage", "topic_modeling", "--output-dir", str(root / "b1")],
            )
            self.assertEqual(pack_res.exit_code, 0, pack_res.output)
            self.assertTrue((root / "b1" / "run_topic_modeling_colab.ipynb").is_file())

            dry_res = cli_runner.invoke(
                cli,
                ["colab", "run", str(cfg_path), "--stage", "classification", "--output-dir", str(root / "b2"), "--dry-run"],
            )
            self.assertEqual(dry_res.exit_code, 0, dry_res.output)
            self.assertIn("DRY-RUN:", dry_res.output)


if __name__ == "__main__":
    unittest.main()
