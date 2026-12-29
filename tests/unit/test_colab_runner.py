import json
import os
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
from yamelias.core.config import ColabConfig, StorageConfig
from yamelias.core.errors import StepExecutionError
from yamelias.core.storage import StorageAdapter


class TestColabRunner(unittest.TestCase):
    def test_colab_config_blocks_credentials_in_url_and_unsafe_git_refs(self):
        with self.assertRaises(ValidationError):
            ColabConfig(repo_url="https://ghp_secret@github.com/slypidev/yamelias.git")
        with self.assertRaises(ValidationError):
            ColabConfig(repo_url="http://github.com/slypidev/yamelias.git")
        with self.assertRaises(ValidationError):
            ColabConfig(branch="--upload-pack=evil")
        for token in ("sk-SECRET_VALUE_999", "ghp_SECRETVALUE99999"):
            with self.assertRaises(ValidationError) as caught:
                ColabConfig(token_secret_name=token)
            self.assertNotIn("SECRET", caught.exception.errors()[0]["msg"])
        with self.assertRaises(ValidationError):
            ColabConfig(branch="main;rm -rf /")
        with self.assertRaises(ValidationError):
            ColabConfig(extras=["optuna;evil"])
        with self.assertRaises(ValidationError):
            ColabConfig(drive_root="../escape")
        with self.assertRaises(ValidationError):
            ColabConfig(drive_root="/absolute/path")
        with self.assertRaises(ValidationError):
            ColabConfig(drive_root="not_drive/yamelias")
        valid_drive = ColabConfig(drive_root="MyDrive/yamelias/")
        self.assertEqual(valid_drive.drive_root, "MyDrive/yamelias")
        valid_shared = ColabConfig(drive_root="Shared drives/Research/yamelias/")
        self.assertEqual(valid_shared.drive_root, "Shared drives/Research/yamelias")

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

            # Notebook must be valid nbformat 4 with cleared outputs, ephemeral GIT_ASKPASS, and disabled credential.helper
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
            self.assertIn("credential.helper=", joined_src)
            self.assertNotIn(".git-credentials", joined_src)

    def test_pack_non_preprocessing_fails_loudly_when_storage_missing_and_cli_pack_succeeds_with_corpus(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            db_path = root / "corpus.db"
            cfg_path = root / "pipeline.yml"
            cfg_path.write_text(
                yaml.safe_dump({"storage": {"backend": "sqlite", "path": str(db_path)}}),
                encoding="utf-8",
            )

            # Without a populated storage corpus, packing classification MUST raise YAM-RUN-009
            runner = ColabStepRunner()
            with self.assertRaises(StepExecutionError) as err_ctx:
                runner.pack_step_bundle(cfg_path, stage="classification", output_dir=root / "missing")
            self.assertEqual(err_ctx.exception.code, "YAM-RUN-009")

            # Populate SQLite corpus and verify `yamelias colab pack` creates snapshot + notebook cleanly
            StorageAdapter(StorageConfig(backend="sqlite", path=str(db_path))).write(
                pd.DataFrame(
                    {
                        "title": ["Health"],
                        "content": ["clinical vaccine study data"],
                        "label": ["real"],
                        "hashtags": [""],
                        "mentions": [""],
                    }
                )
            )
            pack_res = CliRunner().invoke(
                cli,
                ["colab", "pack", str(cfg_path), "--stage", "topic_modeling", "--output-dir", str(root / "b1")],
            )
            self.assertEqual(pack_res.exit_code, 0, pack_res.output)
            self.assertTrue((root / "b1" / "run_topic_modeling_colab.ipynb").is_file())
            self.assertTrue((root / "b1" / "corpus_snapshot.parquet").is_file())

    def test_pack_with_drive_root_mounts_drive_and_persists_outputs_remotely(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            cfg_path = root / "pipeline.yml"
            cfg_path.write_text(
                yaml.safe_dump(
                    {
                        "storage": {"backend": "sqlite", "path": str(root / "c.db")},
                        "colab": {
                            "drive_root": "MyDrive/yamelias",
                            "accelerator": "gpu",
                        },
                    }
                ),
                encoding="utf-8",
            )
            snapshot_df = pd.DataFrame(
                {"title": ["t1"], "content": ["clinical study"], "label": ["real"]}
            )
            bundle = ColabStepRunner().pack_step_bundle(
                cfg_path,
                stage="classification",
                output_dir=root / "drive_bundle",
                snapshot_df=snapshot_df,
            )
            bundled_cfg = yaml.safe_load(bundle.config_path.read_text(encoding="utf-8"))
            self.assertEqual(
                bundled_cfg["runtime"]["experiments_dir"],
                "/content/drive/MyDrive/yamelias/experiments",
            )
            self.assertEqual(
                bundled_cfg["storage"]["path"],
                "/content/drive/MyDrive/yamelias/bundles/classification/corpus_snapshot.parquet",
            )
            nb = json.loads(bundle.notebook_path.read_text(encoding="utf-8"))
            md_src = "\n".join(
                "".join(c["source"]) for c in nb["cells"] if c["cell_type"] == "markdown"
            )
            joined_src = "\n".join(
                "".join(c["source"]) for c in nb["cells"] if c["cell_type"] == "code"
            )
            self.assertIn("drive.mount('/content/drive')", joined_src)
            self.assertIn("/content/drive/MyDrive/yamelias", joined_src)
            # Regression: Drive intro cell must keep upload instructions & run cell must sync /content fallback into Drive
            self.assertIn("Upload `bundle_config.yml` and `corpus_snapshot.parquet`", md_src)
            self.assertIn("shutil.copy2(LOCAL_CONFIG, DRIVE_CONFIG)", joined_src)
            self.assertIn("shutil.copy2(LOCAL_SNAP, DRIVE_SNAP)", joined_src)
            self.assertIn("if not DRIVE_SNAP.exists():", joined_src)


if __name__ == "__main__":
    unittest.main()
