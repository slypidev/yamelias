"""Tests for the Step Registry (D1) and top-level CLI --json parity (T0.3)."""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

import pandas as pd
import yaml
from click.testing import CliRunner
from pydantic import BaseModel

from yamelias.cli.main import cli
from yamelias.core.config import PipelineConfig
from yamelias.core.registry import (
    BUILTIN_STEPS,
    STEP_ORDER,
    PortSpec,
    StepDescriptor,
    get_step,
    list_steps,
    register_step,
)


class _DummyConfig(BaseModel):
    threshold: float = 0.5


class TestStepRegistryAndCliJson(unittest.TestCase):
    def test_builtin_steps_cover_all_pipeline_stages_with_ports(self) -> None:
        expected = ("preprocessing", "wordclouds", "topic_modeling", "classification", "llm", "deep_learning", "rag")
        self.assertEqual(STEP_ORDER, expected)
        self.assertEqual(set(BUILTIN_STEPS), set(expected))
        for name in expected:
            spec = get_step(name)
            self.assertEqual(spec.name, name)
            self.assertIn(spec.config_section, PipelineConfig.model_fields)
            self.assertTrue(issubclass(spec.config_model, BaseModel))
            self.assertGreater(len(spec.inputs), 0)
            self.assertGreater(len(spec.outputs), 0)

    def test_custom_step_registers_cleanly_without_runner_edits(self) -> None:
        registry = dict(BUILTIN_STEPS)
        dummy = StepDescriptor(
            name="dummy_eval",
            config_section="dummy_eval",
            config_model=_DummyConfig,
            extras=(),
            inputs=(PortSpec("data", "dataset"),),
            outputs=(PortSpec("metrics", "json"),),
        )
        register_step(dummy, registry=registry)
        self.assertIn("dummy_eval", registry)
        self.assertEqual(get_step("dummy_eval", registry=registry), dummy)
        self.assertEqual(list_steps(registry=registry)[-1].name, "dummy_eval")

    def test_top_level_cli_json_parity_on_success_and_error(self) -> None:
        runner = CliRunner()
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            csv_path = root / "posts.csv"
            pd.DataFrame(
                {
                    "title": [f"Title {i}" for i in range(10)],
                    "content_text": [f"Hospital doctors confirmed vaccine study {i}" for i in range(5)]
                    + [f"Alien moon rocket conspiracy hoax {i}" for i in range(5)],
                    "label": ["real"] * 5 + ["fake"] * 5,
                }
            ).to_csv(csv_path, index=False)

            cfg_path = root / "pipeline.yml"
            cfg_path.write_text(
                yaml.safe_dump(
                    {
                        "runtime": {"experiments_dir": str(root / "exp"), "n_jobs": 1, "device": "cpu"},
                        "storage": {"backend": "parquet", "path": str(root / "corpus.parquet")},
                        "preprocessing": {
                            "enabled": True,
                            "datasets": [
                                {
                                    "file": str(csv_path),
                                    "config": {
                                        "filter_language": False,
                                        "remove_stopwords": False,
                                        "fix_contractions": False,
                                        "prepare_dataset": False,
                                    },
                                }
                            ],
                        },
                        "wordclouds": {"enabled": False},
                    }
                ),
                encoding="utf-8",
            )

            # validate --json (ok + error)
            val_ok = runner.invoke(cli, ["validate", str(cfg_path), "--check-files", "--json"])
            self.assertEqual(val_ok.exit_code, 0, val_ok.output)
            val_payload = json.loads(val_ok.stdout)
            self.assertEqual(val_payload["status"], "ok")
            self.assertEqual(val_payload["enabled"], ["preprocessing"])

            val_err = runner.invoke(cli, ["validate", str(root / "missing.yml"), "--json"])
            self.assertEqual(val_err.exit_code, 1)
            self.assertEqual(json.loads(val_err.stdout)["error"]["code"], "YAM-CFG-004")

            # run --json (ok + error)
            run_ok = runner.invoke(cli, ["run", str(cfg_path), "--only", "preprocessing", "--json"])
            self.assertEqual(run_ok.exit_code, 0, run_ok.output)
            run_payload = json.loads(run_ok.stdout)
            self.assertEqual(run_payload["status"], "ok")
            self.assertEqual(run_payload["corpus_rows"], 10)
            self.assertTrue(Path(run_payload["manifest"]).is_file())

            run_err = runner.invoke(cli, ["run", str(root / "missing.yml"), "--json"])
            self.assertEqual(run_err.exit_code, 1)
            self.assertEqual(json.loads(run_err.stdout)["error"]["code"], "YAM-CFG-004")

            # colab pack --json
            colab_ok = runner.invoke(
                cli,
                ["colab", "pack", str(cfg_path), "--stage", "preprocessing", "--output-dir", str(root / "cb"), "--json"],
            )
            self.assertEqual(colab_ok.exit_code, 0, colab_ok.output)
            colab_payload = json.loads(colab_ok.stdout)
            self.assertEqual(colab_payload["status"], "ok")
            self.assertEqual(colab_payload["stage"], "preprocessing")

            # compare-runs --json (second run)
            run_ok2 = runner.invoke(cli, ["run", str(cfg_path), "--only", "preprocessing", "--json"])
            self.assertEqual(run_ok2.exit_code, 0, run_ok2.output)
            run2_payload = json.loads(run_ok2.stdout)

            cmp_ok = runner.invoke(
                cli,
                [
                    "compare-runs",
                    run_payload["run_dir"],
                    run2_payload["run_dir"],
                    "--output-dir",
                    str(root / "cmp"),
                    "--json",
                ],
            )
            self.assertEqual(cmp_ok.exit_code, 0, cmp_ok.output)
            cmp_payload = json.loads(cmp_ok.stdout)
            self.assertEqual(cmp_payload["status"], "ok")
            self.assertTrue(cmp_payload["same_input_hash"])

    def test_top_level_cli_json_wraps_usage_and_unexpected_errors(self) -> None:
        runner = CliRunner()
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            latin1_path = root / "latin1.yml"
            latin1_path.write_bytes(b"runtime:\n  experiments_dir: 'caf\xe9'\n")
            existing_file = root / "blocker_file"
            existing_file.write_text("not a dir", encoding="utf-8")

            valid_cfg = root / "valid.yml"
            valid_cfg.write_text(
                yaml.safe_dump(
                    {
                        "runtime": {"experiments_dir": str(root / "exp"), "n_jobs": 1, "device": "cpu"},
                        "storage": {"backend": "parquet", "path": str(root / "corpus.parquet")},
                        "preprocessing": {"enabled": False},
                        "wordclouds": {"enabled": False},
                    }
                ),
                encoding="utf-8",
            )

            # Non-UTF8 YAML -> YAM-RUN-000 JSON on stdout
            r_latin1 = runner.invoke(cli, ["validate", str(latin1_path), "--json"])
            self.assertEqual(r_latin1.exit_code, 1)
            self.assertEqual(json.loads(r_latin1.stdout)["error"]["code"], "YAM-RUN-000")

            # Directory passed as YAML -> YAM-RUN-000 JSON on stdout
            r_dir = runner.invoke(cli, ["validate", str(root), "--json"])
            self.assertEqual(r_dir.exit_code, 1)
            self.assertEqual(json.loads(r_dir.stdout)["error"]["code"], "YAM-RUN-000")

            # Click usage errors -> YAM-CFG-012 JSON on stdout with exit 1
            r_bad_only = runner.invoke(cli, ["run", str(valid_cfg), "--only", "nope", "--json"])
            self.assertEqual(r_bad_only.exit_code, 1)
            self.assertEqual(json.loads(r_bad_only.stdout)["error"]["code"], "YAM-CFG-012")

            r_missing_args = runner.invoke(cli, ["compare-runs", "--json"])
            self.assertEqual(r_missing_args.exit_code, 1)
            self.assertEqual(json.loads(r_missing_args.stdout)["error"]["code"], "YAM-CFG-012")

            # Output path is an existing file -> YAM-RUN-000 JSON on stdout
            r_colab_file = runner.invoke(
                cli,
                ["colab", "pack", str(valid_cfg), "--stage", "preprocessing", "--output-dir", str(existing_file), "--json"],
            )
            self.assertEqual(r_colab_file.exit_code, 1)
            self.assertEqual(json.loads(r_colab_file.stdout)["error"]["code"], "YAM-RUN-000")


if __name__ == "__main__":
    unittest.main()
