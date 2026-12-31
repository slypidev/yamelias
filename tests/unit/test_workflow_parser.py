"""Tests for flat `jobs:` workflow parser, matrix expansion, and static DAG validator (T1.2)."""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

import yaml
from click.testing import CliRunner

from yamelias.cli.main import cli
from yamelias.core.errors import ConfigError
from yamelias.core.workflow import is_workflow_yaml, load_and_validate_workflow


class TestWorkflowParserAndValidator(unittest.TestCase):
    def _write_yaml(self, directory: Path, name: str, content: str | dict) -> Path:
        path = directory / name
        if isinstance(content, dict):
            path.write_text(yaml.safe_dump(content, sort_keys=False), encoding="utf-8")
        else:
            path.write_text(content, encoding="utf-8")
        return path

    def test_valid_target_workflow_with_anchors_implicit_edges_and_cli_validate_json(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            f1 = root / "news_2025.csv"
            f2 = root / "news_2026.csv"
            f1.write_text("title,content,label\na,hello,real\n", encoding="utf-8")
            f2.write_text("title,content,label\nb,world,fake\n", encoding="utf-8")

            wf_yaml = f"""
name: fake_news_benchmark

x-common-cls: &common_cls
  cv: {{method: stratified_kfold, parameters: {{n_splits: 3, shuffle: true}}}}
  search: {{method: randomized, parameters: {{scoring: f1_macro, n_iter: 2}}}}

storage_roots:
  local_models: {{path: {str(root / "saved_models")!r}, allow_private: true}}
  local_reports: {{path: {str(root / "saved_reports")!r}, allow_private: true}}

jobs:
  clean:
    step: preprocessing
    inputs:
      files: [{str(f1)!r}, {{path: {str(f2)!r}, private: true}}]
    with:
      config: {{language: en, lowercase: true, filter_language: auto}}

  train_classic:
    step: classification
    runs_on: desktop
    inputs:
      data: {{from: clean, output: corpus}}
      cleaned_with: {{from: clean, output: settings}}
    with:
      <<: *common_cls
      test_size: 0.2

  train_llm:
    step: llm
    runs_on: colab
    retries: 1
    timeout_minutes: 90
    continue_on_error: true
    inputs:
      data: {{from: clean, output: corpus}}
    with:
      mode: causal_lora
      task: classification
      base_model: Qwen/Qwen2.5-0.5B-Instruct

  final_report:
    step: merge_reports
    inputs:
      reports:
        - {{from: clean, output: report}}
        - {{from: train_classic, output: report}}
        - {{from: train_llm, output: report}}

save:
  models: {{from: train_classic, output: best_model, to: local_models}}
  reports: {{from: final_report, output: report, to: local_reports}}
"""
            wf_path = self._write_yaml(root, "workflow.yml", wf_yaml)
            self.assertTrue(is_workflow_yaml({"jobs": {}}))
            self.assertFalse(is_workflow_yaml({"preprocessing": {"enabled": True}}))

            validated = load_and_validate_workflow(wf_path, check_files=True)
            self.assertEqual(validated.name, "fake_news_benchmark")
            self.assertEqual(validated.execution_order[0], "clean")
            self.assertEqual(validated.execution_order[-1], "final_report")
            self.assertEqual(validated.dependencies["train_classic"], ("clean",))
            self.assertEqual(validated.dependencies["final_report"], ("clean", "train_classic", "train_llm"))
            self.assertEqual(validated.jobs["train_llm"].retries, 1)
            self.assertEqual(validated.jobs["train_llm"].timeout_minutes, 90.0)
            self.assertTrue(validated.jobs["train_llm"].continue_on_error)
            self.assertTrue(validated.jobs["clean"].private)

            runner = CliRunner()
            res = runner.invoke(cli, ["validate", str(wf_path), "--check-files", "--json"])
            self.assertEqual(res.exit_code, 0, res.output)
            payload = json.loads(res.stdout)
            self.assertEqual(payload["status"], "ok")
            self.assertEqual(payload["mode"], "workflow")
            self.assertEqual(payload["workflow"], "fake_news_benchmark")
            self.assertEqual(payload["execution_order"][0], "clean")
            self.assertEqual(payload["execution_order"][-1], "final_report")

    def test_matrix_expansion_is_deterministic_and_wires_into_list_slots(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            wf_path = self._write_yaml(
                root,
                "matrix.yml",
                {
                    "name": "grid_bench",
                    "jobs": {
                        "clean": {"step": "preprocessing", "inputs": {"files": ["a.csv"]}},
                        "train": {
                            "step": "classification",
                            "inputs": {"data": {"from": "clean", "output": "corpus"}},
                            "matrix": {"test_size": [0.2, 0.3], "balance_strategy": ["none", "cap_per_class"]},
                        },
                        "summary": {
                            "step": "merge_reports",
                            "inputs": {"reports": [{"from": "train", "output": "report"}]},
                        },
                    },
                },
            )
            validated = load_and_validate_workflow(wf_path)
            train_cells = [jid for jid in validated.execution_order if jid.startswith("train[")]
            self.assertEqual(
                train_cells,
                [
                    "train[balance_strategy=none,test_size=0.2]",
                    "train[balance_strategy=none,test_size=0.3]",
                    "train[balance_strategy=cap_per_class,test_size=0.2]",
                    "train[balance_strategy=cap_per_class,test_size=0.3]",
                ],
            )
            self.assertEqual(
                validated.jobs["train[balance_strategy=cap_per_class,test_size=0.3]"].with_config["test_size"],
                0.3,
            )
            self.assertEqual(set(validated.dependencies["summary"]), set(train_cells))

    def test_a_single_value_in_a_list_slot_becomes_a_list(self) -> None:
        # The worker reads a list: it used to take the letters of a lone path as files.
        with tempfile.TemporaryDirectory() as tmp:
            jobs = {
                "clean": {"step": "preprocessing", "inputs": {"files": "a.csv"}},
                "all": {"step": "merge_reports", "inputs": {"reports": {"from": "clean", "output": "report"}}},
            }
            wf = load_and_validate_workflow(self._write_yaml(Path(tmp), "wf.yml", {"jobs": jobs}))
        self.assertEqual(wf.jobs["clean"].inputs["files"], ["a.csv"])
        self.assertEqual(wf.jobs["all"].inputs["reports"], [{"from": "clean", "output": "report"}])

    def test_saving_from_a_matrix_with_one_cell_points_at_the_cell(self) -> None:
        # It used to pass validation and then fail at the end of the run: no job has the name of the matrix.
        with tempfile.TemporaryDirectory() as tmp:
            content = {
                "storage_roots": {"disk": {"path": str(Path(tmp) / "saved")}},
                "jobs": {
                    "train": {"step": "classification", "inputs": {"data": "a.csv"}, "matrix": {"test_size": [0.2]}}
                },
                "save": {"model": {"from": "train", "output": "best_model", "to": "disk"}},
            }
            wf = load_and_validate_workflow(self._write_yaml(Path(tmp), "wf.yml", content))
        self.assertEqual(wf.save_rules["model"].from_job, "train[test_size=0.2]")

    def test_rejects_mixed_legacy_cycles_bad_refs_type_mismatches_and_colab_save(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)

            # 1. Mixing legacy stage section with jobs: -> YAM-CFG-015
            mixed = self._write_yaml(
                root,
                "mixed.yml",
                {
                    "preprocessing": {"enabled": True},
                    "jobs": {"clean": {"step": "preprocessing", "inputs": {"files": ["a.csv"]}}},
                },
            )
            with self.assertRaises(ConfigError) as c_mixed:
                load_and_validate_workflow(mixed)
            self.assertEqual(c_mixed.exception.code, "YAM-CFG-015")

            # 2. Cycle detection -> YAM-CFG-015
            cyclic = self._write_yaml(
                root,
                "cyclic.yml",
                {
                    "jobs": {
                        "a": {"step": "preprocessing", "inputs": {"files": ["a.csv"]}, "needs": ["b"]},
                        "b": {"step": "classification", "inputs": {"data": {"from": "a", "output": "corpus"}}},
                    }
                },
            )
            with self.assertRaises(ConfigError) as c_cyc:
                load_and_validate_workflow(cyclic)
            self.assertEqual(c_cyc.exception.code, "YAM-CFG-015")
            self.assertIn("cycle", c_cyc.exception.cause.lower())

            # 3. Unknown output slot -> YAM-CFG-015
            bad_out = self._write_yaml(
                root,
                "bad_out.yml",
                {
                    "jobs": {
                        "clean": {"step": "preprocessing", "inputs": {"files": ["a.csv"]}},
                        "train": {"step": "classification", "inputs": {"data": {"from": "clean", "output": "nonexistent"}}},
                    }
                },
            )
            with self.assertRaises(ConfigError) as c_out:
                load_and_validate_workflow(bad_out)
            self.assertEqual(c_out.exception.code, "YAM-CFG-015")

            # 4. Port type mismatch (html_report -> dataset) -> YAM-CFG-015
            bad_type = self._write_yaml(
                root,
                "bad_type.yml",
                {
                    "jobs": {
                        "clean": {"step": "preprocessing", "inputs": {"files": ["a.csv"]}},
                        "train": {"step": "classification", "inputs": {"data": {"from": "clean", "output": "report"}}},
                    }
                },
            )
            with self.assertRaises(ConfigError) as c_type:
                load_and_validate_workflow(bad_type)
            self.assertEqual(c_type.exception.code, "YAM-CFG-015")

            # 5. Colab / ephemeral storage root banned as save: target -> YAM-CFG-015
            colab_save = self._write_yaml(
                root,
                "colab_save.yml",
                {
                    "storage_roots": {"colab": {"path": "/content/out", "ephemeral": True}},
                    "jobs": {"clean": {"step": "preprocessing", "inputs": {"files": ["a.csv"]}}},
                    "save": {"c": {"from": "clean", "output": "corpus", "to": "colab"}},
                },
            )
            with self.assertRaises(ConfigError) as c_colab:
                load_and_validate_workflow(colab_save)
            self.assertEqual(c_colab.exception.code, "YAM-CFG-015")

            # 6. Unknown step -> YAM-CFG-001
            bad_step = self._write_yaml(
                root,
                "bad_step.yml",
                {"jobs": {"x": {"step": "teleport_model"}}},
            )
            with self.assertRaises(ConfigError) as c_step:
                load_and_validate_workflow(bad_step)
            self.assertEqual(c_step.exception.code, "YAM-CFG-001")

            # 7. --check-files fails on missing input file -> YAM-CFG-006
            missing_file = self._write_yaml(
                root,
                "missing_file.yml",
                {"jobs": {"clean": {"step": "preprocessing", "inputs": {"files": [str(root / "nope.csv")]}}}},
            )
            with self.assertRaises(ConfigError) as c_file:
                load_and_validate_workflow(missing_file, check_files=True)
            self.assertEqual(c_file.exception.code, "YAM-CFG-006")

            # 8. Invalid step `with:` option caught statically -> YAM-CFG-001
            bad_with = self._write_yaml(
                root,
                "bad_with.yml",
                {
                    "jobs": {
                        "clean": {"step": "preprocessing", "inputs": {"files": ["a.csv"]}},
                        "train": {
                            "step": "classification",
                            "inputs": {"data": {"from": "clean", "output": "corpus"}},
                            "with": {"not_a_real_option": 123},
                        },
                    }
                },
            )
            with self.assertRaises(ConfigError) as c_with:
                load_and_validate_workflow(bad_with)
            self.assertEqual(c_with.exception.code, "YAM-CFG-001")

            # 9. Unsafe path-traversal workflow name or job_id rejected -> YAM-CFG-001
            bad_name = self._write_yaml(
                root,
                "bad_name.yml",
                {"name": "../escape", "jobs": {"clean": {"step": "preprocessing", "inputs": {"files": ["a.csv"]}}}},
            )
            with self.assertRaises(ConfigError) as c_name:
                load_and_validate_workflow(bad_name)
            self.assertEqual(c_name.exception.code, "YAM-CFG-001")

            # 10. Empty required list input rejected -> YAM-CFG-015
            empty_list = self._write_yaml(
                root,
                "empty_list.yml",
                {"jobs": {"clean": {"step": "preprocessing", "inputs": {"files": []}}}},
            )
            with self.assertRaises(ConfigError) as c_empty:
                load_and_validate_workflow(empty_list)
            self.assertEqual(c_empty.exception.code, "YAM-CFG-015")


if __name__ == "__main__":
    unittest.main()
