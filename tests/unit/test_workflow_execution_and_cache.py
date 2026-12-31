"""Tests for 3-zone layout, local Overwatch, semantic cache, --resume, --no-cache, and --check --json (T1.3)."""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

import pandas as pd
import yaml
from click.testing import CliRunner

from yamelias.cli.main import cli
from yamelias.cli.workflow_runner import plan_workflow_run, run_workflow
from yamelias.core.cache import SemanticCache, compute_semantic_cache_key, link_or_copy
from yamelias.core.classification_starter import CLASSIFICATION_STARTER
from yamelias.core.events import summarize_run_events


def _write_sample_csv(path: Path, n_per_class: int = 8) -> Path:
    rows = []
    for i in range(n_per_class):
        rows.append(
            {
                "title": f"Real update {i}",
                "content_text": f"Hospital doctors confirmed clinical vaccine trial number {i}.",
                "label": "real",
            }
        )
        rows.append(
            {
                "title": f"Fake alert {i}",
                "content_text": f"Alien moon rocket secret hoax broadcast number {i}.",
                "label": "fake",
            }
        )
    pd.DataFrame(rows).to_csv(path, index=False)
    return path


class TestWorkflowExecutionAndCache(unittest.TestCase):
    def test_semantic_cache_key_ignores_operational_fields_and_tracks_bytes(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            data_file = root / "in.csv"
            data_file.write_text("a,b\n1,2\n", encoding="utf-8")

            k1 = compute_semantic_cache_key(
                step_name="classification",
                step_version="1.0",
                with_config={"test_size": 0.2, "n_jobs": 1, "runs_on": "cpu1"},
                input_digests={"data": "sha_a"},
                random_state=42,
                device_class="cpu",
                device_sensitive=True,
            )
            k2 = compute_semantic_cache_key(
                step_name="classification",
                step_version="1.0",
                with_config={"test_size": 0.2, "n_jobs": 8, "runs_on": "gpu2", "retries": 3},
                input_digests={"data": "sha_a"},
                random_state=42,
                device_class="cpu",
                device_sensitive=True,
            )
            k_gpu = compute_semantic_cache_key(
                step_name="classification",
                step_version="1.0",
                with_config={"test_size": 0.2},
                input_digests={"data": "sha_a"},
                random_state=42,
                device_class="cuda",
                device_sensitive=True,
            )
            k_diff_data = compute_semantic_cache_key(
                step_name="classification",
                step_version="1.0",
                with_config={"test_size": 0.2},
                input_digests={"data": "sha_b"},
                random_state=42,
                device_class="cpu",
                device_sensitive=True,
            )
            self.assertEqual(k1, k2)
            self.assertNotEqual(k1, k_gpu)
            self.assertNotEqual(k1, k_diff_data)

            # Hardlink-or-copy keeps independent survival when source is removed
            dst = root / "linked" / "in.csv"
            link_or_copy(data_file, dst)
            data_file.unlink()
            self.assertEqual(dst.read_text(encoding="utf-8"), "a,b\n1,2\n")

            # SemanticCache store -> lookup -> materialize roundtrip
            cache = SemanticCache(root / ".cache")
            src_job = root / "job_src"
            src_job.mkdir()
            out_f = src_job / "corpus.parquet"
            out_f.write_bytes(b"parquet-bytes")
            cache.store(k1, step="preprocessing", job_dir=src_job, outputs={"corpus": str(out_f)}, metrics={"rows": 10})
            self.assertIsNotNone(cache.lookup(k1))

            dst_job = root / "job_dst"
            outputs, metrics, _ = cache.materialize(k1, dst_job)
            self.assertEqual(metrics["rows"], 10)
            self.assertTrue(Path(outputs["corpus"]).is_file())
            self.assertEqual(Path(outputs["corpus"]).read_bytes(), b"parquet-bytes")

    def test_end_to_end_workflow_3zone_overwatch_cache_resume_and_check_preview(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            csv_path = _write_sample_csv(root / "posts.csv", n_per_class=8)
            exp_dir = root / "experiments"

            wf_dict = {
                "name": "news_demo",
                "runtime": {"experiments_dir": str(exp_dir), "n_jobs": 1, "device": "cpu", "random_state": 42},
                "jobs": {
                    "clean": {
                        "step": "preprocessing",
                        "inputs": {"files": [str(csv_path)]},
                        "with": {
                            "config": {
                                "filter_language": False,
                                "remove_stopwords": False,
                                "fix_contractions": False,
                                "prepare_dataset": False,
                                "generate_report": True,
                            }
                        },
                    },
                    "train_classic": {
                        "step": "classification",
                        "inputs": {
                            "data": {"from": "clean", "output": "corpus"},
                            "cleaned_with": {"from": "clean", "output": "settings"},
                        },
                        "with": {
                            "test_size": 0.25,
                            "balance_strategy": "none",
                            "cv": {"method": "stratified_kfold", "parameters": {"n_splits": 2, "shuffle": True}},
                            "search": {"method": "grid", "parameters": {"scoring": "f1_macro"}},
                            "vectorizers": {"TfidfVectorizer": {"parameters": {"TfidfVectorizer__max_features": [50]}}},
                            "models": {
                                "lr": {
                                    "name": "Logistic Regression",
                                    "class_name": "LogisticRegression",
                                    "parameters": {"clf__C": [1.0]},
                                }
                            },
                        },
                    },
                    "final_report": {
                        "step": "merge_reports",
                        "inputs": {
                            "reports": [
                                {"from": "clean", "output": "report"},
                                {"from": "train_classic", "output": "report"},
                            ]
                        },
                    },
                },
            }
            wf_path = root / "workflow.yml"
            wf_path.write_text(yaml.safe_dump(wf_dict, sort_keys=False), encoding="utf-8")

            # 1. --check --json preview before first run -> all execute
            runner = CliRunner()
            chk1 = runner.invoke(cli, ["run", str(wf_path), "--check", "--json"])
            self.assertEqual(chk1.exit_code, 0, chk1.output)
            chk1_payload = json.loads(chk1.stdout)
            self.assertEqual(chk1_payload["status"], "ok")
            self.assertEqual(chk1_payload["mode"], "check")
            self.assertEqual([j["action"] for j in chk1_payload["jobs"]], ["execute", "execute", "execute"])

            # 2. Real subprocess execution via `yamelias run <wf.yml> --json`
            run1_cli = runner.invoke(cli, ["run", str(wf_path), "--json"])
            self.assertEqual(run1_cli.exit_code, 0, run1_cli.output)
            run1 = json.loads(run1_cli.stdout)
            self.assertEqual(run1["status"], "ok")
            self.assertEqual(run1["run_status"], "ok")
            run1_dir = Path(run1["run_dir"])

            # Verify 3-zone layout
            self.assertEqual(run1_dir.parent, exp_dir / "news_demo" / "runs")
            self.assertTrue((exp_dir / "news_demo" / "latest.json").is_file())
            self.assertTrue((exp_dir / ".cache").is_dir())
            self.assertTrue((run1_dir / "workflow.resolved.yml").is_file())
            self.assertTrue((run1_dir / "events.jsonl").is_file())
            self.assertTrue((run1_dir / "manifest.json").is_file())
            self.assertTrue((run1_dir / "leaderboard.csv").is_file())
            self.assertTrue((run1_dir / "jobs" / "clean" / "settings.yml").is_file())
            self.assertTrue((run1_dir / "jobs" / "train_classic" / "job_manifest.json").is_file())

            # Verify leaderboard is keyed by job_id = "train_classic"
            lb = pd.read_csv(run1_dir / "leaderboard.csv")
            self.assertEqual(set(lb["job_id"]), {"train_classic"})

            # Verify Overwatch transfer events & yamelias status via latest.json
            st_cli = runner.invoke(cli, ["status", str(exp_dir / "news_demo"), "--json"])
            self.assertEqual(st_cli.exit_code, 0, st_cli.output)
            st = json.loads(st_cli.stdout)
            self.assertEqual(st["run_status"], "ok")
            self.assertEqual(st["counts"]["ok"], 3)
            self.assertGreaterEqual(len(st["transfers"]), 3)
            self.assertTrue(all(t["status"] == "arrived_local" for t in st["transfers"]))

            # 3. Second run hits cross-run .cache/ for all 3 jobs!
            chk2 = plan_workflow_run(wf_path)
            self.assertEqual(chk2["jobs"][0]["action"], "cached")
            run2 = run_workflow(wf_path)
            self.assertEqual(run2["run_status"], "ok")
            st2 = summarize_run_events(run2["run_dir"])
            self.assertEqual(st2["counts"]["cached"], 3)
            self.assertEqual(st2["counts"]["ok"], 0)

            # 4. --no-cache forces re-execution
            run3 = run_workflow(wf_path, use_cache=False)
            st3 = summarize_run_events(run3["run_dir"])
            self.assertEqual(st3["counts"]["ok"], 3)
            self.assertEqual(st3["counts"]["cached"], 0)

            # 5. --resume in place after editing train_classic invalidates train_classic + final_report, keeps clean cached!
            wf_dict["jobs"]["train_classic"]["with"]["models"]["lr"]["parameters"]["clf__C"] = [0.5]
            wf_path.write_text(yaml.safe_dump(wf_dict, sort_keys=False), encoding="utf-8")
            chk_resume = plan_workflow_run(wf_path, resume_run_id=run1["run_id"])
            actions = {j["job_id"]: j["action"] for j in chk_resume["jobs"]}
            self.assertEqual(actions["clean"], "cached")
            self.assertEqual(actions["train_classic"], "invalidated")
            self.assertEqual(actions["final_report"], "invalidated")

            resumed = run_workflow(wf_path, resume_run_id=run1["run_id"])
            self.assertEqual(resumed["run_dir"], str(run1_dir))
            st_resumed = summarize_run_events(run1_dir)
            self.assertEqual(st_resumed["jobs"]["clean"]["status"], "cached")
            self.assertEqual(st_resumed["jobs"]["train_classic"]["status"], "ok")
            self.assertEqual(st_resumed["jobs"]["final_report"]["status"], "ok")

    def test_failure_isolates_only_dependent_jobs_while_independent_branch_runs(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            csv_path = _write_sample_csv(root / "posts.csv", n_per_class=6)
            exp_dir = root / "experiments"

            wf_path = root / "isolate.yml"
            wf_path.write_text(
                yaml.safe_dump(
                    {
                        "name": "isolation_demo",
                        "runtime": {"experiments_dir": str(exp_dir), "n_jobs": 1, "device": "cpu"},
                        "jobs": {
                            "bad_prep": {
                                "step": "preprocessing",
                                "inputs": {"files": [str(root / "does_not_exist.csv")]},
                            },
                            "blocked_child": {
                                "step": "wordclouds",
                                "inputs": {"data": {"from": "bad_prep", "output": "corpus"}},
                            },
                            "good_prep": {
                                "step": "preprocessing",
                                "inputs": {"files": [str(csv_path)]},
                                "with": {
                                    "config": {
                                        "filter_language": False,
                                        "remove_stopwords": False,
                                        "fix_contractions": False,
                                        "prepare_dataset": False,
                                    }
                                },
                            },
                        },
                    },
                    sort_keys=False,
                ),
                encoding="utf-8",
            )
            res = run_workflow(wf_path)
            self.assertEqual(res["run_status"], "failed")
            self.assertEqual(res["jobs"]["bad_prep"]["status"], "failed")
            self.assertEqual(res["jobs"]["blocked_child"]["status"], "skipped")
            self.assertEqual(res["jobs"]["good_prep"]["status"], "ok")

    def test_classification_without_models_uses_the_same_ones_as_its_command(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            csv_path = root / "clean.csv"
            rows = [f"title {i},{word} text number {i},{label}" for i in range(15) for word, label in (("vaccine", "real"), ("hoax", "fake"))]
            csv_path.write_text("\n".join(["title,content,label", *rows]), encoding="utf-8")

            def run(name: str, settings: dict) -> dict:
                path = root / f"{name}.yml"
                job = {"step": "classification", "inputs": {"data": str(csv_path)}, "with": settings}
                runtime = {"experiments_dir": str(root / "experiments"), "n_jobs": 1, "device": "cpu"}
                path.write_text(yaml.safe_dump({"name": name, "runtime": runtime, "jobs": {"train": job}}), encoding="utf-8")
                result = run_workflow(path)
                self.assertEqual(result["run_status"], "ok", result["jobs"])
                return result["jobs"]["train"]

            quick = {"cv": {"parameters": {"n_splits": 2}}, "search": {"parameters": {"n_iter": 1}}}
            alone = run("defaults", quick)
            self.assertEqual(set(alone["outputs"]["models"]), {f"TfidfVectorizer_{name}" for name in CLASSIFICATION_STARTER["models"]})
            saved = yaml.safe_load(Path(alone["outputs"]["settings"]).read_text(encoding="utf-8"))["classification"]
            self.assertEqual(set(saved["models"]), set(CLASSIFICATION_STARTER["models"]))
            self.assertEqual(run("written", {**quick, **CLASSIFICATION_STARTER})["status"], "cached")

            own = {"svm": {"name": "SVM", "class": "LinearSVC", "parameters": {"clf__C": [1]}}}
            self.assertEqual(set(run("own", {**quick, "models": own})["outputs"]["models"]), {"TfidfVectorizer_svm"})


if __name__ == "__main__":
    unittest.main()
