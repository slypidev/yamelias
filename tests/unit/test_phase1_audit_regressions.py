"""Regression tests for all 11 Phase 1 audit blockers (`258cdbd..b4cee39`)."""

from __future__ import annotations

import json
import os
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest import mock

import pandas as pd
import yaml
from click.testing import CliRunner

from yamelias.cli.main import cli
from yamelias.cli.workflow_runner import plan_workflow_run, run_workflow
from yamelias.cli.workflow_worker import execute_job_request
from yamelias.core.cache import SemanticCache
from yamelias.core.config import LLMConfig
from yamelias.core.errors import ConfigError, StepExecutionError
from yamelias.core.events import summarize_run_events
from yamelias.core.overwatch import ArtifactOverwatch
from yamelias.core.workflow import SaveRuleConfig, StorageRootConfig, load_and_validate_workflow
from yamelias.llm.common import LLMRunResult
from yamelias.report.llm import render_llm_report


class _FakeSpacy:
    """Splits texts on spaces, so that no spaCy model has to be installed."""

    def pipe(self, texts: list[str], batch_size: int) -> Any:
        for text in texts:
            yield [SimpleNamespace(text=word, lemma_=word, is_space=False) for word in text.split()]


def _write_csv(path: Path, n_per_class: int = 8, secret: str = "SECRET_TOKEN_XYZ") -> Path:
    rows = []
    for i in range(n_per_class):
        rows.append(
            {
                "title": f"Real update {i}",
                "content_text": f"Hospital doctors confirmed vaccine study {i} with {secret}.",
                "label": "real",
            }
        )
        rows.append(
            {
                "title": f"Fake alert {i}",
                "content_text": f"Alien moon rocket hoax broadcast {i} with {secret}.",
                "label": "fake",
            }
        )
    pd.DataFrame(rows).to_csv(path, index=False)
    return path


class TestPhase1AuditRegressions(unittest.TestCase):
    def test_b1_b3_b4_and_case_collision_validation(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            csv_path = _write_csv(root / "data.csv", n_per_class=4)

            # Blocker 1: redact_samples=true rejected on wordclouds / topic_modeling
            wf_wc = root / "wc_redact.yml"
            wf_wc.write_text(
                yaml.safe_dump(
                    {
                        "name": "wc_test",
                        "jobs": {
                            "wc": {
                                "step": "wordclouds",
                                "redact_samples": True,
                                "inputs": {"data": str(csv_path)},
                            }
                        },
                    }
                ),
                encoding="utf-8",
            )
            with self.assertRaises(ConfigError) as c1:
                load_and_validate_workflow(wf_wc)
            self.assertEqual(c1.exception.code, "YAM-CFG-015")

            # Blocker 3: save_name path traversal rejected in validation & runtime
            wf_trav = root / "trav.yml"
            wf_trav.write_text(
                yaml.safe_dump(
                    {
                        "name": "trav_test",
                        "storage_roots": {"out": {"path": str(root / "safe_root")}},
                        "jobs": {"clean": {"step": "preprocessing", "inputs": {"files": [str(csv_path)]}}},
                        "save": {"../../escaped": {"from": "clean", "output": "corpus", "to": "out"}},
                    }
                ),
                encoding="utf-8",
            )
            with self.assertRaises(ConfigError) as c3:
                load_and_validate_workflow(wf_trav)
            self.assertEqual(c3.exception.code, "YAM-CFG-001")

            # Runtime defense in ArtifactOverwatch.promote_saves against escaped save_name
            sample = root / "c.parquet"
            sample.write_bytes(b"abc")
            ow = ArtifactOverwatch()
            with self.assertRaises(StepExecutionError) as c3_rt:
                ow.promote_saves(
                    workflow_name="demo",
                    run_id="r1",
                    save_rules={"../../../escaped": SaveRuleConfig.model_validate({"from": "clean", "output": "corpus", "to": "out"})},
                    storage_roots={"out": StorageRootConfig(path=str(root / "safe_root"))},
                    produced_outputs={"clean": {"corpus": str(sample)}},
                    tainted_jobs=set(),
                    redacted_reports=set(),
                )
            self.assertEqual(c3_rt.exception.code, "YAM-SEC-001")

            # Blocker 4: save.<name>.redact_samples=true rejected unless source report is redacted
            wf_save_red = root / "save_red.yml"
            wf_save_red.write_text(
                yaml.safe_dump(
                    {
                        "name": "save_red",
                        "storage_roots": {"out": {"path": str(root / "out")}},
                        "jobs": {
                            "clean": {
                                "step": "preprocessing",
                                "redact_samples": False,
                                "inputs": {"files": [str(csv_path)]},
                            }
                        },
                        "save": {
                            "rep": {"from": "clean", "output": "report", "to": "out", "redact_samples": True}
                        },
                    }
                ),
                encoding="utf-8",
            )
            with self.assertRaises(ConfigError) as c4:
                load_and_validate_workflow(wf_save_red)
            self.assertEqual(c4.exception.code, "YAM-CFG-015")

            # Bonus: case-only duplicate job IDs rejected (Windows directory collision)
            wf_case = root / "case.yml"
            wf_case.write_text(
                yaml.safe_dump(
                    {
                        "name": "case_test",
                        "jobs": {
                            "Clean": {"step": "preprocessing", "inputs": {"files": [str(csv_path)]}},
                            "clean": {"step": "preprocessing", "inputs": {"files": [str(csv_path)]}},
                        },
                    }
                ),
                encoding="utf-8",
            )
            with self.assertRaises(ConfigError) as c_case:
                load_and_validate_workflow(wf_case)
            self.assertEqual(c_case.exception.code, "YAM-CFG-001")

    def test_b2_llm_prompt_benchmark_redacts_plotly_hover_prompts(self) -> None:
        secret_prompt = "SECRET_PROMPT_LEAK_777 explain patient chart"
        comp_df = pd.DataFrame(
            [
                {
                    "prompt_id": "p1",
                    "prompt": secret_prompt,
                    "base_score": 0.5,
                    "tuned_score": 0.9,
                    "base_decode_tok_s": 20.0,
                    "tuned_decode_tok_s": 25.0,
                    "tuned_response": f"Response echoing {secret_prompt}",
                }
            ]
        )
        bench = SimpleNamespace(
            summary_metrics={
                "prompts_evaluated": 1,
                "variants_evaluated": ["base", "tuned"],
                "base_pass_rate": 0.5,
                "tuned_pass_rate": 1.0,
                "pass_rate_delta": 0.5,
                "base_mean_score": 0.5,
                "tuned_mean_score": 0.9,
                "score_delta": 0.4,
            },
            comparison_df=comp_df,
        )
        llm_res = LLMRunResult(
            metrics={
                "task": "classification",
                "mode": "causal_lora",
                "base_model": "tiny",
                "device_used": "cpu",
                "test_f1_macro": 0.9,
                "f1_gap": 0.0,
                "trainable_pct": 1.0,
                "trainable_params": 10,
                "total_params": 1000,
                "predict_ms_per_doc": 1.0,
                "test_samples": 4,
            },
            prompt_benchmark=bench,
        )
        with tempfile.TemporaryDirectory() as tmp:
            html_red = render_llm_report(llm_res, LLMConfig(), Path(tmp), redact_samples=True).read_text(encoding="utf-8")
            self.assertNotIn("SECRET_PROMPT_LEAK_777", html_red)
            self.assertIn("0.900", html_red)

    def test_b5_b6_b7_b10_cache_job_id_with_files_hardlink_isolation_and_cwd(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            csv_path = _write_csv(root / "posts.csv", n_per_class=6)
            exp_dir = root / "experiments"

            # Blocker 10: SemanticCache store & materialize must work from a different CWD
            cache = SemanticCache(root / "cwd_cache")
            src_job = root / "job_src"
            src_job.mkdir()
            (src_job / "out.txt").write_text("hello", encoding="utf-8")
            cache.store("k_cwd", step="preprocessing", job_dir=src_job, outputs={"corpus": str(src_job / "out.txt")})
            orig_cwd = os.getcwd()
            other_dir = root / "other_cwd"
            other_dir.mkdir()
            try:
                os.chdir(other_dir)
                outs, _, _ = cache.materialize("k_cwd", root / "job_dst", job_id="j2", run_id="r2")
            finally:
                os.chdir(orig_cwd)
            self.assertTrue(Path(outs["corpus"]).is_file())
            self.assertEqual(Path(outs["corpus"]).resolve(), (root / "job_dst" / "out.txt").resolve())

            # Blockers 5, 6, 7 & 10 in real workflow runs:
            # Two identical classification jobs -> leaderboard has BOTH job_a and job_b, survives resume!
            # Editing with.datasets[0].file invalidates cache (B6) AND resuming run B does NOT corrupt run A (B7)!
            wf_path = root / "wf.yml"
            wf_dict = {
                "name": "cache_audit",
                "runtime": {"experiments_dir": str(exp_dir), "n_jobs": 1, "device": "cpu", "random_state": 42},
                "jobs": {
                    "clean": {
                        "step": "preprocessing",
                        "with": {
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
                            ]
                        },
                    },
                    "cls_a": {
                        "step": "classification",
                        "inputs": {"data": {"from": "clean", "output": "corpus"}},
                        "with": {
                            "test_size": 0.25,
                            "balance_strategy": "none",
                            "cv": {"method": "stratified_kfold", "parameters": {"n_splits": 2, "shuffle": True}},
                            "search": {"method": "grid", "parameters": {"scoring": "f1_macro"}},
                            "vectorizers": {"TfidfVectorizer": {"parameters": {"TfidfVectorizer__max_features": [40]}}},
                            "models": {
                                "lr": {"name": "LR", "class_name": "LogisticRegression", "parameters": {"clf__C": [1.0]}}
                            },
                        },
                    },
                    "cls_b": {
                        "step": "classification",
                        "inputs": {"data": {"from": "clean", "output": "corpus"}},
                        "with": {
                            "test_size": 0.25,
                            "balance_strategy": "none",
                            "cv": {"method": "stratified_kfold", "parameters": {"n_splits": 2, "shuffle": True}},
                            "search": {"method": "grid", "parameters": {"scoring": "f1_macro"}},
                            "vectorizers": {"TfidfVectorizer": {"parameters": {"TfidfVectorizer__max_features": [40]}}},
                            "models": {
                                "lr": {"name": "LR", "class_name": "LogisticRegression", "parameters": {"clf__C": [1.0]}}
                            },
                        },
                    },
                },
            }
            wf_path.write_text(yaml.safe_dump(wf_dict, sort_keys=False), encoding="utf-8")

            run_a = run_workflow(wf_path)
            lb_a = pd.read_csv(run_a["leaderboard"])
            self.assertEqual(set(lb_a["job_id"]), {"cls_a", "cls_b"})
            cls_b_manifest = json.loads((Path(run_a["run_dir"]) / "jobs" / "cls_b" / "job_manifest.json").read_text(encoding="utf-8"))
            self.assertEqual(cls_b_manifest["job_id"], "cls_b")

            # Blocker 10: --check predicts cached for ALL 3 jobs (including downstream cls_a, cls_b)
            preview = plan_workflow_run(wf_path)
            self.assertEqual([j["action"] for j in preview["jobs"]], ["cached", "cached", "cached"])

            # Run B hits cache for all 3 jobs and preserves BOTH job_ids on resume
            run_b = run_workflow(wf_path)
            resumed_b_same = run_workflow(wf_path, resume_run_id=run_b["run_id"])
            lb_b = pd.read_csv(resumed_b_same["leaderboard"])
            self.assertEqual(set(lb_b["job_id"]), {"cls_a", "cls_b"})

            # Blocker 6 & 7: change CSV from 12 rows to 18 rows and resume Run B ->
            # clean MUST re-run (18 rows) AND Run A's corpus.parquet MUST still have 12 rows!
            _write_csv(csv_path, n_per_class=9)
            resumed_b_new = run_workflow(wf_path, resume_run_id=run_b["run_id"])
            self.assertEqual(resumed_b_new["jobs"]["clean"]["status"], "ok")
            run_a_rows = len(pd.read_parquet(Path(run_a["run_dir"]) / "jobs" / "clean" / "corpus.parquet"))
            run_b_rows = len(pd.read_parquet(Path(run_b["run_dir"]) / "jobs" / "clean" / "corpus.parquet"))
            self.assertEqual(run_a_rows, 12)
            self.assertEqual(run_b_rows, 18)

    def test_b8_topic_modeling_worker_serializes_summary_cleanly(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            corpus_path = root / "corpus.parquet"
            rows = [
                {"content": f"hospital doctor vaccine study trial clinical {i}", "label": "real"} for i in range(8)
            ] + [
                {"content": f"alien rocket moon secret hoax conspiracy {i}", "label": "fake"} for i in range(8)
            ]
            pd.DataFrame(rows).to_parquet(corpus_path, index=False)
            with mock.patch("yamelias.topic.pipeline.get_spacy_nlp", return_value=_FakeSpacy()) as get_nlp:
                res = execute_job_request(
                    {
                        "job_id": "topics",
                        "step": "topic_modeling",
                        "run_id": "r1",
                        "attempt": 1,
                        "job_dir": str(root / "job_topics"),
                        "with_config": {
                            "engine": "nmf",
                            "options": {"lda_model_rush_topic_range": [2, 3]},
                            "__runtime__": {"n_jobs": 1, "device": "cpu", "random_state": 42},
                        },
                        "resolved_inputs": {"data": str(corpus_path)},
                    }
                )
            get_nlp.assert_called()  # spaCy is the default tokenizer
            self.assertEqual(res["status"], "ok")
            topics_json = json.loads(Path(res["outputs"]["topics"]).read_text(encoding="utf-8"))
            self.assertEqual(len(topics_json["labels"]), 2)
            self.assertTrue(Path(res["outputs"]["report"]).is_file())

    def test_b9_and_b11_cli_exit_code_on_failure_and_staging_error_isolation(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            csv_path = _write_csv(root / "posts.csv", n_per_class=4)
            exp_dir = root / "experiments"

            # Blocker 11: clean has generate_report=False (report=None), consumer has continue_on_error=True
            wf_stage_err = root / "stage_err.yml"
            wf_stage_err.write_text(
                yaml.safe_dump(
                    {
                        "name": "stage_err",
                        "runtime": {"experiments_dir": str(exp_dir), "n_jobs": 1, "device": "cpu"},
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
                                        "generate_report": False,
                                    }
                                },
                            },
                            "merge_opt": {
                                "step": "merge_reports",
                                "continue_on_error": True,
                                "inputs": {"reports": [{"from": "clean", "output": "report"}]},
                            },
                        },
                    },
                    sort_keys=False,
                ),
                encoding="utf-8",
            )
            res = run_workflow(wf_stage_err)
            self.assertEqual(res["run_status"], "ok")
            self.assertEqual(res["jobs"]["merge_opt"]["status"], "failed")
            self.assertTrue(Path(res["manifest"]).is_file())
            st = summarize_run_events(res["run_dir"])
            self.assertEqual(st["status"], "ok")

            # Blocker 9: failed workflow run MUST exit non-zero via CLI (both --json and text)
            wf_fail = root / "fail.yml"
            wf_fail.write_text(
                yaml.safe_dump(
                    {
                        "name": "fail_cli",
                        "runtime": {"experiments_dir": str(exp_dir), "n_jobs": 1, "device": "cpu"},
                        "jobs": {
                            "bad": {"step": "preprocessing", "inputs": {"files": [str(root / "missing.csv")]}},
                        },
                    },
                    sort_keys=False,
                ),
                encoding="utf-8",
            )
            runner = CliRunner()
            r_json = runner.invoke(cli, ["run", str(wf_fail), "--json"])
            self.assertEqual(r_json.exit_code, 1)
            payload = json.loads(r_json.stdout)
            self.assertEqual(payload["status"], "failed")
            self.assertEqual(payload["run_status"], "failed")

            r_text = runner.invoke(cli, ["run", str(wf_fail)])
            self.assertEqual(r_text.exit_code, 1)
            error = payload["jobs"]["bad"]["error"]
            status = runner.invoke(cli, ["status", str(exp_dir / "fail_cli")])
            for shown in (r_text.stderr, status.stdout):
                self.assertIn("bad", shown)
                self.assertIn(error["code"], shown)
                self.assertIn(error["cause"], shown)

    def test_r1_non_private_redacted_merged_report_saves_cleanly(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            csv_path = _write_csv(root / "public_posts.csv", n_per_class=4, secret="SAMPLE_TEXT_888")
            exp_dir = root / "experiments"
            out_dir = root / "saved_out"

            wf_path = root / "non_private_redacted_merge.yml"
            wf_path.write_text(
                yaml.safe_dump(
                    {
                        "name": "redacted_merge_ok",
                        "runtime": {"experiments_dir": str(exp_dir), "n_jobs": 1, "device": "cpu"},
                        "storage_roots": {"pub": {"path": str(out_dir), "allow_private": False}},
                        "jobs": {
                            "clean": {
                                "step": "preprocessing",
                                "redact_samples": True,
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
                            "merged": {
                                "step": "merge_reports",
                                "inputs": {"reports": [{"from": "clean", "output": "report"}]},
                            },
                        },
                        "save": {
                            "rep": {"from": "merged", "output": "report", "to": "pub", "redact_samples": True}
                        },
                    },
                    sort_keys=False,
                ),
                encoding="utf-8",
            )
            res = run_workflow(wf_path)
            self.assertEqual(res["run_status"], "ok")
            dst = Path(res["saved"]["rep"]["destination"])
            self.assertTrue(dst.is_file())
            self.assertTrue(res["saved"]["rep"]["redacted"])
            self.assertNotIn("sample_text_888", dst.read_text(encoding="utf-8").lower())

    def test_r2_topic_worker_preserves_spacy_default_and_rag_reranker_is_hashed(self) -> None:
        from unittest.mock import patch

        from yamelias.core.cache import extract_with_file_digests
        from yamelias.topic.pipeline import TopicLabelSummary

        seen_kwargs: dict = {}

        def fake_topic(df, cfg, runtime, **kwargs):
            seen_kwargs.update(kwargs)
            return [
                TopicLabelSummary(
                    label="real",
                    best_num_topics=2,
                    best_coherence=0.5,
                    best_log_perplexity=-1.0,
                    best_perplexity=2.7,
                    trials=[],
                    top_terms=[(0, "vaccine study")],
                )
            ]

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            corpus_path = root / "corpus.parquet"
            pd.DataFrame([{"content": "doctor vaccine study", "label": "real"}]).to_parquet(corpus_path, index=False)
            with (
                patch("yamelias.topic.pipeline.run_topic_modeling", side_effect=fake_topic),
                patch("yamelias.report.topic.render_topic_report", return_value=root / "t.html"),
            ):
                execute_job_request(
                    {
                        "job_id": "topics",
                        "step": "topic_modeling",
                        "run_id": "r1",
                        "attempt": 1,
                        "job_dir": str(root / "job_topics"),
                        "with_config": {"__runtime__": {"n_jobs": 1, "device": "cpu"}},
                        "resolved_inputs": {"data": str(corpus_path)},
                    }
                )
            self.assertNotIn("use_spacy", seen_kwargs)

            reranker_file = root / "reranker.bin"
            reranker_file.write_bytes(b"v1")
            d1 = extract_with_file_digests("rag", {"retrieval": {"reranker": {"model_name": str(reranker_file)}}})
            self.assertIn("with.retrieval.reranker.model_name", d1)
            reranker_file.write_bytes(b"v2")
            d2 = extract_with_file_digests("rag", {"retrieval": {"reranker": {"model_name": str(reranker_file)}}})
            self.assertNotEqual(d1["with.retrieval.reranker.model_name"], d2["with.retrieval.reranker.model_name"])


if __name__ == "__main__":
    unittest.main()
