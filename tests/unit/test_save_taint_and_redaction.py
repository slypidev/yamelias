"""Tests for `save:` promotion, privacy taint tracking, Colab ban, and `redact_samples: true` (T1.4)."""

from __future__ import annotations

import shutil
import tempfile
import unittest
from pathlib import Path

import pandas as pd
import yaml

from yamelias.classification.pipeline import ClassificationRunResult
from yamelias.cli.workflow_runner import run_workflow
from yamelias.core.config import ClassificationConfig, LLMConfig
from yamelias.core.errors import StepExecutionError
from yamelias.core.events import EventLog, summarize_run_events
from yamelias.core.overwatch import ArtifactOverwatch
from yamelias.core.workflow import SaveRuleConfig, StorageRootConfig
from yamelias.llm.common import LLMRunResult
from yamelias.rag.pipeline import RAGRunResult
from yamelias.report.classification import render_classification_report
from yamelias.report.llm import render_llm_report
from yamelias.report.preprocessing import render_preprocessing_report
from yamelias.report.rag import render_rag_report


def _write_private_csv(path: Path, secret_token: str = "TOP_SECRET_PATIENT_42", n_per_class: int = 8) -> Path:
    rows = []
    for i in range(n_per_class):
        rows.append(
            {
                "title": f"Real clinical note {i}",
                "content_text": f"Hospital doctors confirmed vaccine record {i} for {secret_token}.",
                "label": "real",
            }
        )
        rows.append(
            {
                "title": f"Fake rumor note {i}",
                "content_text": f"Alien rocket hoax broadcast {i} mentioning {secret_token}.",
                "label": "fake",
            }
        )
    pd.DataFrame(rows).to_csv(path, index=False)
    return path


class TestSaveTaintAndRedaction(unittest.TestCase):
    def test_redact_samples_strips_raw_text_across_all_report_renderers(self) -> None:
        secret = "TOP_SECRET_DO_NOT_LEAK_999"
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)

            # 1. Preprocessing report
            profiles = [
                {
                    "source": "clinic_notes",
                    "before": {
                        "total_rows": 4,
                        "sampled_rows": 4,
                        "null_text_rows": 0,
                        "avg_word_count": 5.0,
                        "label_distribution": {"real": 2, "fake": 2},
                        "word_counts": [5, 5, 5, 5],
                        "column_info": [{"column": "content_text", "dtype": "object", "non_null": 4, "unique_values": 4}],
                        "sample_rows": [{"content_text": f"Private text {secret}", "label": "real"}],
                    },
                    "after": {
                        "total_rows": 4,
                        "sampled_rows": 4,
                        "null_text_rows": 0,
                        "avg_word_count": 4.0,
                        "label_distribution": {"real": 2, "fake": 2},
                        "word_counts": [4, 4, 4, 4],
                        "sample_rows": [{"content": f"private text {secret}", "label": "real"}],
                    },
                }
            ]
            prep_full = render_preprocessing_report(profiles, root / "prep_full").read_text(encoding="utf-8")
            prep_red = render_preprocessing_report(profiles, root / "prep_red", redact_samples=True).read_text(encoding="utf-8")
            self.assertIn(secret, prep_full)
            self.assertNotIn(secret, prep_red)
            self.assertIn("content_text", prep_red)  # column context kept

            # 2. Classification report
            cls_res = ClassificationRunResult(
                results_df=pd.DataFrame(
                    [
                        {
                            "model_id": "lr",
                            "model_name": "Logistic Regression",
                            "vectorizer": "TfidfVectorizer",
                            "cv_best_score": 0.85,
                            "train_f1_macro": 0.90,
                            "test_f1_macro": 0.84,
                            "test_accuracy": 0.85,
                            "f1_gap": -0.06,
                            "fit_seconds": 0.2,
                        }
                    ]
                ),
                failures_df=pd.DataFrame(
                    [{"model": "Tfidf_lr", "true_label": "real", "predicted_label": "fake", "text": f"Missed {secret}"}]
                ),
                label_classes=["fake", "real"],
                confusion_matrices={"Tfidf_lr": [[2, 0], [1, 1]]},
            )
            cls_full = render_classification_report(cls_res, ClassificationConfig(), 42, root / "cls_full").read_text(encoding="utf-8")
            cls_red = render_classification_report(
                cls_res, ClassificationConfig(), 42, root / "cls_red", redact_samples=True
            ).read_text(encoding="utf-8")
            self.assertIn(secret, cls_full)
            self.assertNotIn(secret, cls_red)
            self.assertIn("0.8400", cls_red)

            # 3. LLM report
            llm_res = LLMRunResult(
                metrics={
                    "task": "classification",
                    "mode": "encoder_classification",
                    "base_model": "tiny-bert",
                    "device_used": "cpu",
                    "test_f1_macro": 0.88,
                    "f1_gap": -0.02,
                    "trainable_pct": 1.0,
                    "trainable_params": 100,
                    "total_params": 10000,
                    "predict_ms_per_doc": 2.0,
                    "test_samples": 10,
                },
                failures_df=pd.DataFrame(
                    [{"model": "llm_enc", "true_label": "real", "predicted_label": "fake", "text": f"LLM miss {secret}"}]
                ),
            )
            llm_full = render_llm_report(llm_res, LLMConfig(), root / "llm_full").read_text(encoding="utf-8")
            llm_red = render_llm_report(llm_res, LLMConfig(), root / "llm_red", redact_samples=True).read_text(encoding="utf-8")
            self.assertIn(secret, llm_full)
            self.assertNotIn(secret, llm_red)
            self.assertIn("0.8800", llm_red)

            # 4. RAG report
            rag_res = RAGRunResult(
                metrics={
                    "embedding_backend": "tfidf",
                    "embedding_model": "tfidf",
                    "vector_store_backend": "numpy",
                    "retrieval_mode": "hybrid",
                    "top_k": 3,
                    "generator_backend": "extractive",
                    "total_chunks": 10,
                    "indexed_documents": 4,
                    "chunks_per_sec": 100.0,
                    "mean_recall_at_k": 0.9,
                    "mean_mrr": 0.8,
                    "mean_groundedness": 0.95,
                    "evaluated_queries": 1,
                    "eval_source": "custom",
                    "mean_retrieval_ms": 1.0,
                    "mean_generation_ms": 2.0,
                },
                chunk_stats={"total_chunks": 10},
                index_dir=None,
                query_results_df=pd.DataFrame(
                    [
                        {
                            "query_id": "Q1",
                            "question": f"Who is {secret}?",
                            "top_doc_id": "doc1",
                            "top_score": 0.9,
                            "recall_at_k": 1.0,
                            "mrr": 1.0,
                            "groundedness": 1.0,
                            "retrieval_ms": 1.0,
                            "generation_ms": 2.0,
                            "answer": f"Answer mentioning {secret}",
                        }
                    ]
                ),
            )
            rag_full = render_rag_report(rag_res, root / "rag_full").read_text(encoding="utf-8")
            rag_red = render_rag_report(rag_res, root / "rag_red", redact_samples=True).read_text(encoding="utf-8")
            self.assertIn(secret, rag_full)
            self.assertNotIn(secret, rag_red)
            self.assertIn("0.900", rag_red)

    def test_save_promotion_trusted_vs_taint_blocked_and_redacted_export(self) -> None:
        secret = "TOP_SECRET_PATIENT_42"
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            csv_path = _write_private_csv(root / "private_posts.csv", secret_token=secret, n_per_class=8)
            exp_dir = root / "experiments"
            trusted_dir = root / "saved_trusted"
            public_dir = root / "saved_public"

            def _make_wf(save_block: dict, *, redact: bool = False) -> Path:
                wf_dict = {
                    "name": "privacy_demo",
                    "runtime": {"experiments_dir": str(exp_dir), "n_jobs": 1, "device": "cpu", "random_state": 42},
                    "storage_roots": {
                        "trusted": {"path": str(trusted_dir), "allow_private": True},
                        "public": {"path": str(public_dir), "allow_private": False},
                    },
                    "jobs": {
                        "clean": {
                            "step": "preprocessing",
                            "redact_samples": redact,
                            "inputs": {"files": [{"path": str(csv_path), "private": True}]},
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
                        "train": {
                            "step": "classification",
                            "redact_samples": redact,
                            "inputs": {"data": {"from": "clean", "output": "corpus"}},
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
                        "merged": {
                            "step": "merge_reports",
                            "inputs": {
                                "reports": [
                                    {"from": "clean", "output": "report"},
                                    {"from": "train", "output": "report"},
                                ]
                            },
                        },
                    },
                    "save": save_block,
                }
                path = root / f"wf_{redact}_{'_'.join(save_block)}.yml"
                path.write_text(yaml.safe_dump(wf_dict, sort_keys=False), encoding="utf-8")
                return path

            # 1. Trusted root saves full unredacted artifacts & survives run/cache deletion
            wf_trusted = _make_wf(
                {
                    "best_model": {"from": "train", "output": "best_model", "to": "trusted"},
                    "report": {"from": "merged", "output": "report", "to": "trusted"},
                },
                redact=False,
            )
            res_trusted = run_workflow(wf_trusted)
            self.assertEqual(res_trusted["run_status"], "ok")
            self.assertTrue(res_trusted["jobs"]["clean"]["tainted"])
            self.assertTrue(res_trusted["jobs"]["train"]["tainted"])
            saved_model = Path(res_trusted["saved"]["best_model"]["destination"])
            saved_report = Path(res_trusted["saved"]["report"]["destination"])
            self.assertTrue(saved_model.is_file())
            self.assertTrue(saved_report.is_file())
            self.assertIn(secret.lower(), Path(res_trusted["jobs"]["clean"]["outputs"]["report"]).read_text(encoding="utf-8").lower())

            # Deleting runs/ and .cache/ must not break durable saved artifacts
            shutil.rmtree(exp_dir)
            self.assertTrue(saved_model.is_file())
            self.assertTrue(saved_report.is_file())

            # 2. Untrusted root BLOCKS unredacted tainted report -> YAM-SEC-001 + taint_blocked event
            wf_blocked = _make_wf(
                {"report": {"from": "merged", "output": "report", "to": "public"}},
                redact=False,
            )
            with self.assertRaises(StepExecutionError) as ctx_block:
                run_workflow(wf_blocked)
            self.assertEqual(ctx_block.exception.code, "YAM-SEC-001")
            self.assertFalse(public_dir.exists())
            st_blocked = summarize_run_events(exp_dir / "privacy_demo")
            self.assertTrue(any(e.get("code") == "YAM-SEC-001" for e in st_blocked["errors"]))

            # 3. Opt-in redact_samples=True allows exporting redacted merged report to public root (0 secrets!)
            wf_redacted = _make_wf(
                {"report": {"from": "merged", "output": "report", "to": "public"}},
                redact=True,
            )
            res_red = run_workflow(wf_redacted)
            self.assertEqual(res_red["run_status"], "ok")
            pub_report = Path(res_red["saved"]["report"]["destination"])
            self.assertTrue(pub_report.is_file())
            self.assertNotIn(secret.lower(), pub_report.read_text(encoding="utf-8").lower())
            self.assertNotIn(secret.lower(), Path(res_red["jobs"]["clean"]["outputs"]["report"]).read_text(encoding="utf-8").lower())

            # 4. Even with redact_samples=True, raw corpus is STILL tainted and blocked on untrusted root
            wf_corpus_blocked = _make_wf(
                {"corpus": {"from": "clean", "output": "corpus", "to": "public"}},
                redact=True,
            )
            with self.assertRaises(StepExecutionError) as ctx_corpus:
                run_workflow(wf_corpus_blocked)
            self.assertEqual(ctx_corpus.exception.code, "YAM-SEC-001")

    def test_overwatch_runtime_defense_blocks_ephemeral_and_colab_save_roots(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            sample = root / "report.html"
            sample.write_text("<html>ok</html>", encoding="utf-8")
            ev_log = EventLog(root / "events.jsonl", run_id="r1")
            ow = ArtifactOverwatch()
            with self.assertRaises(StepExecutionError) as ctx:
                ow.promote_saves(
                    workflow_name="demo",
                    run_id="r1",
                    save_rules={"r": SaveRuleConfig.model_validate({"from": "j1", "output": "report", "to": "colab"})},
                    storage_roots={"colab": StorageRootConfig(path=str(root / "cb"), ephemeral=True)},
                    produced_outputs={"j1": {"report": str(sample)}},
                    tainted_jobs=set(),
                    redacted_reports=set(),
                    event_log=ev_log,
                )
            self.assertEqual(ctx.exception.code, "YAM-SEC-001")


if __name__ == "__main__":
    unittest.main()
