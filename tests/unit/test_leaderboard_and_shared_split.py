"""Tests for unified job-keyed leaderboard.csv, shared split artifacts, and compare-runs (T0.5)."""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import yaml
from click.testing import CliRunner

from yamelias.cli.main import cli
from yamelias.cli.runner import run_pipeline
from yamelias.core.config import ClassificationConfig, PipelineConfig, RuntimeConfig
from yamelias.core.errors import ConfigError, DataError
from yamelias.core.leaderboard import (
    LEADERBOARD_COLUMNS,
    classification_leaderboard_rows,
    llm_leaderboard_rows,
    rag_leaderboard_rows,
    read_leaderboard_csv,
    write_leaderboard_csv,
)
from yamelias.core.manifest import sha256_dataframe, write_manifest
from yamelias.core.splitting import (
    build_split_from_artifact,
    load_split_artifact,
    save_split_artifact,
    split_corpus,
)
from yamelias.report.comparator import compare_runs


def _sample_corpus(rows_per_class: int = 12) -> pd.DataFrame:
    rows: list[dict[str, str]] = []
    for i in range(rows_per_class):
        rows.append(
            {
                "title": f"Real science update {i}",
                "content": f"Doctors at hospital study number {i} published verified trial data on vaccines.",
                "label": "real",
                "source_dataset": "src_a",
            }
        )
        rows.append(
            {
                "title": f"Fake rumor alert {i}",
                "content": f"Secret alien moon rocket hoax episode {i} claims gravity stopped working overnight.",
                "label": "fake",
                "source_dataset": "src_b",
            }
        )
    return pd.DataFrame(rows)


class TestLeaderboardAndSharedSplit(unittest.TestCase):
    def test_leaderboard_builders_and_csv_roundtrip(self) -> None:
        cls_df = pd.DataFrame(
            [
                {
                    "vectorizer": "TfidfVectorizer",
                    "model_id": "lr",
                    "model_name": "Logistic Regression",
                    "test_f1_macro": 0.91,
                    "test_accuracy": 0.92,
                    "fit_seconds": 0.45,
                }
            ]
        )
        ens_df = pd.DataFrame(
            [
                {
                    "ensemble_id": "soft_voting_top2",
                    "test_f1_macro": 0.93,
                    "test_accuracy": 0.94,
                    "fit_seconds": 0.80,
                }
            ]
        )
        rows = (
            classification_leaderboard_rows(cls_df, ens_df, job_id="classification", device="cpu", shared_split=True)
            + llm_leaderboard_rows(
                {
                    "task": "classification",
                    "mode": "encoder_classification",
                    "base_model": "tiny-bert",
                    "test_f1_macro": 0.88,
                    "test_accuracy": 0.89,
                    "train_seconds": 1.5,
                    "device_used": "cpu",
                },
                job_id="llm",
                shared_split=True,
            )
            + llm_leaderboard_rows(
                {
                    "task": "instruction_sft",
                    "mode": "causal_lora",
                    "base_model": "tiny-qwen",
                    "eval_loss": 0.42,
                    "eval_perplexity": 1.522,
                    "train_seconds": 3.2,
                    "device_used": "cuda",
                },
                job_id="llm_sft",
                shared_split=False,
            )
            + rag_leaderboard_rows(
                {
                    "retrieval_mode": "hybrid",
                    "generator_model": "extractive_sentence_ranker",
                    "mean_recall_at_k": 0.85,
                    "mean_mrr": 0.78,
                    "mean_groundedness": 0.90,
                    "index_build_seconds": 0.12,
                    "device_used": "cpu",
                },
                job_id="rag",
            )
        )

        with tempfile.TemporaryDirectory() as tmp:
            csv_path = write_leaderboard_csv(rows, Path(tmp) / "leaderboard.csv")
            loaded = read_leaderboard_csv(csv_path)
            self.assertEqual(tuple(loaded.columns), LEADERBOARD_COLUMNS)
            self.assertEqual(len(loaded), 5)

            by_key = {(r["job_id"], r["entry_id"]): r for r in loaded.to_dict(orient="records")}
            self.assertEqual(by_key[("classification", "TfidfVectorizer:lr")]["primary_metric"], "test_f1_macro")
            self.assertAlmostEqual(by_key[("classification", "soft_voting_top2")]["primary_score"], 0.93)
            self.assertTrue(bool(by_key[("classification", "TfidfVectorizer:lr")]["shared_split"]))
            self.assertEqual(by_key[("llm", "classification")]["primary_metric"], "test_f1_macro")
            self.assertEqual(by_key[("llm_sft", "instruction_sft")]["primary_metric"], "eval_loss")
            self.assertAlmostEqual(by_key[("llm_sft", "instruction_sft")]["eval_perplexity"], 1.522)
            self.assertEqual(by_key[("rag", "rag")]["primary_metric"], "mean_recall_at_k")
            self.assertAlmostEqual(by_key[("rag", "rag")]["mean_groundedness"], 0.90)

            bad = Path(tmp) / "corrupt.csv"
            bad.write_bytes(b"\xff\xfe\x00\x00")
            with self.assertRaises(DataError) as ctx:
                read_leaderboard_csv(bad)
            self.assertEqual(ctx.exception.code, "YAM-DAT-007")

    def test_shared_split_artifact_roundtrip_and_guards(self) -> None:
        df = _sample_corpus()
        cfg = ClassificationConfig(test_size=0.25, balance_strategy="none")
        orig = split_corpus(df, cfg, random_state=42)
        digest = sha256_dataframe(df)

        with tempfile.TemporaryDirectory() as tmp:
            artifact_path = save_split_artifact(
                orig,
                Path(tmp) / "shared_split.json",
                input_hash=digest,
                strategy=cfg.split.strategy,
                random_state=42,
                text_columns={
                    "title_column": cfg.title_column,
                    "content_column": cfg.content_column,
                    "label_column": cfg.label_column,
                },
            )
            payload = load_split_artifact(artifact_path)
            rebuilt = build_split_from_artifact(
                df,
                payload,
                title_column=cfg.title_column,
                content_column=cfg.content_column,
                label_column=cfg.label_column,
                min_class_samples=cfg.min_class_samples,
                expected_input_hash=digest,
            )
            self.assertEqual(rebuilt.train_indices.tolist(), orig.train_indices.tolist())
            self.assertEqual(rebuilt.test_indices.tolist(), orig.test_indices.tolist())
            self.assertEqual(rebuilt.x_train.tolist(), orig.x_train.tolist())
            self.assertEqual(rebuilt.x_test.tolist(), orig.x_test.tolist())
            self.assertEqual(rebuilt.y_train.tolist(), orig.y_train.tolist())
            self.assertEqual(rebuilt.y_test.tolist(), orig.y_test.tolist())
            self.assertEqual(rebuilt.label_encoder.classes_.tolist(), orig.label_encoder.classes_.tolist())

            # Hash mismatch rejected
            with self.assertRaises(DataError) as ctx_hash:
                build_split_from_artifact(
                    df,
                    payload,
                    title_column=cfg.title_column,
                    content_column=cfg.content_column,
                    label_column=cfg.label_column,
                    expected_input_hash="deadbeef",
                )
            self.assertEqual(ctx_hash.exception.code, "YAM-DAT-007")

            # Overlapping indices rejected
            bad_overlap = dict(payload, test_indices=[payload["train_indices"][0], *payload["test_indices"]])
            with self.assertRaises(DataError) as ctx_overlap:
                build_split_from_artifact(
                    df,
                    bad_overlap,
                    title_column=cfg.title_column,
                    content_column=cfg.content_column,
                    label_column=cfg.label_column,
                )
            self.assertEqual(ctx_overlap.exception.code, "YAM-DAT-004")

            # Out-of-bounds index rejected
            bad_oob = dict(payload, test_indices=[9999])
            with self.assertRaises(DataError) as ctx_oob:
                build_split_from_artifact(
                    df,
                    bad_oob,
                    title_column=cfg.title_column,
                    content_column=cfg.content_column,
                    label_column=cfg.label_column,
                )
            self.assertEqual(ctx_oob.exception.code, "YAM-DAT-007")

    def test_run_pipeline_writes_job_keyed_leaderboard_and_shared_split(self) -> None:
        df = _sample_corpus(rows_per_class=10)
        seen_llm_splits: list[tuple[list[int], list[int]]] = []

        def fake_llm_backend(*, split: Any, **_kwargs: Any) -> dict[str, Any]:
            seen_llm_splits.append((split.train_indices.tolist(), split.test_indices.tolist()))
            return {
                "y_train_pred": split.y_train.tolist(),
                "y_test_pred": split.y_test.tolist(),
                "train_seconds": 0.25,
                "eval_seconds": 0.05,
                "train_subword_tokens": 120,
                "eval_subword_tokens": 40,
            }

        def fake_embed(texts: list[str]) -> np.ndarray:
            vecs = []
            for idx, txt in enumerate(texts):
                low = txt.lower()
                vecs.append([1.0 if "vaccine" in low else 0.1, 1.0 if "alien" in low else 0.1, (idx % 3) * 0.01])
            return np.asarray(vecs, dtype=np.float32)

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            corpus_path = root / "corpus.parquet"
            df.to_parquet(corpus_path, index=False)

            cfg_dict = {
                "runtime": {
                    "experiments_dir": str(root / "exp"),
                    "n_jobs": 1,
                    "device": "cpu",
                    "random_state": 42,
                    "shared_split": True,
                },
                "storage": {"backend": "parquet", "path": str(corpus_path)},
                "preprocessing": {"enabled": False},
                "wordclouds": {"enabled": False},
                "classification": {
                    "enabled": True,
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
                "llm": {
                    "enabled": True,
                    "task": "classification",
                    "mode": "encoder_classification",
                    "base_model": "tiny-bert",
                    "test_size": 0.4,  # intentionally different; shared_split should override it
                    "balance_strategy": "none",
                },
                "rag": {
                    "enabled": True,
                    "chunking": {"chunk_size": 200, "chunk_overlap": 20},
                    "vector_store": {"persist": False},
                    "retrieval": {"mode": "hybrid", "top_k": 2},
                    "evaluation": {
                        "queries": [
                            {
                                "question": "What did hospital doctors publish?",
                                "expected_keywords": ["vaccine"],
                            }
                        ]
                    },
                },
            }
            cfg_path = root / "pipeline.yml"
            cfg_path.write_text(yaml.safe_dump(cfg_dict), encoding="utf-8")

            summary = run_pipeline(
                cfg_path,
                llm_backend_fn=fake_llm_backend,
                rag_embed_fn=fake_embed,
            )
            run_dir = Path(summary["run_dir"])
            lb_path = Path(summary["leaderboard"])
            split_path = Path(summary["shared_split"])
            self.assertTrue(lb_path.is_file())
            self.assertTrue(split_path.is_file())

            manifest = json.loads((run_dir / "manifest.json").read_text(encoding="utf-8"))
            self.assertIn("leaderboard", manifest["artifacts"])
            self.assertIn("shared_split", manifest["artifacts"])

            # Verify LLM received the exact shared split persisted in shared_split.json
            split_payload = load_split_artifact(split_path)
            self.assertEqual(len(seen_llm_splits), 1)
            self.assertEqual(seen_llm_splits[0][0], split_payload["train_indices"])
            self.assertEqual(seen_llm_splits[0][1], split_payload["test_indices"])

            lb = read_leaderboard_csv(lb_path)
            self.assertEqual(set(lb["job_id"]), {"classification", "llm", "rag"})
            llm_row = lb.loc[lb["job_id"] == "llm"].iloc[0]
            self.assertTrue(bool(llm_row["shared_split"]))
            self.assertAlmostEqual(float(llm_row["test_f1_macro"]), 1.0)

            # Default shared_split=False does not write shared_split.json but still writes leaderboard.csv
            cfg_dict["runtime"]["shared_split"] = False
            cfg_path2 = root / "pipeline_no_shared.yml"
            cfg_path2.write_text(yaml.safe_dump(cfg_dict), encoding="utf-8")
            summary2 = run_pipeline(
                cfg_path2,
                llm_backend_fn=fake_llm_backend,
                rag_embed_fn=fake_embed,
            )
            self.assertNotIn("shared_split", summary2)
            self.assertFalse((Path(summary2["run_dir"]) / "shared_split.json").exists())
            self.assertTrue(Path(summary2["leaderboard"]).is_file())
            # LLM used its own test_size=0.4 (8 test rows instead of 5)
            self.assertEqual(len(seen_llm_splits[-1][1]), 8)

    def test_shared_split_rejects_mismatched_columns(self) -> None:
        df = _sample_corpus(rows_per_class=6)
        df["alt_label"] = df["label"]
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            corpus_path = root / "corpus.parquet"
            df.to_parquet(corpus_path, index=False)
            cfg_path = root / "bad_shared.yml"
            cfg_path.write_text(
                yaml.safe_dump(
                    {
                        "runtime": {
                            "experiments_dir": str(root / "exp"),
                            "n_jobs": 1,
                            "device": "cpu",
                            "shared_split": True,
                        },
                        "storage": {"backend": "parquet", "path": str(corpus_path)},
                        "preprocessing": {"enabled": False},
                        "wordclouds": {"enabled": False},
                        "classification": {"enabled": True, "label_column": "label"},
                        "llm": {"enabled": True, "task": "classification", "label_column": "alt_label"},
                    }
                ),
                encoding="utf-8",
            )
            with self.assertRaises(ConfigError) as ctx:
                run_pipeline(cfg_path)
            self.assertEqual(ctx.exception.code, "YAM-CFG-013")

    def test_shared_split_rejects_mismatched_split_policy_and_records_effective_llm_meta(self) -> None:
        df = _sample_corpus(rows_per_class=10)
        df["published_at"] = pd.date_range("2025-01-01", periods=len(df), freq="D").astype(str)

        def fake_llm_backend(*, split: Any, **_kwargs: Any) -> dict[str, Any]:
            return {
                "y_train_pred": split.y_train.tolist(),
                "y_test_pred": split.y_test.tolist(),
                "train_seconds": 0.1,
                "eval_seconds": 0.02,
                "train_subword_tokens": 50,
                "eval_subword_tokens": 20,
            }

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            corpus_path = root / "corpus.parquet"
            df.to_parquet(corpus_path, index=False)

            # Stratified classification + temporal LLM under shared_split must fail fast
            mismatch_path = root / "mismatch_policy.yml"
            mismatch_path.write_text(
                yaml.safe_dump(
                    {
                        "runtime": {
                            "experiments_dir": str(root / "exp"),
                            "n_jobs": 1,
                            "device": "cpu",
                            "shared_split": True,
                        },
                        "storage": {"backend": "parquet", "path": str(corpus_path)},
                        "preprocessing": {"enabled": False},
                        "wordclouds": {"enabled": False},
                        "classification": {"enabled": True, "split": {"strategy": "stratified"}},
                        "llm": {
                            "enabled": True,
                            "task": "classification",
                            "split": {"strategy": "temporal", "date_column": "published_at"},
                        },
                    }
                ),
                encoding="utf-8",
            )
            with self.assertRaises(ConfigError) as ctx:
                run_pipeline(mismatch_path, llm_backend_fn=fake_llm_backend)
            self.assertEqual(ctx.exception.code, "YAM-CFG-013")

            # Aligned strategy with different test_size records effective split in llm_meta.json
            aligned_path = root / "aligned.yml"
            aligned_path.write_text(
                yaml.safe_dump(
                    {
                        "runtime": {
                            "experiments_dir": str(root / "exp2"),
                            "n_jobs": 1,
                            "device": "cpu",
                            "shared_split": True,
                        },
                        "storage": {"backend": "parquet", "path": str(corpus_path)},
                        "preprocessing": {"enabled": False},
                        "wordclouds": {"enabled": False},
                        "classification": {
                            "enabled": True,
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
                        "llm": {
                            "enabled": True,
                            "task": "classification",
                            "mode": "encoder_classification",
                            "base_model": "tiny-bert",
                            "test_size": 0.4,
                            "balance_strategy": "none",
                        },
                    }
                ),
                encoding="utf-8",
            )
            summary = run_pipeline(aligned_path, llm_backend_fn=fake_llm_backend)
            llm_meta = json.loads((Path(summary["run_dir"]) / "llm" / "llm_meta.json").read_text(encoding="utf-8"))
            self.assertIn("shared_split", llm_meta)
            self.assertEqual(llm_meta["shared_split"]["source"], "classification")
            self.assertAlmostEqual(llm_meta["shared_split"]["test_size"], 0.25)

    def test_shared_split_artifact_uses_saved_min_class_samples_and_checks_dropped_classes(self) -> None:
        df = _sample_corpus(rows_per_class=8)
        df = pd.concat(
            [
                pd.DataFrame(
                    [{"title": "Rare 0", "content": "Unique satire outlier post zero", "label": "satire", "source_dataset": "s"}]
                ),
                df,
            ],
            ignore_index=True,
        )
        cfg = ClassificationConfig(test_size=0.25, balance_strategy="none", min_class_samples=2)
        orig = split_corpus(df, cfg, random_state=42)

        with tempfile.TemporaryDirectory() as tmp:
            artifact_path = save_split_artifact(
                orig,
                Path(tmp) / "shared_split.json",
                strategy=cfg.split.strategy,
                balance_scope=cfg.balance_scope,
                min_class_samples=cfg.min_class_samples,
                random_state=42,
            )
            payload = load_split_artifact(artifact_path)
            # Reload without passing min_class_samples uses saved value and matches exact test rows
            rebuilt = build_split_from_artifact(
                df,
                payload,
                title_column=cfg.title_column,
                content_column=cfg.content_column,
                label_column=cfg.label_column,
            )
            self.assertEqual(rebuilt.x_test.tolist(), orig.x_test.tolist())

            # Passing conflicting min_class_samples=1 fails cleanly instead of silently shifting indices
            with self.assertRaises(DataError) as ctx:
                build_split_from_artifact(
                    df,
                    payload,
                    title_column=cfg.title_column,
                    content_column=cfg.content_column,
                    label_column=cfg.label_column,
                    min_class_samples=1,
                )
            self.assertEqual(ctx.exception.code, "YAM-DAT-007")

    def test_compare_runs_consumes_unified_leaderboard_and_cli_json(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            run_a = root / "run_a"
            run_b = root / "run_b"
            run_a.mkdir()
            run_b.mkdir()

            write_manifest(run_a, config=PipelineConfig(runtime=RuntimeConfig(n_jobs=1)), input_hash="h1")
            write_manifest(run_b, config=PipelineConfig(runtime=RuntimeConfig(n_jobs=2)), input_hash="h1")

            write_leaderboard_csv(
                llm_leaderboard_rows(
                    {
                        "task": "classification",
                        "mode": "encoder_classification",
                        "base_model": "tiny-bert-v1",
                        "test_f1_macro": 0.80,
                        "test_accuracy": 0.81,
                        "train_seconds": 10.0,
                        "device_used": "cpu",
                    },
                    job_id="llm",
                )
                + rag_leaderboard_rows(
                    {
                        "retrieval_mode": "hybrid",
                        "generator_model": "extractive",
                        "mean_recall_at_k": 0.70,
                        "mean_mrr": 0.65,
                        "mean_groundedness": 0.80,
                        "index_build_seconds": 0.5,
                        "device_used": "cpu",
                    },
                    job_id="rag",
                ),
                run_a / "leaderboard.csv",
            )
            write_leaderboard_csv(
                llm_leaderboard_rows(
                    {
                        "task": "classification",
                        "mode": "encoder_classification",
                        "base_model": "tiny-bert-v2",
                        "test_f1_macro": 0.87,
                        "test_accuracy": 0.88,
                        "train_seconds": 8.0,
                        "device_used": "cpu",
                    },
                    job_id="llm",
                )
                + rag_leaderboard_rows(
                    {
                        "retrieval_mode": "hybrid",
                        "generator_model": "extractive",
                        "mean_recall_at_k": 0.85,
                        "mean_mrr": 0.80,
                        "mean_groundedness": 0.90,
                        "index_build_seconds": 0.4,
                        "device_used": "cpu",
                    },
                    job_id="rag",
                ),
                run_b / "leaderboard.csv",
            )

            res = compare_runs(run_a, run_b, output_dir=root / "cmp")
            self.assertEqual(len(res.leaderboard_rows), 2)
            llm_cmp = next(r for r in res.leaderboard_rows if r["job_id"] == "llm")
            self.assertEqual(llm_cmp["status"], "both")
            self.assertEqual(llm_cmp["score_delta"], "+0.0700")
            self.assertEqual(llm_cmp["f1_delta"], "+0.0700")
            rag_cmp = next(r for r in res.leaderboard_rows if r["job_id"] == "rag")
            self.assertEqual(rag_cmp["score_delta"], "+0.1500")

            payload = json.loads(res.json_path.read_text(encoding="utf-8"))
            self.assertEqual(len(payload["leaderboard_rows"]), 2)
            self.assertAlmostEqual(payload["best_f1_a"], 0.80)
            self.assertAlmostEqual(payload["best_f1_b"], 0.87)

            html_text = res.html_path.read_text(encoding="utf-8")
            self.assertIn("Unified Leaderboard", html_text)

            runner = CliRunner()
            out = runner.invoke(
                cli,
                ["compare-runs", str(run_a), str(run_b), "--output-dir", str(root / "cmp_cli"), "--json"],
            )
            self.assertEqual(out.exit_code, 0, out.output)
            cli_payload = json.loads(out.stdout)
            self.assertEqual(cli_payload["leaderboard_rows"], 2)

            # Corrupt leaderboard.csv raises YAM-DAT-007
            (run_b / "leaderboard.csv").write_bytes(b"\xff\xfe\x00\x00")
            with self.assertRaises(DataError) as ctx:
                compare_runs(run_a, run_b, output_dir=root / "cmp_err")
            self.assertEqual(ctx.exception.code, "YAM-DAT-007")


if __name__ == "__main__":
    unittest.main()
