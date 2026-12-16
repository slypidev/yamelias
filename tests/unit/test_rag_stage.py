"""Unit and integration tests for Phase 5 RAG stage, vector store, generators, CLI, and security guards."""

from __future__ import annotations

import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np
import pandas as pd
import yaml
from click.testing import CliRunner
from pydantic import ValidationError

from yamelias.cli.main import cli
from yamelias.cli.runner import run_pipeline
from yamelias.colab.runner import ColabStepRunner
from yamelias.core.config import (
    LLMConfig,
    RAGChunkingConfig,
    RAGConfig,
    RAGEmbeddingConfig,
    RAGGeneratorConfig,
    RAGRerankerConfig,
    RAGRetrievalConfig,
    RAGVectorStoreConfig,
    load_and_validate_config,
)
from yamelias.core.errors import ConfigError, DataError, StepExecutionError
from yamelias.rag.chunker import chunk_corpus, chunk_text
from yamelias.rag.generator import build_rag_prompt, generate_answer
from yamelias.rag.pipeline import query_rag_index
from yamelias.rag.store import LocalVectorStore
from yamelias.report.engine import merge_reports


def _sample_corpus_df() -> pd.DataFrame:
    return pd.DataFrame(
        [
            {
                "doc_id": "covid_vaccine",
                "title": "mRNA COVID-19 Vaccine Clinical Efficacy",
                "content": (
                    "Clinical trials demonstrated that mRNA COVID-19 vaccines significantly reduce severe "
                    "hospitalization and mortality across adult populations. Cold-chain storage and two-dose "
                    "schedules were monitored closely by independent safety boards."
                ),
                "label": "real",
            },
            {
                "doc_id": "steam_indie",
                "title": "Hades Roguelike Combat Loop Review",
                "content": (
                    "Players praise Hades for its responsive isometric combat, dynamic boon synergies, "
                    "and reactive voice acting that rewards repeated escape attempts through the Underworld."
                ),
                "label": "recommended",
            },
            {
                "doc_id": "hoax_garlic",
                "title": "Viral Garlic Cure Claim Debunked",
                "content": (
                    "Public health agencies clarified that eating raw garlic does not cure coronavirus "
                    "infections, debunking viral social media chains shared across messaging apps."
                ),
                "label": "fake",
            },
            {
                "doc_id": "gpu_quant",
                "title": "Four-Bit QLoRA Quantization Memory Savings",
                "content": (
                    "QLoRA combines NormalFloat4 quantization with double quantization and paged optimizers "
                    "to fine-tune large causal language models inside a single 16GB consumer GPU."
                ),
                "label": "tech",
            },
        ]
    )


class TestRAGConfigAndSecurity(unittest.TestCase):
    def test_rag_config_rejects_invalid_chunk_rerank_and_store_combos(self) -> None:
        with self.assertRaises(ValidationError):
            RAGChunkingConfig(chunk_size=100, chunk_overlap=100)

        with self.assertRaises(ValidationError):
            RAGRetrievalConfig(
                top_k=10,
                reranker=RAGRerankerConfig(enabled=True, candidate_k=5),
            )

        with self.assertRaises(ValidationError):
            RAGConfig(
                embedding=RAGEmbeddingConfig(backend="tfidf"),
                vector_store=RAGVectorStoreConfig(backend="faiss"),
            )

        with self.assertRaises(ValidationError):
            RAGGeneratorConfig(backend="openai_compatible", api_base_url="file:///etc/passwd")

    def test_secret_tokens_are_rejected_and_never_echoed_including_short_tokens_and_cause(self) -> None:
        secret_cases = [
            ("rag", "api_key_env", "sk-proj-SecretKey1234567890"),
            ("rag", "api_key_env", "AIzaSySecretKey1234567890"),
            ("rag", "hf_token_env", "hf_AbCdEfGhIjKlMnOpQrStUvWxYz012345"),
            ("llm", "hf_token_env", "hf_abcdefghijklm12"),
        ]
        for section, field, secret_val in secret_cases:
            if section == "llm":
                with self.assertRaises(ValidationError) as direct_ctx:
                    LLMConfig(hf_token_env=secret_val)
                self.assertNotIn(secret_val, str(direct_ctx.exception))
                raw_cfg = {"llm": {"enabled": True, field: secret_val}}
            else:
                with self.assertRaises(ValidationError) as direct_ctx:
                    RAGGeneratorConfig(**{field: secret_val})
                self.assertNotIn(secret_val, str(direct_ctx.exception))
                raw_cfg = {"rag": {"enabled": True, "generator": {field: secret_val}}}

            with tempfile.TemporaryDirectory() as tmp:
                cfg_path = Path(tmp) / "bad.yml"
                cfg_path.write_text(yaml.safe_dump(raw_cfg), encoding="utf-8")
                with self.assertRaises(ConfigError) as cfg_ctx:
                    load_and_validate_config(cfg_path)
                self.assertNotIn(secret_val, str(cfg_ctx.exception))
                self.assertIsNone(cfg_ctx.exception.__cause__)

    def test_literal_api_key_field_in_yaml_blocked(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            cfg_path = Path(tmp) / "literal_key.yml"
            cfg_path.write_text(
                yaml.safe_dump({"rag": {"enabled": True, "api_key": "sk-literal-secret"}}),
                encoding="utf-8",
            )
            with self.assertRaises(ConfigError) as ctx:
                load_and_validate_config(cfg_path)
            self.assertEqual(ctx.exception.code, "YAM-CFG-003")
            self.assertNotIn("sk-literal-secret", str(ctx.exception))


class TestRAGChunkerAndVectorStore(unittest.TestCase):
    def test_chunk_strategies_overlap_and_duplicate_doc_ids(self) -> None:
        long_text = " ".join(f"Sentence number {i} explains NLP systems cleanly." for i in range(40))
        for strategy in ("words", "sentences", "characters"):
            size = 25 if strategy != "characters" else 180
            overlap = 5 if strategy != "characters" else 30
            pieces = chunk_text(
                long_text,
                RAGChunkingConfig(strategy=strategy, chunk_size=size, chunk_overlap=overlap),
            )
            self.assertGreater(len(pieces), 1, f"Expected multiple chunks for strategy={strategy}")

        df = pd.DataFrame(
            [
                {"doc_id": "dup", "title": "First", "content": "Short tweet.", "label": "a"},
                {"doc_id": "dup", "title": "Second", "content": "Another short note.", "label": "b"},
                {"doc_id": "empty", "title": "", "content": "   ", "label": "c"},
            ]
        )
        chunks, stats = chunk_corpus(df, RAGConfig(id_column="doc_id"))
        self.assertEqual(len(chunks), 2)
        self.assertEqual(len({c.chunk_id for c in chunks}), 2)
        self.assertEqual(stats["skipped_empty_documents"], 1)

        with self.assertRaises(DataError) as ctx:
            chunk_corpus(pd.DataFrame([{"content": "   "}]), RAGConfig())
        self.assertEqual(ctx.exception.code, "YAM-DAT-006")

    def test_zero_pickle_tfidf_store_roundtrip_hybrid_and_reranker(self) -> None:
        df = _sample_corpus_df()
        rag_cfg = RAGConfig(id_column="doc_id")
        chunks, _ = chunk_corpus(df, rag_cfg)
        store, stats = LocalVectorStore.build(
            chunks,
            embed_cfg=rag_cfg.embedding,
            store_cfg=rag_cfg.vector_store,
            requested_device="cpu",
        )
        self.assertGreater(stats["embedding_dim"], 10)

        with tempfile.TemporaryDirectory() as tmp:
            idx_dir = Path(tmp) / "index"
            hashes = store.save(idx_dir)
            self.assertIn("tfidf_vocab.json", hashes)
            self.assertIn("tfidf_matrix.npz", hashes)
            self.assertFalse(any(p.suffix in {".pkl", ".joblib"} for p in idx_dir.iterdir()))

            reloaded = LocalVectorStore.load(idx_dir, requested_device="cpu")
            for mode in ("dense", "lexical", "hybrid"):
                hits, ms = reloaded.search("mRNA COVID vaccine hospitalization", mode=mode, top_k=2)
                self.assertGreaterEqual(ms, 0.0)
                self.assertEqual(hits[0].chunk.doc_id, "covid_vaccine", f"Wrong rank-1 for mode={mode}")

            # Verify reranker reverses ordering when custom rerank_fn prefers another chunk.
            reranked, _ = reloaded.search(
                "roguelike combat",
                mode="hybrid",
                top_k=2,
                reranker_cfg=RAGRerankerConfig(enabled=True, candidate_k=4),
                rerank_fn=lambda q, texts: [10.0 if "QLoRA" in t else 0.1 for t in texts],
            )
            self.assertEqual(reranked[0].chunk.doc_id, "gpu_quant")
            self.assertIn("+rerank", reranked[0].source)

    def test_missing_optional_faiss_raises_dependency_error(self) -> None:
        df = _sample_corpus_df()
        chunks, _ = chunk_corpus(df, RAGConfig(id_column="doc_id"))
        fake_embed = lambda texts: np.ones((len(texts), 8), dtype=np.float32)
        with mock.patch.dict("sys.modules", {"faiss": None}):
            with self.assertRaises(StepExecutionError) as ctx:
                LocalVectorStore.build(
                    chunks,
                    embed_cfg=RAGEmbeddingConfig(backend="sentence_transformers"),
                    store_cfg=RAGVectorStoreConfig(backend="faiss"),
                    requested_device="cpu",
                    embed_fn=fake_embed,
                )
        self.assertEqual(ctx.exception.code, "YAM-RUN-013")


class TestRAGGeneratorsAndEndToEnd(unittest.TestCase):
    def test_build_rag_prompt_preserves_question_under_tight_context_budget(self) -> None:
        df = _sample_corpus_df()
        chunks, _ = chunk_corpus(df, RAGConfig(id_column="doc_id"))
        store, _ = LocalVectorStore.build(
            chunks,
            embed_cfg=RAGEmbeddingConfig(backend="tfidf"),
            store_cfg=RAGVectorStoreConfig(backend="numpy"),
            requested_device="cpu",
        )
        hits, _ = store.search("QLoRA quantization", mode="dense", top_k=4)
        _, user_msg = build_rag_prompt(
            "How does QLoRA save GPU memory?",
            hits,
            system_prompt="Be concise.",
            max_context_chars=220,
        )
        self.assertIn("Question: How does QLoRA save GPU memory?", user_msg)
        self.assertTrue(user_msg.endswith("Answer:"))

    def test_openai_compatible_generator_uses_env_key_and_parses_response(self) -> None:
        df = _sample_corpus_df()
        chunks, _ = chunk_corpus(df, RAGConfig(id_column="doc_id"))
        store, _ = LocalVectorStore.build(
            chunks,
            embed_cfg=RAGEmbeddingConfig(backend="tfidf"),
            store_cfg=RAGVectorStoreConfig(backend="numpy"),
            requested_device="cpu",
        )
        hits, _ = store.search("QLoRA quantization", mode="dense", top_k=2)

        gen_cfg = RAGGeneratorConfig(
            backend="openai_compatible",
            model_name="gpt-test",
            api_base_url="https://api.example.test/v1",
            api_key_env="TEST_RAG_API_KEY",
        )

        # Missing env var must fail loudly with YAM-CFG-002.
        with mock.patch.dict(os.environ, {}, clear=False):
            os.environ.pop("TEST_RAG_API_KEY", None)
            with self.assertRaises(ConfigError) as missing_ctx:
                generate_answer("What is QLoRA?", hits, gen_cfg=gen_cfg)
            self.assertEqual(missing_ctx.exception.code, "YAM-CFG-002")

        captured_headers: dict[str, str] = {}

        class _FakeResp:
            def __enter__(self) -> _FakeResp:
                return self

            def __exit__(self, *args: object) -> None:
                return None

            def read(self) -> bytes:
                return json.dumps(
                    {
                        "choices": [{"message": {"content": "QLoRA uses NormalFloat4 quantization [1]."}}],
                        "usage": {"prompt_tokens": 42, "completion_tokens": 11},
                    }
                ).encode("utf-8")

        def _fake_urlopen(req, timeout=60.0):
            captured_headers.update(dict(req.header_items()))
            return _FakeResp()

        with mock.patch.dict(os.environ, {"TEST_RAG_API_KEY": "ephemeral-secret-999"}):
            with mock.patch("urllib.request.urlopen", side_effect=_fake_urlopen):
                out = generate_answer("What is QLoRA?", hits, gen_cfg=gen_cfg)

        self.assertEqual(captured_headers.get("Authorization"), "Bearer ephemeral-secret-999")
        self.assertIn("NormalFloat4", out.answer)
        self.assertEqual(out.citations, [1])
        self.assertEqual(out.output_tokens, 11)
        self.assertGreater(out.decode_tokens_per_sec or 0.0, 0.0)

    def test_full_pipeline_rag_stage_report_benchmark_cli_query_and_colab_pack(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            corpus_path = root / "corpus.parquet"
            _sample_corpus_df().to_parquet(corpus_path, index=False)

            cfg_dict = {
                "runtime": {
                    "n_jobs": 1,
                    "device": "cpu",
                    "experiments_dir": str(root / "experiments"),
                    "benchmark": True,
                },
                "storage": {"backend": "parquet", "path": str(corpus_path), "write_mode": "replace"},
                "colab": {
                    "repo_url": "https://github.com/example/yamelias.git",
                    "branch": "main",
                    "drive_root": "MyDrive/yamelias",
                },
                "rag": {
                    "enabled": True,
                    "id_column": "doc_id",
                    "retrieval": {"mode": "hybrid", "top_k": 2},
                    "evaluation": {
                        "enabled": True,
                        "queries": [
                            {
                                "question": "Does garlic cure coronavirus infections?",
                                "expected_doc_ids": ["hoax_garlic"],
                                "expected_keywords": ["garlic", "debunking"],
                                "reference_answer": "Raw garlic does not cure coronavirus infections.",
                            },
                            {
                                "question": "How does QLoRA fit large models in 16GB GPU?",
                                "expected_doc_ids": ["gpu_quant"],
                                "expected_keywords": ["NormalFloat4", "16GB"],
                            },
                        ],
                    },
                },
            }
            cfg_path = root / "rag.yml"
            cfg_path.write_text(yaml.safe_dump(cfg_dict, sort_keys=False), encoding="utf-8")

            summary = run_pipeline(cfg_path, only_stage="rag")
            self.assertIn("rag_index_dir", summary)
            self.assertIn("rag_metrics", summary)
            self.assertEqual(summary["rag_metrics"]["eval_source"], "configured_queries")
            self.assertEqual(summary["rag_metrics"]["mean_recall_at_k"], 1.0)
            self.assertEqual(summary["rag_metrics"]["mean_mrr"], 1.0)
            self.assertGreater(summary["rag_metrics"]["mean_groundedness"], 0.7)

            # Report + merged viewer badge
            rag_reports = [p for p in summary["reports"] if Path(p).parent.name == "rag"]
            self.assertEqual(len(rag_reports), 1)
            rag_html = Path(rag_reports[0]).read_text(encoding="utf-8")
            self.assertIn("RAG Evaluation Report", rag_html)
            self.assertIn("RAG Latency Breakdown", rag_html)

            merged = merge_reports([rag_reports[0]], output_dir=root / "merged")
            self.assertIn("RAG evaluation", merged.read_text(encoding="utf-8"))

            # Manifest & Benchmark wiring
            manifest = json.loads(Path(summary["manifest"]).read_text(encoding="utf-8"))
            self.assertTrue(any(k.startswith("rag:index/") for k in manifest["artifacts"]))
            bench = json.loads(Path(summary["benchmark"]).read_text(encoding="utf-8"))
            self.assertTrue(any(s["stage"] == "rag" for s in bench["stages"]))

            # CLI interactive query against persisted index
            runner = CliRunner()
            res = runner.invoke(
                cli,
                [
                    "rag",
                    "query",
                    "--index",
                    summary["rag_index_dir"],
                    "--question",
                    "Hades roguelike combat",
                    "--mode",
                    "hybrid",
                    "--top-k",
                    "2",
                    "--json",
                ],
            )
            self.assertEqual(res.exit_code, 0, res.output)
            payload = json.loads(res.output)
            self.assertEqual(payload["retrieved_chunks"][0]["doc_id"], "steam_indie")

            # Also verify auto_self_retrieval when queries list is empty
            cfg_dict["rag"]["evaluation"]["queries"] = []
            cfg_dict["rag"]["evaluation"]["auto_sample_queries"] = 3
            auto_cfg = root / "rag_auto.yml"
            auto_cfg.write_text(yaml.safe_dump(cfg_dict, sort_keys=False), encoding="utf-8")
            auto_summary = run_pipeline(auto_cfg, only_stage="rag", benchmark=False)
            self.assertEqual(auto_summary["rag_metrics"]["eval_source"], "auto_self_retrieval")
            self.assertEqual(auto_summary["rag_metrics"]["evaluated_queries"], 3)
            self.assertGreaterEqual(auto_summary["rag_metrics"]["mean_recall_at_k"], 0.9)

            # Colab pack for rag stage auto-adds [rag] extra
            bundle = ColabStepRunner().pack_step_bundle(cfg_path, stage="rag", output_dir=root / "colab_rag")
            nb = json.loads(bundle.notebook_path.read_text(encoding="utf-8"))
            nb_src = "\n".join("".join(cell["source"]) for cell in nb["cells"])
            self.assertIn("rag", nb_src)
            self.assertIn("'--only', 'rag'", nb_src)

            # query_rag_index direct helper check
            q_res = query_rag_index(summary["rag_index_dir"], "mRNA vaccine efficacy", top_k=2)
            self.assertEqual(q_res.retrieved_chunks[0]["doc_id"], "covid_vaccine")


if __name__ == "__main__":
    unittest.main()
