"""Regression tests for pre-Colab GPU/Colab/Chroma/VRAM/badge/token hardening fixes."""

from __future__ import annotations

import os
import sys
import tempfile
import types
import unittest
from pathlib import Path
from unittest import mock

import joblib
import numpy as np
import pandas as pd
from pydantic import ValidationError

from yamelias.classification.ensemble import BaseCandidate, _members_use_gpu_or_st
from yamelias.classification.pipeline import _spec_uses_gpu_or_st, build_search_pipelines
from yamelias.classification.vectorizers import SentenceTransformerVectorizer
from yamelias.colab.runner import generate_colab_notebook
from yamelias.core.benchmark import cuda_native_bf16_supported
from yamelias.core.config import (
    ColabConfig,
    CVConfig,
    LLMConfig,
    ModelSpecConfig,
    RAGConfig,
    RAGEmbeddingConfig,
    RAGVectorStoreConfig,
    RuntimeConfig,
    SearchConfig,
    SplitConfig,
    TopicModelingConfig,
    VectorizerSpecConfig,
)
from yamelias.core.errors import ConfigError
from yamelias.llm.pipeline import (
    _build_training_args,
    _hf_dtype_kwarg,
    _resolve_precision,
    run_llm_finetuning,
)
from yamelias.rag.chunker import chunk_corpus
from yamelias.rag.generator import _HFLocalGeneratorCache
from yamelias.rag.store import LocalVectorStore
from yamelias.report.engine import ReportEngine, merge_reports


class TestPreColabHardening(unittest.TestCase):
    def test_native_bf16_blocks_emulated_t4_and_allows_native_l4(self) -> None:
        class _FakeT4Torch:
            float32 = "fp32"
            float16 = "fp16"
            bfloat16 = "bf16"

            class cuda:
                @staticmethod
                def is_available() -> bool:
                    return True

                @staticmethod
                def get_device_capability() -> tuple[int, int]:
                    return (7, 5)  # Turing T4 (sm_75) — no native BF16

                @staticmethod
                def is_bf16_supported(including_emulation: bool = True) -> bool:
                    return including_emulation  # True when emulated, False when native-only

        class _FakeL4Torch(_FakeT4Torch):
            class cuda:
                @staticmethod
                def is_available() -> bool:
                    return True

                @staticmethod
                def get_device_capability() -> tuple[int, int]:
                    return (8, 9)  # Ada Lovelace L4 (sm_89) — native BF16

                @staticmethod
                def is_bf16_supported(including_emulation: bool = True) -> bool:
                    return True

        self.assertFalse(cuda_native_bf16_supported(_FakeT4Torch))
        use_fp16, use_bf16, dtype = _resolve_precision("auto", torch_mod=_FakeT4Torch, device="cuda")
        self.assertTrue(use_fp16)
        self.assertFalse(use_bf16)
        self.assertEqual(dtype, "fp16")

        self.assertTrue(cuda_native_bf16_supported(_FakeL4Torch))
        use_fp16_l4, use_bf16_l4, dtype_l4 = _resolve_precision("auto", torch_mod=_FakeL4Torch, device="cuda")
        self.assertFalse(use_fp16_l4)
        self.assertTrue(use_bf16_l4)
        self.assertEqual(dtype_l4, "bf16")

    def test_sentence_transformer_vectorizer_saved_on_cuda_falls_back_to_cpu_on_reload(self) -> None:
        created_devices: list[str | None] = []

        class _FakeST:
            def __init__(self, model_name: str, device: str | None = None) -> None:
                created_devices.append(device)

            def encode(self, texts: list[str], **kwargs: object) -> np.ndarray:
                return np.ones((len(texts), 4), dtype=np.float32)

        fake_st_mod = types.ModuleType("sentence_transformers")
        fake_st_mod.SentenceTransformer = _FakeST  # type: ignore[attr-defined]

        fake_torch_cpu = types.ModuleType("torch")
        fake_torch_cpu.cuda = types.SimpleNamespace(is_available=lambda: False)  # type: ignore[attr-defined]

        vec = SentenceTransformerVectorizer(model_name="all-MiniLM-L6-v2", device="cuda")
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "vec.joblib"
            joblib.dump(vec, p)
            reloaded: SentenceTransformerVectorizer = joblib.load(p)

        with mock.patch.dict(
            sys.modules,
            {"sentence_transformers": fake_st_mod, "torch": fake_torch_cpu},
        ):
            out = reloaded.transform(["hello world", "second doc"])

        self.assertEqual(created_devices, ["cpu"])
        self.assertEqual(out.shape, (2, 4))

    def test_chroma_store_batches_collection_add_within_max_batch_size(self) -> None:
        batch_sizes_seen: list[int] = []
        stored_ids: list[str] = []

        class _FakeCollection:
            def add(self, *, ids, embeddings, documents, metadatas) -> None:
                if len(ids) > 3:
                    raise ValueError(f"Batch size {len(ids)} exceeds max 3")
                batch_sizes_seen.append(len(ids))
                stored_ids.extend(ids)

        class _FakeClient:
            def __init__(self, path: str) -> None:
                self.path = path

            def get_max_batch_size(self) -> int:
                return 3

            def list_collections(self) -> list:
                return []

            def delete_collection(self, name: str) -> None:
                return None

            def create_collection(self, name: str, metadata: dict[str, str]) -> _FakeCollection:
                return _FakeCollection()

        fake_chroma = types.ModuleType("chromadb")
        fake_chroma.PersistentClient = _FakeClient  # type: ignore[attr-defined]

        df = pd.DataFrame([{"content": f"Document number {i} about vaccines and health."} for i in range(10)])
        chunks, _ = chunk_corpus(df, RAGConfig())

        with mock.patch.dict(sys.modules, {"chromadb": fake_chroma}):
            store, _ = LocalVectorStore.build(
                chunks,
                embed_cfg=RAGEmbeddingConfig(backend="sentence_transformers"),
                store_cfg=RAGVectorStoreConfig(backend="chroma"),
                requested_device="cpu",
                embed_fn=lambda texts: np.ones((len(texts), 4), dtype=np.float32),
            )
            with tempfile.TemporaryDirectory() as tmp:
                store.save(Path(tmp) / "idx")

        self.assertEqual(batch_sizes_seen, [3, 3, 3, 1])
        self.assertEqual(len(stored_ids), 10)

    def test_colab_notebook_auto_installs_stage_extras_and_exports_hf_token(self) -> None:
        colab_cfg = ColabConfig(
            repo_url="https://github.com/example/yamelias.git",
            branch="main",
            extras=[],
            drive_root="MyDrive/yamelias",
        )
        expected_extras = {
            "preprocessing": "preprocessing",
            "topic_modeling": "topic",
            "classification": "classification",
            "llm": "llm",
            "rag": "rag",
        }
        for stage, req_extra in expected_extras.items():
            nb = generate_colab_notebook(
                stage=stage,  # type: ignore[arg-type]
                colab_config=colab_cfg,
                snapshot_name=None if stage == "preprocessing" else "corpus_snapshot.parquet",
            )
            src = "\n".join("".join(c["source"]) for c in nb["cells"])
            self.assertIn(f".[{req_extra}]", src, f"Missing required extra for stage={stage}")
            self.assertIn("userdata.get('HF_TOKEN')", src)
            self.assertIn("run_env.pop('HF_TOKEN', None)", src)

    def test_llm_stage_unset_hf_token_env_raises_yam_cfg_002(self) -> None:
        df = pd.DataFrame(
            [{"content": f"sample text {i}", "label": "a" if i % 2 == 0 else "b"} for i in range(10)]
        )
        cfg = LLMConfig(enabled=True, mode="encoder_classification", hf_token_env="YAMELIAS_MISSING_HF_TOK")
        with mock.patch.dict(os.environ, {}, clear=False):
            os.environ.pop("YAMELIAS_MISSING_HF_TOK", None)
            with tempfile.TemporaryDirectory() as tmp:
                with self.assertRaises(ConfigError) as ctx:
                    run_llm_finetuning(df, cfg, RuntimeConfig(device="cpu"), output_dir=tmp)
        self.assertEqual(ctx.exception.code, "YAM-CFG-002")

    def test_merge_reports_badges_llm_prompt_benchmark_separately_from_hardware_benchmark(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            rep_llm_pb = ReportEngine(title="LLM Prompt Benchmark Report", output_dir=root / "r1")
            rep_llm_pb.add_label("Summary")
            rep_llm_pb.add_section("Summary", "Overview")
            rep_llm_pb.add_text("Summary", "Overview", "Prompt results.")
            p1, _ = rep_llm_pb.render()

            rep_hw = ReportEngine(title="Hardware Benchmark Report", output_dir=root / "r2")
            rep_hw.add_label("Hardware")
            rep_hw.add_section("Hardware", "Probe")
            rep_hw.add_text("Hardware", "Probe", "GPU probe.")
            p2, _ = rep_hw.render()

            merged = merge_reports([p1, p2], output_dir=root / "merged")
            html = merged.read_text(encoding="utf-8")
            self.assertIn("LLM benchmark", html)
            self.assertIn("Benchmark", html)

    def test_hf_local_generator_cache_clear_releases_cuda_cache(self) -> None:
        empty_calls: list[int] = []
        fake_torch = types.ModuleType("torch")
        fake_torch.cuda = types.SimpleNamespace(  # type: ignore[attr-defined]
            is_available=lambda: True,
            empty_cache=lambda: empty_calls.append(1),
        )
        _HFLocalGeneratorCache._cache[("dummy/model", "cuda")] = ("tok", "model")
        try:
            with mock.patch.dict(sys.modules, {"torch": fake_torch}):
                _HFLocalGeneratorCache.clear()
            self.assertEqual(_HFLocalGeneratorCache._cache, {})
            self.assertEqual(empty_calls, [1])
        finally:
            _HFLocalGeneratorCache._cache.clear()

    def test_count_vectorizer_with_lightgbm_uses_float32_and_fits_cleanly(self) -> None:
        specs = build_search_pipelines(
            models={
                "lgbm": ModelSpecConfig.model_validate(
                    {"name": "LGBM", "class": "LGBMClassifier", "parameters": {"clf__n_estimators": [5]}}
                ),
                "lr": ModelSpecConfig.model_validate(
                    {"name": "LR", "class": "LogisticRegression", "parameters": {}}
                ),
            },
            vectorizers={"CountVectorizer": VectorizerSpecConfig()},
            num_classes=2,
            random_state=42,
        )
        lgbm_spec = next(s for s in specs if s.model_id == "lgbm")
        vec = lgbm_spec.pipeline.named_steps["CountVectorizer"]
        self.assertEqual(vec.dtype, np.float32)

        texts = [f"covid vaccine study {i}" if i % 2 == 0 else f"miracle garlic hoax {i}" for i in range(24)]
        y = np.array([i % 2 for i in range(24)])
        lgbm_spec.pipeline.fit(texts, y)
        preds = lgbm_spec.pipeline.predict(texts[:4])
        self.assertEqual(len(preds), 4)

    def test_gpu_and_sentence_transformer_pipelines_force_single_process_n_jobs(self) -> None:
        specs = build_search_pipelines(
            models={
                "lr": ModelSpecConfig.model_validate({"name": "LR", "class": "LogisticRegression", "parameters": {}}),
                "xgb": ModelSpecConfig.model_validate({"name": "XGB", "class": "XGBClassifier", "parameters": {}}),
            },
            vectorizers={
                "TfidfVectorizer": VectorizerSpecConfig(),
                "SentenceTransformerVectorizer": VectorizerSpecConfig(),
            },
            num_classes=2,
            random_state=42,
            torch_device="cuda",
            xgboost_device="cuda",
        )
        by_key = {(s.vectorizer_name, s.model_id): s for s in specs}
        self.assertFalse(_spec_uses_gpu_or_st(by_key[("TfidfVectorizer", "lr")]))
        self.assertTrue(_spec_uses_gpu_or_st(by_key[("TfidfVectorizer", "xgb")]))
        self.assertTrue(_spec_uses_gpu_or_st(by_key[("SentenceTransformerVectorizer", "lr")]))

        cpu_cand = BaseCandidate(
            slug="Tfidf_lr",
            model_id="lr",
            model_name="LR",
            vectorizer="TfidfVectorizer",
            cv_best_score=0.9,
            test_f1_macro=0.9,
            estimator=by_key[("TfidfVectorizer", "lr")].pipeline,
        )
        gpu_cand = BaseCandidate(
            slug="ST_lr",
            model_id="lr",
            model_name="LR",
            vectorizer="SentenceTransformerVectorizer",
            cv_best_score=0.88,
            test_f1_macro=0.88,
            estimator=by_key[("SentenceTransformerVectorizer", "lr")].pipeline,
        )
        self.assertFalse(_members_use_gpu_or_st([cpu_cand]))
        self.assertTrue(_members_use_gpu_or_st([cpu_cand, gpu_cand]))

    def test_strict_config_forbids_typos_in_search_cv_topic_and_split(self) -> None:
        with self.assertRaises(ValidationError):
            SearchConfig.model_validate({"strategy": "optuna"})
        with self.assertRaises(ValidationError):
            SearchConfig.model_validate({"method": "randomized", "parameters": {"n_trials": 5}})
        with self.assertRaises(ValidationError):
            TopicModelingConfig.model_validate({"method": "nmf"})
        with self.assertRaises(ValidationError):
            CVConfig.model_validate({"strategy": "stratified_kfold"})
        with self.assertRaises(ValidationError):
            SplitConfig.model_validate({"unknown_key": True})

        # Valid Optuna config passes cleanly
        ok_search = SearchConfig(method="optuna", parameters={"n_trials": 4})
        self.assertEqual(ok_search.method, "optuna")

    def test_transformers_v5_training_args_warmup_steps_and_dtype_kwarg(self) -> None:
        class _FakeV5Args:
            def __init__(
                self,
                *,
                output_dir,
                num_train_epochs,
                per_device_train_batch_size,
                gradient_accumulation_steps,
                learning_rate,
                weight_decay,
                logging_strategy,
                save_strategy,
                fp16,
                bf16,
                use_cpu,
                dataloader_num_workers,
                seed,
                report_to,
                warmup_steps=0,
            ) -> None:
                self.warmup_steps = warmup_steps

        class _FakeV4Args:
            def __init__(self, *, warmup_ratio=0.0, **kwargs: object) -> None:
                self.warmup_ratio = warmup_ratio

        tf5 = types.SimpleNamespace(__version__="5.24.1", TrainingArguments=_FakeV5Args)
        tf4 = types.SimpleNamespace(__version__="4.49.0", TrainingArguments=_FakeV4Args)

        cfg = LLMConfig(enabled=True, mode="causal_lora", epochs=2.0, batch_size=2, gradient_accumulation_steps=4, warmup_ratio=0.1)
        rt = RuntimeConfig(device="cpu", random_state=42)
        with tempfile.TemporaryDirectory() as tmp:
            a5 = _build_training_args(
                tf5,
                output_dir=Path(tmp),
                config=cfg,
                runtime=rt,
                use_fp16=False,
                use_bf16=True,
                device="cuda",
                num_train_examples=80,
            )
            self.assertIsInstance(a5.warmup_steps, int)
            self.assertEqual(a5.warmup_steps, 2)  # 80/(2*4)=10 steps/epoch * 2 = 20 * 0.1 = 2

            a4 = _build_training_args(
                tf4,
                output_dir=Path(tmp),
                config=cfg,
                runtime=rt,
                use_fp16=False,
                use_bf16=True,
                device="cuda",
                num_train_examples=80,
            )
            self.assertAlmostEqual(a4.warmup_ratio, 0.1)

        self.assertEqual(_hf_dtype_kwarg(tf5, "bf16"), {"dtype": "bf16"})
        self.assertEqual(_hf_dtype_kwarg(tf4, "bf16"), {"torch_dtype": "bf16"})


if __name__ == "__main__":
    unittest.main()
