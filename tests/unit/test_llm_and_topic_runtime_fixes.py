"""Regression tests for bugs found by the end-to-end test: hang, hub-kernel crash and unseeded LoRA weights."""

import os
import random
import sys
import types
import unittest
from pathlib import Path
from unittest import mock

import pandas as pd

from yamelias.classification.vectorizers import SentenceTransformerVectorizer
from yamelias.core.config import (
    LLMConfig,
    LLMPromptBenchmarkConfig,
    RAGEmbeddingConfig,
    RAGRerankerConfig,
    RAGVectorStoreConfig,
    RuntimeConfig,
    TopicModelingConfig,
    TopicOptionsConfig,
)
from yamelias.core.errors import StepExecutionError
from yamelias.core.hf import disable_hub_kernels_by_default
from yamelias.llm import pipeline as llm_pipeline
from yamelias.llm.benchmark import run_standalone_prompt_benchmark
from yamelias.rag.generator import _HFLocalGeneratorCache
from yamelias.rag.store import LocalVectorStore, SentenceTransformerChunkEmbedder
from yamelias.topic.pipeline import run_topic_modeling


class _Stop(Exception):
    """Ends a fake backend run once the interesting step was reached."""


class TestTopicChartUsesOneProcess(unittest.TestCase):
    def test_pyldavis_never_touches_the_shared_worker_pool(self):
        # pyLDAvis defaults to n_jobs=-1, which resizes the joblib pool the model search is using
        # when runtime.parallel_stages is true: both stages then wait for each other forever.
        calls: list[dict] = []
        fake = types.ModuleType("pyLDAvis")
        fake_gensim = types.ModuleType("pyLDAvis.gensim_models")
        fake_gensim.prepare = lambda *_a, **kw: calls.append(kw)
        fake.gensim_models = fake_gensim
        fake.prepared_data_to_html = lambda _vis: "<div>topics</div>"
        docs = pd.DataFrame(
            [{"content": f"vaccine trial hospital patient dose {i}", "label": "real"} for i in range(10)]
        )
        config = TopicModelingConfig(
            enabled=True, elements=50, options=TopicOptionsConfig(lda_model_rush_topic_range=[2, 3])
        )
        with mock.patch.dict(sys.modules, {"pyLDAvis": fake, "pyLDAvis.gensim_models": fake_gensim}):
            summaries = run_topic_modeling(docs, config, RuntimeConfig(n_jobs=4), use_spacy=False)
        self.assertEqual([call["n_jobs"] for call in calls], [1])
        self.assertEqual(summaries[0].pyldavis_html, "<div>topics</div>")


class TestTopicChartIsReallyBuilt(unittest.TestCase):
    def test_the_installed_libraries_can_draw_it(self):
        # Without this test, a library update that breaks the chart only leaves a warning in the report.
        words = ["vaccine", "trial", "hospital", "market", "bank", "profit", "match", "goal", "coach"]
        docs = pd.DataFrame(
            [
                {"content": " ".join(words[(i + j) % 9] for j in range(4)), "label": "real"}
                for i in range(18)
            ]
        )
        config = TopicModelingConfig(
            enabled=True, elements=50, options=TopicOptionsConfig(lda_model_rush_topic_range=[3, 4])
        )
        summary = run_topic_modeling(docs, config, RuntimeConfig(n_jobs=1), use_spacy=False)[0]
        self.assertIsNone(summary.warning_note)
        self.assertIn("LDAvis", summary.pyldavis_html or "")


class TestHubKernelsAreOffByDefault(unittest.TestCase):
    def test_default_is_off_and_the_user_choice_wins(self):
        with mock.patch.dict(os.environ):
            os.environ.pop("USE_HUB_KERNELS", None)
            disable_hub_kernels_by_default()
            self.assertEqual(os.environ["USE_HUB_KERNELS"], "NO")
            os.environ["USE_HUB_KERNELS"] = "YES"
            disable_hub_kernels_by_default()
            self.assertEqual(os.environ["USE_HUB_KERNELS"], "YES")

    def test_switch_is_set_before_models_load(self):
        seen: list[str | None] = []

        def _load(*_args, **_kwargs):
            seen.append(os.environ.get("USE_HUB_KERNELS"))
            raise _Stop

        loader = types.SimpleNamespace(from_pretrained=_load)
        fake_st = types.ModuleType("sentence_transformers")
        fake_st.SentenceTransformer = fake_st.CrossEncoder = _load
        fake_tf = types.ModuleType("transformers")
        fake_tf.AutoTokenizer = fake_tf.AutoModelForCausalLM = loader
        fake_torch = types.ModuleType("torch")
        fake_torch.float32 = "float32"
        modules = {
            "sentence_transformers": fake_st, "transformers": fake_tf, "torch": fake_torch,
            "accelerate": types.ModuleType("accelerate"), "peft": types.ModuleType("peft"),
        }
        fake_tf.set_seed = lambda _seed: None
        split = types.SimpleNamespace(
            label_encoder=types.SimpleNamespace(classes_=pd.Series(["fake", "real"]).to_numpy())
        )
        store = LocalVectorStore(
            chunks=[types.SimpleNamespace(text="vaccine trial")], embed_cfg=RAGEmbeddingConfig(),
            store_cfg=RAGVectorStoreConfig(), device_used="cpu",
        )
        loads = {
            "llm training": lambda: llm_pipeline._run_hf_causal_backend(
                split, LLMConfig(enabled=True, mode="causal_lora", base_model="some/model"), RuntimeConfig(),
                device="cpu", adapter_dir=Path("unused"), hf_token=None,
            ),
            "prompt benchmark": lambda: run_standalone_prompt_benchmark(
                base_model="some/model", bench_cfg=LLMPromptBenchmarkConfig(), output_dir="unused",
                requested_device="cpu",
            ),
            "rag embedder": SentenceTransformerChunkEmbedder(model_name="some/model")._load_model,
            "rag reranker": lambda: store._rerank(
                "vaccine", [(0, 1.0)], reranker_cfg=RAGRerankerConfig(enabled=True)
            ),
            "vectorizer": SentenceTransformerVectorizer()._get_model,
            "rag generator": lambda: _HFLocalGeneratorCache.get("some/model", "cpu", None),
        }
        for name, load in loads.items():
            with self.subTest(name), mock.patch.dict(sys.modules, modules), mock.patch.dict(os.environ):
                os.environ.pop("USE_HUB_KERNELS", None)
                with self.assertRaises((_Stop, StepExecutionError)):  # the benchmark wraps load errors
                    load()
                self.assertEqual(seen.pop(), "NO")


class TestLoraWeightsAreSeeded(unittest.TestCase):
    """New weights (LoRA, classification head) must depend only on runtime.random_state."""

    def setUp(self):
        self.addCleanup(random.setstate, random.getstate())

    def _first_random_draw(self, backend, config, seed):
        draws: list[float] = []

        def _load_model(*_args, **_kwargs):
            draws.append(random.random())  # stands for the random weights created while loading
            raise _Stop

        tokenizer = types.SimpleNamespace(pad_token="p", eos_token="e", pad_token_id=0)
        model_loader = types.SimpleNamespace(from_pretrained=_load_model)
        fake_tf = types.SimpleNamespace(
            __version__="5.0",
            set_seed=random.seed,
            AutoTokenizer=types.SimpleNamespace(from_pretrained=lambda *_a, **_k: tokenizer),
            AutoModelForCausalLM=model_loader,
            AutoModelForSequenceClassification=model_loader,
        )
        mods = {"torch": types.SimpleNamespace(float32="float32"), "transformers": fake_tf, "peft": None}
        split = types.SimpleNamespace(
            label_encoder=types.SimpleNamespace(classes_=pd.Series(["fake", "real"]).to_numpy())
        )
        data = ([], []) if backend is llm_pipeline._run_hf_instruction_sft_backend else (split,)
        with mock.patch.object(llm_pipeline, "_require_llm_deps", return_value=mods):
            with self.assertRaises(_Stop):
                backend(*data, config, RuntimeConfig(random_state=seed),
                        device="cpu", adapter_dir=Path("unused"), hf_token=None)
        return draws[0]

    def test_every_backend_seeds_before_creating_weights(self):
        backends = {
            "encoder": (llm_pipeline._run_hf_encoder_backend, "encoder_classification"),
            "causal": (llm_pipeline._run_hf_causal_backend, "causal_lora"),
            "instruction": (llm_pipeline._run_hf_instruction_sft_backend, "causal_lora"),
        }
        for name, (backend, mode) in backends.items():
            with self.subTest(name):
                config = LLMConfig(enabled=True, mode=mode, base_model="some/model")
                first, again, other = (self._first_random_draw(backend, config, s) for s in (7, 7, 8))
                self.assertEqual(first, again)
                self.assertNotEqual(first, other)


if __name__ == "__main__":
    unittest.main()
