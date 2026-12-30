import json
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import joblib
import pandas as pd
import yaml
from click.testing import CliRunner

from yamelias.classification.pipeline import build_search_pipelines, run_classification
from yamelias.cli.main import cli
from yamelias.cli.runner import run_pipeline
from yamelias.core.benchmark import (
    RunBenchmarkTracker,
    count_corpus_tokens,
    detect_hardware,
    resolve_backend_device,
)
from yamelias.core.config import (
    ClassificationConfig,
    CVConfig,
    DatasetCleaningConfig,
    DatasetEntryConfig,
    DatasetVariablesConfig,
    ModelSpecConfig,
    RuntimeConfig,
    SearchConfig,
    VectorizerSpecConfig,
)
from yamelias.preprocessing.language import detect_language_code, matches_language
from yamelias.preprocessing.pipeline import preprocess_dataset
from yamelias.preprocessing.transforms import (
    normalize_characters,
    remove_words,
    stopwords_to_remove,
)
from yamelias.report.benchmark import render_benchmark_report
from yamelias.report.charts import build_benchmark_stage_chart
from yamelias.report.engine import merge_reports


class TestPerformanceAndBenchmarkPhase2(unittest.TestCase):
    def test_hardware_detection_device_resolution_and_cuda_fallback(self):
        with mock.patch("yamelias.core.benchmark._detect_gpu") as mock_gpu:
            hw_cpu = detect_hardware("cpu", probe_gpu=False)
            mock_gpu.assert_not_called()
        self.assertEqual(hw_cpu.resolved_device, "cpu")
        self.assertGreaterEqual(hw_cpu.cpu_logical_cores, 1)
        self.assertIsNone(hw_cpu.device_fallback_reason)

        # No GPU at all: cuda falls back to cpu with reason
        with mock.patch(
            "yamelias.core.benchmark._detect_gpu",
            return_value=(False, None, None, None, False, False),
        ):
            hw_fallback = detect_hardware("cuda")
            self.assertEqual(hw_fallback.resolved_device, "cpu")
            self.assertFalse(hw_fallback.gpu_available)
            self.assertIn("falling back to CPU", hw_fallback.device_fallback_reason or "")

        # Regression B1: nvidia-smi sees GPU + XGBoost CUDA works, but torch is CPU-only
        with mock.patch(
            "yamelias.core.benchmark._detect_gpu",
            return_value=(True, "RTX 5070 Ti", 15.92, None, False, True),
        ):
            hw_mixed = detect_hardware("auto")
            self.assertFalse(hw_mixed.torch_cuda_available)
            self.assertTrue(hw_mixed.xgboost_cuda_available)
            self.assertEqual(resolve_backend_device("auto", backend="torch", hardware=hw_mixed), "cpu")
            self.assertEqual(resolve_backend_device("auto", backend="xgboost", hardware=hw_mixed), "cuda")

            specs = build_search_pipelines(
                models={"xgb": ModelSpecConfig(name="XGB", **{"class": "XGBClassifier", "parameters": {}})},
                vectorizers={"SentenceTransformerVectorizer": VectorizerSpecConfig(parameters={})},
                num_classes=2,
                random_state=42,
                torch_device=resolve_backend_device("auto", backend="torch", hardware=hw_mixed),
                xgboost_device=resolve_backend_device("auto", backend="xgboost", hardware=hw_mixed),
            )
            st_vec = specs[0].pipeline.named_steps["SentenceTransformerVectorizer"]
            xgb_clf = specs[0].pipeline.named_steps["clf"]
            self.assertIsNone(st_vec.device)
            self.assertEqual(xgb_clf.get_params().get("device"), "cuda")

        # Full torch + xgboost CUDA available
        with mock.patch(
            "yamelias.core.benchmark._detect_gpu",
            return_value=(True, "Tesla T4", 15.0, "12.4", True, True),
        ):
            hw_auto = detect_hardware("auto")
            self.assertEqual(hw_auto.resolved_device, "cuda")
            self.assertEqual(hw_auto.gpu_name, "Tesla T4")
            self.assertEqual(hw_auto.gpu_vram_gb, 15.0)
            self.assertEqual(resolve_backend_device("auto", backend="torch", hardware=hw_auto), "cuda")

    def test_fast_transforms_preserve_emoji_punctuation_stopwords_and_language(self):
        # ASCII fast path & emoji-preserving regex path match expected semantics
        self.assertEqual(normalize_characters("Hello, world!! 2025", preserve_emojis=True), "Hello  world  2025")
        emoji_out = normalize_characters("Alert🚀fire🔥now!", preserve_emojis=True)
        self.assertIn("🚀", emoji_out)
        self.assertIn("🔥", emoji_out)
        self.assertIn("Alert", emoji_out)
        self.assertEqual(normalize_characters("Alert🚀fire!", preserve_emojis=False), "Alert fire ")

        # Cached stopword resolution preserves negations when keep_negations=True (offline-safe)
        from yamelias.preprocessing.transforms import _stopword_set

        _stopword_set.cache_clear()
        try:
            with mock.patch(
                "yamelias.preprocessing.transforms.load_stopwords",
                return_value=frozenset({"this", "is", "a", "not"}),
            ):
                words = stopwords_to_remove(DatasetCleaningConfig(custom_stopwords=True), ["story"])
                cleaned = remove_words("this is not a fake story", words)
        finally:
            _stopword_set.cache_clear()
        self.assertIn("not", cleaned.split())
        self.assertNotIn("story", cleaned.split())
        self.assertNotIn("this", cleaned.split())

        # Language detection works on the opt-in backends too (the default is tested in test_language_filter.py)
        self.assertTrue(matches_language("Breaking: new study shows masks reduce transmission", "en", backend="langdetect"))
        self.assertTrue(matches_language("Clinical vaccine trial published in medical journal today.", "en", backend="langid"))
        self.assertEqual(detect_language_code("El gobierno anunció nuevas medidas económicas hoy.", backend="langid"), "es")
        self.assertTrue(matches_language("123", "en"))

        # Regression B2: preprocess_dataset with n_jobs=4 on >=1000 rows has no NLTK thread race & keeps order
        large_df = pd.DataFrame(
            {
                "title": [f"Title {i}" for i in range(1100)],
                "content_text": [f"Clinical study document {i}" for i in range(1100)],
                "label": ["real" if i % 2 == 0 else "fake" for i in range(1100)],
            }
        )
        entry = DatasetEntryConfig(
            file="mem.csv",
            config=DatasetCleaningConfig(filter_english=False, remove_stopwords=False, prepare_dataset=False),
            variables=DatasetVariablesConfig(title_column="title", content_text_column="content_text", label_column="label"),
        )
        out_large = preprocess_dataset(large_df, entry, detect_language=False, n_jobs=4)
        self.assertEqual(len(out_large), 1100)
        self.assertEqual(out_large.iloc[0]["content"], "clinical study document 0")
        self.assertEqual(out_large.iloc[-1]["content"], "clinical study document 1099")

    def test_tracker_json_report_chart_and_cli_probe(self):
        self.assertEqual(count_corpus_tokens(["one two", None, float("nan"), "three"]), 3)
        self.assertIsNone(build_benchmark_stage_chart([]))

        # Peak RSS must capture mid-stage spikes, not only the end-of-stage sample.
        samples = iter([100.0, 250.0, 120.0])
        with mock.patch("yamelias.core.benchmark.current_rss_mb", side_effect=lambda: next(samples, 120.0)):
            spike_tracker = RunBenchmarkTracker(run_id="spike", requested_device="cpu", n_jobs=1)
            with spike_tracker.track("spike_stage", docs=10, corpus_tokens=50) as rec:
                import time

                time.sleep(0.06)
            self.assertEqual(rec.rss_mb, 250.0)

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            tracker = RunBenchmarkTracker(run_id="unit_run", requested_device="cpu", n_jobs=2)
            with tracker.track("preprocessing", docs=100, corpus_tokens=1200):
                _ = sum(range(1000))
            tracker.set_model_speeds(
                [
                    {
                        "pipeline": "TfidfVectorizer · LR",
                        "fit_seconds": 0.25,
                        "predict_seconds": 0.01,
                        "predict_docs_per_sec": 5000.0,
                        "predict_ms_per_doc": 0.2,
                        "model_size_mb": 0.08,
                    }
                ]
            )
            bench_json = tracker.write_json(root / "benchmark.json")
            bench_html, _ = render_benchmark_report(tracker, root / "bench_report")
            data = json.loads(bench_json.read_text(encoding="utf-8"))
            self.assertEqual(data["run_id"], "unit_run")
            self.assertEqual(len(data["stages"]), 1)
            self.assertGreater(data["stages"][0]["docs_per_sec"], 0)
            self.assertIn("Hardware &amp; Speed Benchmark Report", bench_html.read_text(encoding="utf-8"))

            merged = merge_reports([bench_html], output_dir=root / "merged").read_text(encoding="utf-8")
            self.assertIn("Benchmark", merged)

            # Standalone CLI probe
            runner = CliRunner()
            probe_dir = root / "probe"
            res = runner.invoke(
                cli,
                ["benchmark", "--n-docs", "60", "--device", "cpu", "--output-dir", str(probe_dir)],
            )
            self.assertEqual(res.exit_code, 0, msg=res.output)
            probe_payload = json.loads(res.output)
            stage_names = [s["stage"] for s in probe_payload["stages"]]
            self.assertIn("probe_text_cleaning", stage_names)
            self.assertIn("probe_tfidf_vectorization", stage_names)
            self.assertIn("probe_linear_fit_predict", stage_names)
            self.assertTrue((probe_dir / "benchmark_probe.json").is_file())
            self.assertTrue(Path(probe_payload["benchmark_report"]).is_file())

    def test_gpu_routing_pipeline_caching_strips_memory_and_records_inference_speed(self):
        # Verify CUDA device routing on XGBClassifier and SentenceTransformerVectorizer
        specs = build_search_pipelines(
            models={
                "xgb": ModelSpecConfig(name="XGB", **{"class": "XGBClassifier", "parameters": {}}),
            },
            vectorizers={
                "SentenceTransformerVectorizer": VectorizerSpecConfig(parameters={}),
            },
            num_classes=2,
            random_state=42,
            device="cuda",
        )
        self.assertEqual(len(specs), 1)
        vec_step = specs[0].pipeline.named_steps["SentenceTransformerVectorizer"]
        clf_step = specs[0].pipeline.named_steps["clf"]
        self.assertEqual(vec_step.device, "cuda")
        self.assertEqual(clf_step.get_params().get("tree_method"), "hist")
        self.assertEqual(clf_step.get_params().get("device"), "cuda")

        # Verify pipeline caching strips temporary memory before joblib persistence & records speed metrics
        rows = []
        for i in range(12):
            rows.append({"title": f"clinical {i}", "content": f"hospital vaccine study data {i}", "label": "real"})
            rows.append({"title": f"hoax {i}", "content": f"miracle scam conspiracy rumor {i}", "label": "fake"})
        df = pd.DataFrame(rows)
        cls_cfg = ClassificationConfig(
            enabled=True,
            elements=24,
            test_size=0.25,
            cv=CVConfig(method="stratified_kfold", parameters={"n_splits": 2, "shuffle": True}),
            search=SearchConfig(method="grid", parameters={"scoring": "f1_macro"}),
            models={"lr": ModelSpecConfig(name="LR", **{"class": "LogisticRegression", "parameters": {"clf__C": [0.5, 1.0]}})},
            vectorizers={"TfidfVectorizer": VectorizerSpecConfig(parameters={"TfidfVectorizer__ngram_range": [[1, 1]]})},
        )
        with tempfile.TemporaryDirectory() as tmp:
            res = run_classification(
                df,
                cls_cfg,
                RuntimeConfig(n_jobs=1, random_state=42, device="cpu", cache_pipelines=True),
                output_dir=tmp,
            )
            self.assertIn("predict_seconds", res.results_df.columns)
            self.assertIn("predict_docs_per_sec", res.results_df.columns)
            self.assertIn("predict_ms_per_doc", res.results_df.columns)
            self.assertIn("model_size_mb", res.results_df.columns)
            self.assertGreater(float(res.results_df.iloc[0]["predict_docs_per_sec"]), 0.0)
            self.assertGreater(float(res.results_df.iloc[0]["model_size_mb"]), 0.0)

            model_path = next(iter(res.model_artifacts.values()))["path"]
            loaded = joblib.load(model_path)
            self.assertIsNone(loaded.memory)

            # Regression Nit 2: unpicklable lambda in param_grid safely disables cache instead of crashing
            mem_cache = joblib.Memory(location=tmp, verbose=0)
            unpicklable_specs = build_search_pipelines(
                models={"lr": ModelSpecConfig(name="LR", **{"class": "LogisticRegression", "parameters": {}})},
                vectorizers={
                    "SentenceTransformerVectorizer": VectorizerSpecConfig(
                        parameters={"SentenceTransformerVectorizer__encoder_fn": [lambda xs: [[1.0] for _ in xs]]}
                    )
                },
                num_classes=2,
                random_state=42,
                memory=mem_cache,
            )
            self.assertIsNone(unpicklable_specs[0].pipeline.memory)

    def test_run_pipeline_emits_and_hashes_benchmark_when_enabled_and_skips_when_disabled(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            csv_path = root / "mini.csv"
            rows = []
            for i in range(10):
                rows.append({"title": f"r{i}", "content_text": f"hospital study report evidence {i}", "label": "real"})
                rows.append({"title": f"f{i}", "content_text": f"viral miracle hoax conspiracy {i}", "label": "fake"})
            pd.DataFrame(rows).to_csv(csv_path, index=False)

            def _make_cfg(benchmark_flag: bool) -> Path:
                cfg_path = root / f"cfg_{benchmark_flag}.yml"
                cfg_path.write_text(
                    yaml.safe_dump(
                        {
                            "runtime": {
                                "n_jobs": 1,
                                "random_state": 42,
                                "experiments_dir": str(root / "exp"),
                                "device": "cpu",
                                "benchmark": benchmark_flag,
                            },
                            "storage": {
                                "backend": "parquet",
                                "path": str(root / f"corpus_{benchmark_flag}.parquet"),
                                "write_mode": "replace",
                            },
                            "preprocessing": {
                                "enabled": True,
                                "datasets": [
                                    {
                                        "file": str(csv_path),
                                        "config": {"filter_english": False, "remove_stopwords": False},
                                    }
                                ],
                            },
                            "classification": {
                                "enabled": True,
                                "elements": 20,
                                "test_size": 0.2,
                                "cv": {"method": "stratified_kfold", "parameters": {"n_splits": 2, "shuffle": True}},
                                "search": {"method": "grid", "parameters": {"scoring": "f1_macro"}},
                                "models": {
                                    "lr": {"name": "LR", "class": "LogisticRegression", "parameters": {"clf__C": [1.0]}}
                                },
                                "vectorizers": {
                                    "TfidfVectorizer": {"parameters": {"TfidfVectorizer__ngram_range": [[1, 1]]}}
                                },
                            },
                        }
                    ),
                    encoding="utf-8",
                )
                return cfg_path

            # Enabled -> benchmark.json + manifest hash + HTML report
            out_on = run_pipeline(_make_cfg(True), detect_language=False)
            self.assertIn("benchmark", out_on)
            self.assertTrue(Path(out_on["benchmark"]).is_file())
            manifest = json.loads(Path(out_on["manifest"]).read_text(encoding="utf-8"))
            self.assertIn("benchmark:summary", manifest["artifacts"])
            bench_data = json.loads(Path(out_on["benchmark"]).read_text(encoding="utf-8"))
            self.assertEqual([s["stage"] for s in bench_data["stages"]], ["preprocessing", "classification"])
            self.assertTrue(len(bench_data["model_speeds"]) == 1)

            # Disabled -> no benchmark artifact
            out_off = run_pipeline(_make_cfg(False), detect_language=False)
            self.assertNotIn("benchmark", out_off)


if __name__ == "__main__":
    unittest.main()
