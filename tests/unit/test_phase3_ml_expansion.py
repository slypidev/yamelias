import pickle
import tempfile
import types
import unittest
from pathlib import Path
from unittest.mock import patch

import joblib
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import Pipeline

from click.testing import CliRunner

from yamelias.cli.main import cli
from yamelias.classification.pipeline import run_classification
from yamelias.classification.predict import (
    load_manifest_plugin_registry,
    predict_file,
    predict_texts,
)
from yamelias.classification.search import OptunaSearchRunner
from yamelias.classification.vectorizers import SentenceTransformerVectorizer
from yamelias.core.config import (
    ClassificationConfig,
    CVConfig,
    DatasetCleaningConfig,
    ModelSpecConfig,
    PipelineConfig,
    PluginsConfig,
    RuntimeConfig,
    SearchConfig,
    TopicModelingConfig,
    TopicOptionsConfig,
    VectorizerSpecConfig,
)
from yamelias.core.errors import ConfigError, PluginError, StepExecutionError
from yamelias.core.manifest import sha256_file, write_manifest
from yamelias.core.plugins import PluginRegistry, PluginSpec
from yamelias.topic.pipeline import run_topic_modeling


def _synthetic_corpus(n_per_class: int = 18) -> pd.DataFrame:
    rows = []
    for i in range(n_per_class):
        rows.append(
            {
                "title": f"Clinic vaccine report {i}",
                "content": f"hospital doctors confirmed clinical vaccine trial study data {i}",
                "label": "real",
                "source_dataset": f"src_{i % 3}",
            }
        )
        rows.append(
            {
                "title": f"Alien conspiracy hoax {i}",
                "content": f"secret alien miracle hoax conspiracy viral shock rumor {i}",
                "label": "fake",
                "source_dataset": f"src_{i % 3}",
            }
        )
    return pd.DataFrame(rows)


def _make_fake_optuna(prune_trial_zero: bool = False):
    class TrialPruned(Exception):
        pass

    class FakeTrial:
        def __init__(self, number: int):
            self.number = number
            self.reported: list[tuple[int, float]] = []
            self.value: float = float("-inf")

        def suggest_categorical(self, name, choices):
            return choices[self.number % len(choices)]

        def suggest_int(self, name, low, high):
            return low + (self.number % (high - low + 1))

        def report(self, value, step):
            self.reported.append((step, float(value)))

        def should_prune(self):
            return prune_trial_zero and self.number == 0 and len(self.reported) == 1

    class FakeStudy:
        def __init__(self):
            self._best_trial = None
            self.pruned_count = 0

        @property
        def best_trial(self):
            if self._best_trial is None:
                raise ValueError("Record does not exist.")
            return self._best_trial

        def optimize(self, objective, n_trials=5, timeout=None):
            for idx in range(n_trials):
                trial = FakeTrial(idx)
                try:
                    val = float(objective(trial))
                    trial.value = val
                    if self._best_trial is None or val > self._best_trial.value:
                        self._best_trial = trial
                except TrialPruned:
                    self.pruned_count += 1

    fake = types.SimpleNamespace(
        TrialPruned=TrialPruned,
        samplers=types.SimpleNamespace(TPESampler=lambda seed=None: ("tpe", seed)),
        pruners=types.SimpleNamespace(
            MedianPruner=lambda **kw: ("median", kw),
            HyperbandPruner=lambda **kw: ("hyperband", kw),
            NopPruner=lambda: ("none", {}),
        ),
        create_study=lambda **kw: FakeStudy(),
    )
    return fake


class TestPhase3MLExpansion(unittest.TestCase):
    def test_halving_grid_and_halving_random_search_run_cleanly(self):
        df = _synthetic_corpus(n_per_class=24)
        for method in ("halving_grid", "halving_random"):
            cfg = ClassificationConfig(
                enabled=True,
                elements=100,
                test_size=0.25,
                search=SearchConfig(
                    method=method,
                    parameters={"scoring": "f1_macro", "factor": 2, "min_resources": 16},
                ),
                cv=CVConfig(method="stratified_kfold", parameters={"n_splits": 2, "shuffle": True}),
                models={
                    "cal": ModelSpecConfig(
                        name="CalibratedSVC",
                        **{"class": "CalibratedClassifierCV"},
                        parameters={"clf__estimator__C": [0.5, 1.0]},
                    ),
                    "mnb": ModelSpecConfig(
                        name="MultinomialNB",
                        **{"class": "MultinomialNB"},
                        parameters={"clf__alpha": [0.5, 1.0]},
                    ),
                },
                vectorizers={
                    "HashingVectorizer": VectorizerSpecConfig(
                        parameters={"HashingVectorizer__n_features": [64]}
                    )
                },
            )
            with tempfile.TemporaryDirectory() as tmp:
                res = run_classification(df, cfg, RuntimeConfig(n_jobs=1, random_state=42), output_dir=Path(tmp))
                self.assertEqual(len(res.results_df), 2)
                # Verify calibrated model exposes predict_proba
                cal_path = Path(res.model_artifacts["HashingVectorizer_cal"]["path"])
                loaded = joblib.load(cal_path)
                probs = loaded.predict_proba(pd.Series(["hospital doctors vaccine trial"]))
                self.assertEqual(probs.shape, (1, 2))

    def test_optuna_runner_executes_tpe_pruning_tuple_params_and_missing_dep_error(self):
        df = _synthetic_corpus(n_per_class=12)
        pipe = Pipeline([("vec", TfidfVectorizer()), ("clf", LogisticRegression(max_iter=50))])
        cv = StratifiedKFold(n_splits=3, shuffle=True, random_state=42)
        y = (df["label"] == "real").astype(int).to_numpy()

        # Missing optuna raises clean YAM-RUN-007 with install hint
        runner_missing = OptunaSearchRunner(pipe, {"clf__C": [0.5, 1.0]}, cv=cv, n_trials=2)
        with patch.dict("sys.modules", {"optuna": None}):
            with self.assertRaises(StepExecutionError) as ctx:
                runner_missing.fit(df["content"], y)
            self.assertEqual(ctx.exception.code, "YAM-RUN-007")
            self.assertIn("yamelias[optuna]", str(ctx.exception))

        # With Optuna module (including pruning on trial 0 + tuple ngram_range)
        fake_optuna = _make_fake_optuna(prune_trial_zero=True)
        runner = OptunaSearchRunner(
            pipe,
            {"vec__ngram_range": [(1, 1), (1, 2)], "clf__C": [0.5, 1.0]},
            cv=cv,
            n_trials=3,
            pruner="hyperband",
            random_state=42,
            optuna_module=fake_optuna,
        )
        runner.fit(df["content"], y)
        self.assertIsNotNone(runner.best_estimator_)
        self.assertEqual(len(runner.trials_), 2)  # trial 0 pruned, trials 1 & 2 completed
        self.assertIsInstance(runner.best_params_["vec__ngram_range"], tuple)
        self.assertGreater(runner.best_score_, 0.5)

        # All trials pruned raises structured YAM-RUN-007 (not raw ValueError)
        runner_all_pruned = OptunaSearchRunner(
            pipe,
            {"clf__C": [1.0]},
            cv=cv,
            n_trials=1,
            optuna_module=_make_fake_optuna(prune_trial_zero=True),
        )
        with self.assertRaises(StepExecutionError) as pruned_ctx:
            runner_all_pruned.fit(df["content"], y)
        self.assertEqual(pruned_ctx.exception.code, "YAM-RUN-007")

    def test_sentence_transformer_vectorizer_works_with_encoder_and_drops_model_on_pickle(self):
        # Missing dependency raises clean YAM-RUN-007
        vec_missing = SentenceTransformerVectorizer()
        with patch.dict("sys.modules", {"sentence_transformers": None}):
            with self.assertRaises(StepExecutionError) as ctx:
                vec_missing.transform(["hello world"])
            self.assertEqual(ctx.exception.code, "YAM-RUN-007")
            self.assertIn("yamelias[embeddings]", str(ctx.exception))

        # Injectable encoder runs inside sklearn Pipeline cleanly
        def tiny_encoder(texts: list[str]) -> np.ndarray:
            return np.array(
                [
                    [float("vaccine" in t or "hospital" in t), float("alien" in t or "hoax" in t)]
                    for t in texts
                ],
                dtype=np.float32,
            )

        vec = SentenceTransformerVectorizer(encoder_fn=tiny_encoder)
        vec._model = object()
        state = SentenceTransformerVectorizer(model_name="paraphrase-multilingual-MiniLM-L12-v2").__getstate__()
        self.assertEqual(state["model_name"], "paraphrase-multilingual-MiniLM-L12-v2")
        self.assertIsNone(state["_model"])
        restored = pickle.loads(pickle.dumps(SentenceTransformerVectorizer()))
        self.assertIsNone(restored._model)

        pipe = Pipeline([("emb", vec), ("clf", LogisticRegression(max_iter=50))])
        df = _synthetic_corpus(n_per_class=8)
        y = (df["label"] == "real").astype(int).to_numpy()
        pipe.fit(df["content"], y)
        preds = pipe.predict(["hospital vaccine study", "alien hoax rumor"])
        self.assertEqual(preds.tolist(), [1, 0])

    def test_nmf_topic_modeling_produces_deterministic_summaries(self):
        df = _synthetic_corpus(n_per_class=10)
        cfg = TopicModelingConfig(
            enabled=True,
            engine="nmf",
            elements=100,
            options=TopicOptionsConfig(
                lda_model_rush_topic_range=[2, 3],
                nmf_max_features=100,
                nmf_beta_loss="frobenius",
            ),
        )
        summaries = run_topic_modeling(df, cfg, RuntimeConfig(n_jobs=1, random_state=42), use_spacy=False)
        self.assertEqual(len(summaries), 2)
        for item in summaries:
            self.assertEqual(item.engine, "nmf")
            self.assertIsNotNone(item.reconstruction_error)
            self.assertIn(item.best_num_topics, (2, 3))
            self.assertEqual(len(item.top_terms), item.best_num_topics)

    def test_predict_extra_stopwords_plugin_guard_and_separate_title_content_cleaning(self):
        with tempfile.TemporaryDirectory() as tmp:
            run_dir = Path(tmp)
            cls_dir = run_dir / "classification"
            cls_dir.mkdir(parents=True)

            # Train a tiny model directly on cleaned text where 'secretnoise' was removed as extra stopword
            pipe = Pipeline([("vec", TfidfVectorizer()), ("clf", LogisticRegression(max_iter=50))])
            pipe.fit(
                pd.Series(["hospital vaccine study", "clinic doctors data", "alien hoax rumor", "conspiracy viral"]),
                np.array([1, 1, 0, 0]),
            )
            model_file = cls_dir / "m.joblib"
            joblib.dump(pipe, model_file)

            # Register a custom preprocessor plugin that replaces 'ZZZ' -> 'hospital vaccine'
            registry = PluginRegistry()
            registry.register(
                PluginSpec(
                    name="expand_zzz",
                    kind="preprocessor",
                    factory=lambda text: text.replace("zzz", "hospital vaccine"),
                    version="1.0.0",
                )
            )
            clean_cfg = DatasetCleaningConfig(
                transforms=["lowercase", "expand_zzz", "remove_stopwords", "collapse_whitespace"],
                remove_stopwords=True,
                custom_stopwords=True,
            )
            manifest_path = write_manifest(
                run_dir,
                config=PipelineConfig(),
                artifacts={"model:m": sha256_file(model_file)},
                model_metadata={
                    "label_classes": ["fake", "real"],
                    "cleaning_config": clean_cfg.model_dump(mode="json"),
                    "extra_stopwords": ["alien", "hoax"],
                    "preprocessor_plugins": ["expand_zzz"],
                },
            )

            # Without plugin_registry, predict MUST fail loudly with YAM-PLG-006
            with self.assertRaises(PluginError) as ctx:
                predict_texts(["ZZZ alien hoax"], model_path=model_file, manifest_path=manifest_path)
            self.assertEqual(ctx.exception.code, "YAM-PLG-006")

            # With plugin_registry, extra_stopwords ('alien', 'hoax') are removed & 'zzz' expands -> 'real'
            with patch(
                "yamelias.preprocessing.transforms.get_base_english_stopwords",
                return_value=frozenset({"the", "is", "a"}),
            ):
                preds = predict_texts(
                    ["ZZZ alien hoax"],
                    model_path=model_file,
                    manifest_path=manifest_path,
                    plugin_registry=registry,
                )
                self.assertEqual(preds["predicted_label"].tolist(), ["real"])

                # predict_file cleans title and content separately before joining
                in_csv = run_dir / "items.csv"
                pd.DataFrame({"title": ["ZZZ"], "content": ["alien hoax study"]}).to_csv(in_csv, index=False)
                file_preds = predict_file(
                    in_csv,
                    model_path=model_file,
                    text_column="content",
                    title_column="title",
                    manifest_path=manifest_path,
                    plugin_registry=registry,
                )
                self.assertEqual(file_preds["predicted_label"].tolist(), ["real"])

            # CLI `yamelias predict` loads allowlisted plugins from the trusted manifest automatically
            manifest_with_plugins = write_manifest(
                run_dir,
                config=PipelineConfig(plugins=PluginsConfig(enabled=["expand_zzz"])),
                artifacts={"model:m": sha256_file(model_file)},
                model_metadata={
                    "label_classes": ["fake", "real"],
                    "cleaning_config": clean_cfg.model_dump(mode="json"),
                    "extra_stopwords": ["alien", "hoax"],
                    "preprocessor_plugins": ["expand_zzz"],
                },
            )

            class _FakeEP:
                name = "expand_zzz"
                dist = types.SimpleNamespace(name="yamelias-custom", version="1.0.0")

                def load(self):
                    return lambda: PluginSpec(
                        name="expand_zzz",
                        kind="preprocessor",
                        factory=lambda text: text.replace("zzz", "hospital vaccine"),
                        version="1.0.0",
                    )

            with (
                patch(
                    "yamelias.core.plugins.importlib.metadata.entry_points",
                    return_value=[_FakeEP()],
                ),
                patch(
                    "yamelias.preprocessing.transforms.get_base_english_stopwords",
                    return_value=frozenset({"the", "is", "a"}),
                ),
            ):
                cli_res = CliRunner().invoke(
                    cli,
                    [
                        "predict",
                        "--model",
                        str(model_file),
                        "--manifest",
                        str(manifest_with_plugins),
                        "--text",
                        "ZZZ alien hoax",
                    ],
                )
            self.assertEqual(cli_res.exit_code, 0, cli_res.output)
            self.assertIn('"predicted_label":"real"', cli_res.output)

            # Malformed manifest plugins block raises structured ConfigError (not raw ValidationError)
            bad_manifest = run_dir / "bad_manifest.json"
            bad_manifest.write_text(
                '{"config": {"plugins": {"enabled": "not-a-list"}}}',
                encoding="utf-8",
            )
            with self.assertRaises(ConfigError) as cfg_err:
                load_manifest_plugin_registry(model_file, manifest_path=bad_manifest)
            self.assertEqual(cfg_err.exception.code, "YAM-CFG-001")


if __name__ == "__main__":
    unittest.main()
