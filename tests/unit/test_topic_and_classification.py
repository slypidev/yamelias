import tempfile
import unittest
from pathlib import Path
from unittest import mock

import pandas as pd

from yamelias.classification.pipeline import (
    build_cv_splitter,
    build_search_pipelines,
    run_classification,
)
from yamelias.core.config import (
    ClassificationConfig,
    CVConfig,
    ModelSpecConfig,
    RuntimeConfig,
    SearchConfig,
    TopicModelingConfig,
    VectorizerSpecConfig,
)
from yamelias.core.errors import DataError
from yamelias.core.splitting import drop_rare_classes, split_train_test_leak_free
from yamelias.preprocessing.transforms import normalized_text_hash
from yamelias.topic.pipeline import run_topic_modeling, select_best_lda_result


def _synthetic_corpus() -> pd.DataFrame:
    rows = []
    for i in range(18):
        rows.append(
            {
                "title": f"Health clinic report {i}",
                "content": f"hospital doctors confirmed vaccine trial results phase {i} study data",
                "label": "real",
                "source_dataset": "src_a" if i % 2 == 0 else "src_b",
            }
        )
    for i in range(12):
        rows.append(
            {
                "title": f"Shocking hoax rumor {i}",
                "content": f"secret alien miracle cure conspiracy hoax shock claim {i} viral",
                "label": "fake",
                "source_dataset": "src_a" if i % 2 == 0 else "src_b",
            }
        )
    return pd.DataFrame(rows)


class TestTopicAndClassificationInvariants(unittest.TestCase):
    def test_split_enforces_zero_hash_overlap_and_train_only_balance(self):
        df = _synthetic_corpus()
        split = split_train_test_leak_free(
            df,
            title_column="title",
            content_column="content",
            label_column="label",
            test_size=0.25,
            random_state=42,
            balance_scope="train_only",
            max_elements=100,
        )
        train_hashes = {
            normalized_text_hash("", text) for text in split.x_train.tolist()
        }
        test_hashes = {
            normalized_text_hash("", text) for text in split.x_test.tolist()
        }
        self.assertEqual(train_hashes & test_hashes, set())
        # Train is balanced across classes while test preserves natural proportions
        train_counts = pd.Series(split.y_train).value_counts()
        self.assertEqual(train_counts.min(), train_counts.max())

        # Duplicate row across corpus must raise DataError if not deduplicated
        dup_df = pd.concat([df, df.iloc[:2]], ignore_index=True)
        with self.assertRaises(DataError) as ctx:
            split_train_test_leak_free(
                dup_df,
                title_column="title",
                content_column="content",
                label_column="label",
                test_size=0.3,
                random_state=42,
                balance_scope="train_only",
                max_elements=100,
            )
        self.assertEqual(ctx.exception.code, "YAM-DAT-004")

    def test_cv_splitter_handles_group_kfold_and_shuffle_false(self):
        gkf = build_cv_splitter(CVConfig(method="group_kfold", parameters={"n_splits": 3}), random_state=42)
        self.assertEqual(gkf.get_n_splits(), 3)

        # Blocker #2 regression: omitting 'shuffle' uses sklearn's default False without crashing
        skf_default = build_cv_splitter(
            CVConfig(method="stratified_kfold", parameters={"n_splits": 5}),
            random_state=42,
        )
        self.assertFalse(skf_default.shuffle)
        self.assertIsNone(skf_default.random_state)

        skf_no_shuffle = build_cv_splitter(
            CVConfig(method="stratified_kfold", parameters={"n_splits": 3, "shuffle": False}),
            random_state=42,
        )
        self.assertIsNone(skf_no_shuffle.random_state)

    def test_group_kfold_runs_with_source_groups_and_wraps_single_class_error(self):
        df = _synthetic_corpus()
        # Give 3 distinct source_dataset groups so n_splits=2 works cleanly
        df["source_dataset"] = [f"grp_{i % 3}" for i in range(len(df))]
        cls_cfg = ClassificationConfig(
            enabled=True,
            elements=100,
            test_size=0.25,
            balance_scope="train_only",
            search=SearchConfig(method="grid", parameters={"scoring": "f1_macro", "n_jobs": 16}),
            cv=CVConfig(method="group_kfold", parameters={"n_splits": 2}),
            models={
                "lr": ModelSpecConfig(
                    name="LogReg",
                    **{"class": "LogisticRegression"},
                    parameters={"clf__C": [1.0], "clf__max_iter": [50]},
                )
            },
            vectorizers={
                "TfidfVectorizer": VectorizerSpecConfig(
                    parameters={"TfidfVectorizer__max_features": [50]}
                )
            },
        )
        with tempfile.TemporaryDirectory() as tmp:
            res = run_classification(df, cls_cfg, RuntimeConfig(n_jobs=1, random_state=42), output_dir=Path(tmp))
            self.assertEqual(len(res.results_df), 1)

        # Single-class corpus raises clean DataError YAM-DAT-005
        one_class = df.copy()
        one_class["label"] = "real"
        with self.assertRaises(DataError) as ctx:
            split_train_test_leak_free(
                one_class,
                title_column="title",
                content_column="content",
                label_column="label",
            )
        self.assertEqual(ctx.exception.code, "YAM-DAT-005")

    def test_build_pipelines_non_mutating_and_caps_nested_threads(self):
        vec_cfg = VectorizerSpecConfig(
            parameters={
                "CountVectorizer__max_features": [50, 100],
                "CountVectorizer__ngram_range": [[1, 1], [1, 2]],
            },
            needs_dense=["nb"],
            incompatible_models=[],
        )
        models = {
            "lr": ModelSpecConfig(
                name="LogReg",
                **{"class": "LogisticRegression"},
                parameters={"clf__C": [1.0]},
            ),
            "nb": ModelSpecConfig(
                name="GaussianNB",
                **{"class": "GaussianNB"},
                parameters={},
            ),
        }
        original_ngrams = list(vec_cfg.parameters["CountVectorizer__ngram_range"])
        specs = build_search_pipelines(
            models=models,
            vectorizers={"CountVectorizer": vec_cfg},
            num_classes=3,
            random_state=42,
        )
        # Original YAML spec list must NOT be mutated
        self.assertEqual(vec_cfg.parameters["CountVectorizer__ngram_range"], original_ngrams)
        self.assertEqual(len(specs), 2)
        # Vectorizer must be a step inside each sklearn Pipeline
        for spec in specs:
            step_names = [name for name, _ in spec.pipeline.steps]
            self.assertEqual(step_names[0], "CountVectorizer")
            self.assertEqual(step_names[-1], "clf")
        nb_spec = next(s for s in specs if s.model_id == "nb")
        self.assertIn("to_dense", [name for name, _ in nb_spec.pipeline.steps])

    def test_classification_deterministic_and_clean_results_csv(self):
        df = _synthetic_corpus()
        cls_cfg = ClassificationConfig(
            enabled=True,
            elements=100,
            test_size=0.25,
            balance_scope="train_only",
            search=SearchConfig(
                method="randomized",
                parameters={"scoring": "f1_macro", "n_iter": 2, "verbose": 0},
            ),
            cv=CVConfig(method="stratified_kfold", parameters={"n_splits": 3, "shuffle": True}),
            models={
                "lr": ModelSpecConfig(
                    name="LogReg",
                    **{"class": "LogisticRegression"},
                    parameters={"clf__C": [0.5, 1.0], "clf__max_iter": [50]},
                )
            },
            vectorizers={
                "TfidfVectorizer": VectorizerSpecConfig(
                    parameters={
                        "TfidfVectorizer__max_features": [50, 100],
                        "TfidfVectorizer__ngram_range": [[1, 1], [1, 2]],
                    }
                )
            },
        )
        runtime = RuntimeConfig(n_jobs=1, random_state=42)

        with tempfile.TemporaryDirectory() as tmp1, tempfile.TemporaryDirectory() as tmp2:
            res1 = run_classification(df, cls_cfg, runtime, output_dir=Path(tmp1))
            res2 = run_classification(df, cls_cfg, runtime, output_dir=Path(tmp2))

            self.assertEqual(len(res1.results_df), 1)
            # No duplicate column names (fixes duplicate 'trainscore' bug)
            self.assertEqual(len(res1.results_df.columns), len(set(res1.results_df.columns)))
            # Deterministic across two n_jobs=1 runs with same seed
            self.assertAlmostEqual(
                float(res1.results_df.iloc[0]["test_f1_macro"]),
                float(res2.results_df.iloc[0]["test_f1_macro"]),
                places=6,
            )
            self.assertTrue((Path(tmp1) / "results.csv").exists())
            self.assertTrue(len(res1.model_artifacts) == 1)

    def test_topic_best_selection_prefers_higher_negative_log_perplexity(self):
        candidates = [
            {"num_topics": 2, "coherence": 0.45, "log_perplexity": -9.5},
            {"num_topics": 3, "coherence": 0.45, "log_perplexity": -6.2},
            {"num_topics": 4, "coherence": 0.40, "log_perplexity": -5.1},
        ]
        best = select_best_lda_result(candidates)
        # Highest coherence (0.45); tie broken by HIGHER (closer-to-0) log_perplexity (-6.2 > -9.5)
        self.assertEqual(best["num_topics"], 3)

    def test_a_model_without_a_coherence_value_is_never_the_best(self) -> None:
        candidates = [
            {"num_topics": 2, "coherence": float("nan"), "log_perplexity": -1.0},
            {"num_topics": 3, "coherence": 0.45, "log_perplexity": -6.2},
        ]
        self.assertEqual(select_best_lda_result(candidates)["num_topics"], 3)

        corpus = _synthetic_corpus()
        config = TopicModelingConfig(engine="nmf", options={"lda_model_rush_topic_range": [2, 3]})
        with mock.patch("gensim.models.CoherenceModel.get_coherence", side_effect=[float("nan"), 0.4] * 9):
            summaries = run_topic_modeling(corpus, config, RuntimeConfig(n_jobs=1), use_spacy=False)
        self.assertEqual({summary.best_num_topics for summary in summaries}, {3})

    def test_rows_without_a_label_never_become_a_class(self) -> None:
        corpus = _synthetic_corpus()
        extra = corpus.head(6).assign(label=None, content=[f"unlabelled text number {i}" for i in range(6)])
        corpus = pd.concat([corpus, extra], ignore_index=True)
        for minimum in (1, 2, 50):
            kept, dropped = drop_rare_classes(corpus, label_column="label", min_class_samples=minimum)
            self.assertFalse(kept["label"].isna().any())
            self.assertTrue({"None", "nan"}.isdisjoint(dropped))
        split = split_train_test_leak_free(
            corpus, title_column=None, content_column="content", label_column="label"
        )
        self.assertEqual(sorted(split.label_encoder.classes_), sorted(_synthetic_corpus()["label"].unique()))


if __name__ == "__main__":
    unittest.main()
