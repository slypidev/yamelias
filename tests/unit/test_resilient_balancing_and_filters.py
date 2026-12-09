import sys
import tempfile
import types
import unittest
from pathlib import Path
from unittest import mock

import pandas as pd
import yaml
from pydantic import ValidationError

from yamelias.cli.runner import _execute_topic_stage
from yamelias.core.config import (
    DatasetCleaningConfig,
    DatasetEntryConfig,
    DatasetPrepareConfig,
    DatasetVariablesConfig,
    PipelineConfig,
    RuntimeConfig,
    TopicModelingConfig,
    TopicOptionsConfig,
    load_and_validate_config,
)
from yamelias.core.errors import DataError
from yamelias.core.splitting import (
    balance_corpus,
    split_train_test_leak_free,
    split_train_test_temporal,
)
from yamelias.preprocessing.pipeline import prepare_dataset
from yamelias.topic.pipeline import run_topic_modeling


class TestResilientBalancingAndDatasetFilters(unittest.TestCase):
    def test_prepare_dataset_supports_constant_label_and_filter_rows(self):
        # Simulates Kaggle Fake.csv (no label column) + multilingual lang column
        raw = pd.DataFrame(
            {
                "title": ["T1", "T2", "T3", "T4"],
                "text": ["English article one", "Spanish article two", "English article three", "French four"],
                "lang": ["en", "ES", " en ", "fr"],
                "extra": [1, 2, 3, 4],
            }
        )
        entry = DatasetEntryConfig(
            file="Fake.csv",
            config=DatasetCleaningConfig(prepare_dataset=True),
            variables=DatasetVariablesConfig(title_column="title", content_text_column="text", label_column="label"),
            prepare=DatasetPrepareConfig(
                constant_label="fake",
                filter_rows={"lang": ["en", "es"]},
                reduce_to_cols=["title", "text"],
            ),
        )
        prepared = prepare_dataset(raw, entry)
        self.assertEqual(len(prepared), 3)
        self.assertEqual(prepared["label"].tolist(), ["fake", "fake", "fake"])
        self.assertEqual(list(prepared.columns), ["title", "text", "label"])

        # Missing filter_rows column raises structured YAM-DAT-003
        bad_entry = DatasetEntryConfig(
            file="Fake.csv",
            variables=DatasetVariablesConfig(title_column="title", content_text_column="text", label_column="label"),
            prepare=DatasetPrepareConfig(constant_label="fake", filter_rows={"missing_col": "en"}),
        )
        with self.assertRaises(DataError) as ctx:
            prepare_dataset(raw, bad_entry)
        self.assertEqual(ctx.exception.code, "YAM-DAT-003")

    def test_constant_label_survives_drop_cols_and_rejects_empty_string(self):
        raw = pd.DataFrame({"text": ["hello world", "second doc"], "label": ["old_a", "old_b"]})
        # With reduce_to_cols AND drop_cols targeting label column
        entry_with_reduce = DatasetEntryConfig(
            file="Fake.csv",
            variables=DatasetVariablesConfig(title_column=None, content_text_column="text", label_column="label"),
            prepare=DatasetPrepareConfig(
                constant_label="fake",
                drop_cols=["label"],
                reduce_to_cols=["text"],
            ),
        )
        out_reduce = prepare_dataset(raw, entry_with_reduce)
        self.assertEqual(out_reduce["label"].tolist(), ["fake", "fake"])
        self.assertEqual(list(out_reduce.columns), ["text", "label"])

        # Without reduce_to_cols, drop_cols=["label"] + constant_label="fake" also keeps the constant label
        entry_no_reduce = DatasetEntryConfig(
            file="Fake.csv",
            variables=DatasetVariablesConfig(title_column=None, content_text_column="text", label_column="label"),
            prepare=DatasetPrepareConfig(constant_label="fake", drop_cols=["label"]),
        )
        out_no_reduce = prepare_dataset(raw, entry_no_reduce)
        self.assertEqual(out_no_reduce["label"].tolist(), ["fake", "fake"])

        # Empty or whitespace constant_label rejected by config validation
        with self.assertRaises(ValidationError):
            DatasetPrepareConfig(constant_label="")
        with self.assertRaises(ValidationError):
            DatasetPrepareConfig(constant_label="   ")

    def test_filter_rows_handles_float_nan_columns_null_matching_and_warns_on_empty(self):
        raw = pd.DataFrame(
            {
                "text": ["a", "b", "c", "d"],
                "label": ["real", "fake", "real", "fake"],
                "year": [2020.0, float("nan"), 2021.0, 2020.0],
            }
        )
        # Integer filter value 2020 must match float64 2020.0 (int-with-NaN pandas column)
        entry_num = DatasetEntryConfig(
            file="news.csv",
            variables=DatasetVariablesConfig(title_column=None, content_text_column="text", label_column="label"),
            prepare=DatasetPrepareConfig(filter_rows={"year": 2020}),
        )
        out_num = prepare_dataset(raw, entry_num)
        self.assertEqual(out_num["text"].tolist(), ["a", "d"])

        # Null filter value matches missing rows
        entry_null = DatasetEntryConfig(
            file="news.csv",
            variables=DatasetVariablesConfig(title_column=None, content_text_column="text", label_column="label"),
            prepare=DatasetPrepareConfig(filter_rows={"year": None}),
        )
        out_null = prepare_dataset(raw, entry_null)
        self.assertEqual(out_null["text"].tolist(), ["b"])

        # Zero-row filter logs a warning
        entry_empty = DatasetEntryConfig(
            file="news.csv",
            variables=DatasetVariablesConfig(title_column=None, content_text_column="text", label_column="label"),
            prepare=DatasetPrepareConfig(filter_rows={"year": 1999}),
        )
        with self.assertLogs("yamelias.preprocessing.pipeline", level="WARNING") as logs:
            out_empty = prepare_dataset(raw, entry_empty)
        self.assertTrue(out_empty.empty)
        self.assertTrue(any("kept 0 rows" in msg for msg in logs.output))

    def test_yaml_coerces_null_prepare_collections(self):
        with tempfile.TemporaryDirectory() as tmp:
            cfg_path = Path(tmp) / "cfg.yml"
            cfg_path.write_text(
                yaml.safe_dump(
                    {
                        "preprocessing": {
                            "enabled": True,
                            "datasets": [
                                {
                                    "file": "a.csv",
                                    "prepare": {
                                        "drop_cols": None,
                                        "filter_rows": None,
                                        "mapping_data": None,
                                        "reduce_to_cols": None,
                                    },
                                }
                            ],
                        }
                    }
                ),
                encoding="utf-8",
            )
            cfg = load_and_validate_config(cfg_path)
            prep = cfg.preprocessing.datasets[0].prepare
            self.assertEqual(prep.drop_cols, [])
            self.assertEqual(prep.filter_rows, {})
            self.assertEqual(prep.mapping_data, {})

    def test_balance_strategies_and_min_class_samples_prevent_minority_bottleneck(self):
        rows = (
            [{"title": f"r{i}", "content": f"real clinical study text number {i}", "label": "real", "published_at": f"2025-01-{(i % 28) + 1:02d}"} for i in range(40)]
            + [{"title": f"f{i}", "content": f"fake rumor hoax text number {i}", "label": "fake", "published_at": f"2025-01-{(i % 28) + 1:02d}"} for i in range(30)]
            + [{"title": f"s{i}", "content": f"tiny satire joke text number {i}", "label": "satire", "published_at": f"2025-01-{i + 1:02d}"} for i in range(3)]
        )
        df = pd.DataFrame(rows)

        # cap_per_class keeps large classes intact instead of crushing them to 3 rows
        capped, dropped = balance_corpus(
            df,
            label_column="label",
            max_elements=60,
            strategy="cap_per_class",
            min_class_samples=1,
            random_state=42,
        )
        self.assertEqual(dropped, {})
        cap_counts = capped["label"].value_counts().to_dict()
        self.assertEqual(cap_counts["real"], 20)
        self.assertEqual(cap_counts["fake"], 20)
        self.assertEqual(cap_counts["satire"], 3)

        # none preserves natural counts up to max_elements
        natural, _ = balance_corpus(
            df,
            label_column="label",
            max_elements=200,
            strategy="none",
            min_class_samples=1,
            random_state=42,
        )
        self.assertEqual(len(natural), 73)

        # min_class_samples=10 drops 'satire' (3 rows) cleanly in stratified & temporal splits
        split_s = split_train_test_leak_free(
            df,
            title_column="title",
            content_column="content",
            label_column="label",
            test_size=0.2,
            balance_strategy="cap_per_class",
            min_class_samples=10,
            max_elements=100,
            random_state=42,
        )
        self.assertEqual(split_s.dropped_classes, {"satire": 3})
        self.assertEqual(sorted(split_s.label_encoder.classes_.tolist()), ["fake", "real"])

        split_t = split_train_test_temporal(
            df,
            title_column="title",
            content_column="content",
            label_column="label",
            date_column="published_at",
            test_size=0.2,
            balance_strategy="cap_per_class",
            min_class_samples=10,
            max_elements=100,
            random_state=42,
        )
        self.assertEqual(split_t.dropped_classes, {"satire": 3})
        self.assertEqual(sorted(split_t.label_encoder.classes_.tolist()), ["fake", "real"])

        # When min_class_samples leaves < 2 classes, both stratified & temporal raise clear YAM-DAT-005
        with self.assertRaises(DataError) as ctx_s:
            split_train_test_leak_free(
                df,
                title_column="title",
                content_column="content",
                label_column="label",
                test_size=0.2,
                min_class_samples=35,
                max_elements=100,
                random_state=42,
            )
        self.assertEqual(ctx_s.exception.code, "YAM-DAT-005")

        with self.assertRaises(DataError) as ctx_t:
            split_train_test_temporal(
                df,
                title_column="title",
                content_column="content",
                label_column="label",
                date_column="published_at",
                test_size=0.2,
                min_class_samples=50,
                max_elements=100,
                random_state=42,
            )
        self.assertEqual(ctx_t.exception.code, "YAM-DAT-005")
        self.assertIn("min_class_samples=50", ctx_t.exception.cause)

    def test_topic_modeling_auto_relaxes_filter_dtm_and_never_renders_blank_report(self):
        rows = (
            [{"content": f"vaccine clinical trial hospital patient safety dose {i}", "label": "real"} for i in range(12)]
            + [{"content": f"miracle herbal hoax conspiracy viral rumor potion {i}", "label": "fake"} for i in range(12)]
            + [{"content": f"rare satire article {i}", "label": "satire"} for i in range(2)]
        )
        df = pd.DataFrame(rows)

        # Impossible filter_dtm (no_below=10, no_above=0.1) would previously yield [] silently
        for engine in ("lda", "nmf"):
            cfg = TopicModelingConfig(
                enabled=True,
                engine=engine,
                elements=100,
                balance_strategy="cap_per_class",
                min_class_samples=5,
                options=TopicOptionsConfig(
                    filter_dtm=True,
                    dtm_filter_no_below=10,
                    dtm_filter_no_above=0.1,
                    lda_model_rush=True,
                    lda_model_rush_topic_range=[2, 3],
                ),
            )
            summaries = run_topic_modeling(
                df,
                cfg,
                RuntimeConfig(n_jobs=1, random_state=42),
                use_spacy=False,
                render_pyldavis=False,
            )
            by_label = {s.label: s for s in summaries}
            self.assertEqual(set(by_label.keys()), {"fake", "real", "satire"})
            self.assertIsNotNone(by_label["satire"].skipped_reason)
            self.assertIn("min_class_samples=5", by_label["satire"].skipped_reason or "")
            for active in ("fake", "real"):
                self.assertIsNone(by_label[active].skipped_reason)
                self.assertTrue(len(by_label[active].trials) >= 1)
                self.assertIsNotNone(by_label[active].warning_note)
                self.assertIn("unfiltered vocabulary", by_label[active].warning_note or "")

        # Verify rendered HTML report includes both warning notes and skipped diagnostics
        with tempfile.TemporaryDirectory() as tmp:
            p_cfg = PipelineConfig(
                topic_modeling=TopicModelingConfig(
                    enabled=True,
                    engine="lda",
                    elements=100,
                    balance_strategy="cap_per_class",
                    min_class_samples=5,
                    options=TopicOptionsConfig(
                        filter_dtm=True,
                        dtm_filter_no_below=10,
                        dtm_filter_no_above=0.1,
                        lda_model_rush=True,
                        lda_model_rush_topic_range=[2, 3],
                    ),
                )
            )
            out = _execute_topic_stage(
                df,
                p_cfg,
                RuntimeConfig(n_jobs=1, random_state=42),
                Path(tmp),
                use_spacy_topic=False,
            )
            html_text = Path(out["report"]).read_text(encoding="utf-8")
            self.assertIn("Skipped (Diagnostic)", html_text)
            self.assertIn("Warning:", html_text)

    def test_topic_modeling_logs_and_records_pyldavis_failure(self):
        df = pd.DataFrame(
            [{"content": f"vaccine clinical trial hospital patient safety dose {i}", "label": "real"} for i in range(10)]
        )
        cfg = TopicModelingConfig(
            enabled=True,
            engine="lda",
            elements=50,
            options=TopicOptionsConfig(
                filter_dtm=False,
                lda_model_rush=True,
                lda_model_rush_topic_range=[2, 3],
            ),
        )
        fake_pyldavis = types.ModuleType("pyLDAvis")
        fake_gensim_mod = types.ModuleType("pyLDAvis.gensim_models")

        def _boom(*_args, **_kwargs):
            raise RuntimeError("simulated mds failure")

        fake_gensim_mod.prepare = _boom  # type: ignore[attr-defined]
        fake_pyldavis.gensim_models = fake_gensim_mod  # type: ignore[attr-defined]

        with mock.patch.dict(
            sys.modules,
            {"pyLDAvis": fake_pyldavis, "pyLDAvis.gensim_models": fake_gensim_mod},
        ):
            with self.assertLogs("yamelias.topic.pipeline", level="WARNING") as logs:
                summaries = run_topic_modeling(
                    df,
                    cfg,
                    RuntimeConfig(n_jobs=1, random_state=42),
                    use_spacy=False,
                    render_pyldavis=True,
                )
        self.assertEqual(len(summaries), 1)
        self.assertIsNone(summaries[0].pyldavis_html)
        self.assertIn("pyLDAvis visualization unavailable: simulated mds failure", summaries[0].warning_note or "")
        self.assertTrue(any("pyLDAvis preparation failed" in msg for msg in logs.output))


if __name__ == "__main__":
    unittest.main()
