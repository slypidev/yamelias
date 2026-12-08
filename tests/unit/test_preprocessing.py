import tempfile
import unittest
from pathlib import Path

import pandas as pd

from yamelias.core.config import (
    DatasetCleaningConfig,
    DatasetEntryConfig,
    DatasetPrepareConfig,
    DatasetVariablesConfig,
    PreprocessingConfig,
)
from yamelias.core.errors import ConfigError, DataError, PluginError
from yamelias.core.plugins import PluginRegistry, PluginSpec
from yamelias.preprocessing.io import read_input_file
from yamelias.preprocessing.pipeline import (
    preprocess_dataset,
    profile_dataset,
    run_preprocessing,
)
from yamelias.preprocessing.registry import list_builtin_transforms
from yamelias.preprocessing.transforms import clean_text_pipeline, normalized_text_hash


class TestPreprocessingOverhaul(unittest.TestCase):
    def test_p1_p2_p3_p5_no_word_gluing_urls_stripped_whitespace_last(self):
        cfg = DatasetCleaningConfig(
            filter_english=True,
            preserve_emojis=True,
            clean_n=True,
            clean_t=True,
            clean_links=True,
            lowercase=True,
            fix_contractions=True,
            remove_stopwords=False,
            remove_whitespace=True,
        )
        # P1 + P2 + P3: punctuation/newlines/tabs must become spaces, URLs stripped cleanly
        out1 = clean_text_pipeline(
            "Masks work.\nRead more:\twww.who.int/covid pic.twitter.com/AbC1 https://t.co/xyz now!",
            cfg,
            detect_language=False,
        )
        self.assertEqual(out1, "masks work read more now")

        out2 = clean_text_pipeline("Wow!!This is FAKE,really?", cfg, detect_language=False)
        self.assertEqual(out2, "wow this is fake really")

        # Emoji preservation when preserve_emojis=True
        out3 = clean_text_pipeline("Breaking news 🚀🔥 check https://example.com", cfg, detect_language=False)
        self.assertIn("🚀", out3)
        self.assertIn("🔥", out3)
        self.assertNotIn("example", out3)

    def test_p7_p8_stopwords_additive_and_keep_negations(self):
        cfg_keep_neg = DatasetCleaningConfig(
            remove_stopwords=True,
            custom_stopwords=True,
            keep_negations=True,
            filter_english=False,
        )
        # P7: custom_stopwords=True with empty list must STILL remove base stopwords
        # P8: keep_negations=True preserves 'not' and 'no'
        out = clean_text_pipeline(
            "this is not a fake story and there is no evidence",
            cfg_keep_neg,
            extra_stopwords=["story"],
            base_stopwords={"this", "is", "a", "and", "there", "not", "no"},
            detect_language=False,
        )
        self.assertIn("not", out.split())
        self.assertIn("no", out.split())
        self.assertNotIn("story", out.split())
        self.assertNotIn("this", out.split())

    def test_p6_p9_p10_p11_p16_dataset_prep_labels_dedup_tags_and_no_mutation(self):
        raw = pd.DataFrame(
            {
                "id": [1, 2, 3, 4],
                "title": ["Title #Covid @WHO", "Title #Covid @WHO", "Other Title", "Bad Row"],
                "content_text": [
                    "Body #Health @CDC",
                    "Different body text",
                    "Check https://t.co/123 #News",
                    "Body with extra null",
                ],
                "class": ["REAL", "real", "Fake", "fake"],
                "unused_meta": [None, "ok", None, "ok"],
                "drop_me": ["x", "y", "z", "w"],
            }
        )
        raw_copy = raw.copy(deep=True)
        entry = DatasetEntryConfig(
            file="inline.csv",
            source_name="unit_src",
            config=DatasetCleaningConfig(
                filter_english=False,
                remove_stopwords=False,
                separate_hashtags_mentions=True,
                strip_hashtags_mentions_from_text=False,
            ),
            variables=DatasetVariablesConfig(
                title_column="title",
                content_text_column="content_text",
                label_column="class",
            ),
            prepare=DatasetPrepareConfig(
                dropna=True,
                drop_cols=["drop_me"],
                mapping_data={"class": {"real": "real", "fake": "fake"}},
                drop_duplicates_on_col=["title", "content_text"],
                reduce_to_cols=["title", "content_text", "class"],
            ),
        )

        cleaned = preprocess_dataset(raw, entry, detect_language=False)

        # P12: caller DataFrame not mutated
        pd.testing.assert_frame_equal(raw, raw_copy)
        # P9 + P10 + P11: row 1 & 2 share title but differ on content -> BOTH kept; unused_meta NaN doesn't drop rows
        self.assertEqual(len(cleaned), 4)
        self.assertNotIn("drop_me", cleaned.columns)
        # P6: case-insensitive mapping -> zero 'nan' class
        self.assertEqual(set(cleaned["label"].tolist()), {"real", "fake"})
        # P16: title + content hashtags & mentions merged (not overwritten)
        row0_tags = set(cleaned.iloc[0]["hashtags"].split())
        row0_mentions = set(cleaned.iloc[0]["mentions"].split())
        self.assertEqual(row0_tags, {"#Covid", "#Health"})
        self.assertEqual(row0_mentions, {"@WHO", "@CDC"})
        self.assertEqual(cleaned.iloc[0]["source_dataset"], "unit_src")

    def test_p6_unmapped_label_raises_data_error(self):
        raw = pd.DataFrame(
            {
                "title": ["t1"],
                "content_text": ["hello world"],
                "class": ["Explanatory"],
            }
        )
        entry = DatasetEntryConfig(
            file="inline.csv",
            config=DatasetCleaningConfig(filter_english=False, remove_stopwords=False),
            variables=DatasetVariablesConfig(
                title_column="title",
                content_text_column="content_text",
                label_column="class",
            ),
            prepare=DatasetPrepareConfig(
                mapping_data={"class": {"real": "real", "fake": "fake"}},
                unmapped_label_policy="error",
            ),
        )
        with self.assertRaises(DataError) as ctx:
            preprocess_dataset(raw, entry, detect_language=False)
        self.assertEqual(ctx.exception.code, "YAM-DAT-002")

    def test_post_cleaning_cross_dataset_deduplication_and_thermal_safe_profiler(self):
        with tempfile.TemporaryDirectory() as tmp:
            p1 = Path(tmp) / "a.csv"
            p2 = Path(tmp) / "b.csv"
            # Same text once URLs differ -> must collapse to 1 row across datasets!
            pd.DataFrame(
                {
                    "title": ["Breaking Alert", "Unique Story"],
                    "content_text": [
                        "Vaccines are safe https://t.co/aaa111",
                        "Local hospital opens new wing",
                    ],
                    "class": ["real", "real"],
                }
            ).to_csv(p1, index=False)
            pd.DataFrame(
                {
                    "title": ["Breaking Alert"],
                    "content_text": ["Vaccines are safe https://t.co/bbb222"],
                    "class": ["real"],
                }
            ).to_csv(p2, index=False)

            prep_cfg = PreprocessingConfig(
                enabled=True,
                deduplicate_across_datasets=True,
                datasets=[
                    DatasetEntryConfig(
                        file=str(p1),
                        source_name="ds_a",
                        config=DatasetCleaningConfig(filter_english=False, remove_stopwords=False),
                        variables=DatasetVariablesConfig(
                            title_column="title",
                            content_text_column="content_text",
                            label_column="class",
                        ),
                        prepare=DatasetPrepareConfig(dropna=True),
                    ),
                    DatasetEntryConfig(
                        file=str(p2),
                        source_name="ds_b",
                        config=DatasetCleaningConfig(filter_english=False, remove_stopwords=False),
                        variables=DatasetVariablesConfig(
                            title_column="title",
                            content_text_column="content_text",
                            label_column="class",
                        ),
                        prepare=DatasetPrepareConfig(dropna=True),
                    ),
                ],
            )
            merged, profiles = run_preprocessing(prep_cfg, detect_language=False)
            self.assertEqual(len(merged), 2)
            hashes = [normalized_text_hash(r.title, r.content) for r in merged.itertuples()]
            self.assertEqual(len(hashes), len(set(hashes)))
            self.assertEqual(profiles, [])  # generate_report=False by default

            prof = profile_dataset(merged, text_column="content", label_column="label", max_rows=1)
            self.assertEqual(prof["sampled_rows"], 1)
            self.assertEqual(prof["total_rows"], 2)

    def test_read_input_file_rejects_missing_or_unsupported(self):
        with self.assertRaises(DataError):
            read_input_file("nonexistent_file.csv")
        with tempfile.TemporaryDirectory() as tmp:
            bad = Path(tmp) / "data.txt"
            bad.write_text("hello", encoding="utf-8")
            with self.assertRaises(DataError) as ctx:
                read_input_file(bad)
            self.assertEqual(ctx.exception.code, "YAM-DAT-001")

    def test_empty_after_drop_and_curly_apostrophe_negation(self):
        # Blocker #3 regression: dropping all rows must return empty DataFrame cleanly
        raw = pd.DataFrame(
            {"title": ["t1"], "content_text": ["hello"], "class": ["UnknownLabel"]}
        )
        entry = DatasetEntryConfig(
            file="inline.csv",
            config=DatasetCleaningConfig(filter_english=False, remove_stopwords=False),
            variables=DatasetVariablesConfig(
                title_column="title",
                content_text_column="content_text",
                label_column="class",
            ),
            prepare=DatasetPrepareConfig(
                mapping_data={"class": {"real": "real", "fake": "fake"}},
                unmapped_label_policy="drop",
            ),
        )
        empty_out = preprocess_dataset(raw, entry, detect_language=False)
        self.assertTrue(empty_out.empty)

        # Minor fix regression: curly apostrophe don’t preserves negation 'not'
        cfg = DatasetCleaningConfig(
            filter_english=True,
            lowercase=True,
            fix_contractions=True,
            remove_stopwords=True,
            keep_negations=True,
        )
        cleaned = clean_text_pipeline(
            "I don\u2019t like this movie",
            cfg,
            base_stopwords={"i", "do", "this", "not"},
            detect_language=False,
        )
        self.assertIn("not", cleaned.split())

    def test_composable_transforms_registry_with_plugin_and_unknown_rejection(self):
        self.assertIn("lowercase", list_builtin_transforms())
        registry = PluginRegistry()
        registry.register(
            PluginSpec(
                name="redact_covid",
                kind="preprocessor",
                factory=lambda text: text.replace("covid", "[topic]"),
                version="0.1.0",
            )
        )
        cfg = DatasetCleaningConfig(
            transforms=["strip_urls_and_emails", "lowercase", "redact_covid", "collapse_whitespace"]
        )
        out = clean_text_pipeline(
            "COVID update at https://example.com  now",
            cfg,
            plugin_registry=registry,
        )
        self.assertEqual(out, "[topic] update at now")

        bad_cfg = DatasetCleaningConfig(transforms=["lowercase", "nonexistent_step"])
        with self.assertRaises(ConfigError) as ctx:
            clean_text_pipeline("hello", bad_cfg, plugin_registry=registry)
        self.assertEqual(ctx.exception.code, "YAM-CFG-010")

        # Plugin returning None becomes empty string (never literal "None"); raising plugin wraps as YAM-PLG-005
        registry.register(
            PluginSpec(name="returns_none", kind="preprocessor", factory=lambda _t: None)
        )
        registry.register(
            PluginSpec(name="explodes", kind="preprocessor", factory=lambda _t: 1 / 0)
        )
        none_out = clean_text_pipeline(
            "hello", DatasetCleaningConfig(transforms=["returns_none"]), plugin_registry=registry
        )
        self.assertEqual(none_out, "")
        with self.assertRaises(PluginError) as pctx:
            clean_text_pipeline(
                "hello", DatasetCleaningConfig(transforms=["explodes"]), plugin_registry=registry
            )
        self.assertEqual(pctx.exception.code, "YAM-PLG-005")

        # Unknown transform caught up front even on empty DataFrame
        empty_df = pd.DataFrame({"title": [], "content_text": [], "class": []})
        empty_entry = DatasetEntryConfig(
            file="empty.csv",
            config=DatasetCleaningConfig(transforms=["nonexistent_step"]),
            variables=DatasetVariablesConfig(
                title_column="title", content_text_column="content_text", label_column="class"
            ),
        )
        with self.assertRaises(ConfigError) as ectx:
            preprocess_dataset(empty_df, empty_entry, detect_language=False)
        self.assertEqual(ectx.exception.code, "YAM-CFG-010")


if __name__ == "__main__":
    unittest.main()
