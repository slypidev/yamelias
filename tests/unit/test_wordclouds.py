import json
import sys
import tempfile
import tomllib
import unittest
from pathlib import Path
from unittest import mock

import pandas as pd
import yaml

from yamelias.cli.runner import run_pipeline
from yamelias.core.config import WordcloudConfig
from yamelias.core.errors import StepExecutionError
from yamelias.report.wordclouds import build_wordcloud_html_widget, generate_wordclouds


class TestWordcloudsFeature(unittest.TestCase):
    def test_unicode_spanish_and_cyrillic_tokens_and_invalid_colormap_error(self):
        df = pd.DataFrame(
            {
                "content": [
                    "La política española según el señor Núñez",
                    "наука данные исследование анализ",
                ],
                "label": ["es", "ru"],
            }
        )
        cfg = WordcloudConfig(
            enabled=True,
            corpus_wide=False,
            per_label=True,
            width=200,
            height=100,
            max_words=20,
        )
        with tempfile.TemporaryDirectory() as tmp:
            artifacts = generate_wordclouds(df, cfg, output_dir=Path(tmp), random_state=42)
            by_label = {art.label: dict(art.top_terms) for art in artifacts}
            self.assertIn("es", by_label)
            self.assertIn("ru", by_label)
            for expected in ("política", "española", "según", "señor", "núñez"):
                self.assertIn(expected, by_label["es"])
            for expected in ("наука", "данные", "исследование"):
                self.assertIn(expected, by_label["ru"])

            bad_cfg = WordcloudConfig(enabled=True, colormap="not_a_real_colormap_xyz")
            with self.assertRaises(StepExecutionError) as err_ctx:
                generate_wordclouds(df, bad_cfg, output_dir=Path(tmp))
            self.assertEqual(err_ctx.exception.code, "YAM-RUN-008")

    def test_generate_wordclouds_writes_valid_pngs_and_sanitizes_hostile_labels(self):
        df = pd.DataFrame(
            {
                "content": [
                    "vaccine hospital clinical doctors trial study",
                    "hospital vaccine medical report verified",
                    "alien hoax secret conspiracy viral rumor",
                    "conspiracy hoax shock alien viral claim",
                ],
                "label": [
                    "real",
                    "real",
                    "../<script>alert(1)</script>",
                    "../<script>alert(1)</script>",
                ],
            }
        )
        cfg = WordcloudConfig(
            enabled=True,
            corpus_wide=True,
            per_label=True,
            width=240,
            height=120,
            max_words=20,
        )
        with tempfile.TemporaryDirectory() as tmp:
            out_dir = Path(tmp) / "wordclouds"
            artifacts = generate_wordclouds(df, cfg, output_dir=out_dir, random_state=42)
            self.assertEqual(len(artifacts), 3)  # corpus + 2 labels

            for art in artifacts:
                self.assertEqual(art.image_path.parent.resolve(), out_dir.resolve())
                raw_bytes = art.image_path.read_bytes()
                self.assertTrue(raw_bytes.startswith(b"\x89PNG\r\n\x1a\n"))
                self.assertEqual(len(art.sha256), 64)

                widget = build_wordcloud_html_widget(art)
                self.assertIn("data:image/png;base64,", widget)
                self.assertNotIn("<script>", widget)

    def test_empty_text_corpus_returns_no_artifacts_without_crashing(self):
        df = pd.DataFrame({"content": ["", "   "], "label": ["a", "b"]})
        cfg = WordcloudConfig(enabled=True, corpus_wide=True, per_label=True, width=160, height=100)
        with tempfile.TemporaryDirectory() as tmp:
            artifacts = generate_wordclouds(df, cfg, output_dir=Path(tmp))
            self.assertEqual(artifacts, [])

    def test_missing_fonttools_is_not_told_as_a_damaged_font(self):
        df = pd.DataFrame({"content": ["some words to draw"]})
        cfg = WordcloudConfig(enabled=True, per_label=False)
        missing = {"fontTools": None, "fontTools.ttLib": None}
        with tempfile.TemporaryDirectory() as tmp, mock.patch.dict(sys.modules, missing):
            with self.assertRaises(StepExecutionError) as err_ctx:
                generate_wordclouds(df, cfg, output_dir=Path(tmp))
        self.assertEqual(err_ctx.exception.code, "YAM-RUN-007")
        self.assertIn("pip install fonttools", err_ctx.exception.hint)

    def test_fonttools_is_a_declared_dependency(self):
        project = Path(__file__).resolve().parents[2] / "pyproject.toml"
        declared = tomllib.loads(project.read_text(encoding="utf-8"))["project"]["dependencies"]
        self.assertTrue(any(name.startswith("fonttools") for name in declared))

    def test_run_pipeline_persists_wordcloud_artifacts_and_hashes_in_manifest(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            csv_path = root / "news.csv"
            pd.DataFrame(
                {
                    "title": ["Health note", "Medical trial", "Hoax claim", "Viral rumor"],
                    "content_text": [
                        "doctors hospital vaccine clinical study",
                        "vaccine medical trial data hospital",
                        "secret alien hoax conspiracy viral",
                        "alien rumor shock hoax conspiracy",
                    ],
                    "label": ["real", "real", "fake", "fake"],
                }
            ).to_csv(csv_path, index=False)

            cfg_path = root / "pipeline.yml"
            cfg_path.write_text(
                yaml.safe_dump(
                    {
                        "runtime": {"n_jobs": 1, "random_state": 42, "experiments_dir": str(root / "experiments")},
                        "storage": {"backend": "parquet", "path": str(root / "corpus.parquet"), "write_mode": "replace"},
                        "preprocessing": {
                            "enabled": True,
                            "datasets": [
                                {
                                    "file": str(csv_path),
                                    "config": {"filter_english": False, "remove_stopwords": False},
                                    "variables": {"title_column": "title", "content_text_column": "content_text", "label_column": "label"},
                                    "prepare": {"dropna": True, "drop_duplicates": False},
                                }
                            ],
                        },
                        "wordclouds": {
                            "enabled": True,
                            "corpus_wide": True,
                            "per_label": True,
                            "width": 200,
                            "height": 100,
                            "max_words": 20,
                        },
                    }
                ),
                encoding="utf-8",
            )
            summary = run_pipeline(cfg_path, detect_language=False)
            self.assertIn("wordclouds", summary)
            self.assertEqual(len(summary["wordclouds"]), 3)
            manifest = json.loads(Path(summary["manifest"]).read_text(encoding="utf-8"))
            wc_keys = [k for k in manifest["artifacts"] if k.startswith("wordcloud:")]
            self.assertEqual(len(wc_keys), 3)


if __name__ == "__main__":
    unittest.main()
