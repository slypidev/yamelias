import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import pandas as pd

from yamelias.classification.pipeline import run_classification
from yamelias.classification.predict import predict_file, predict_texts, verify_and_load_model
from yamelias.core.config import (
    ClassificationConfig,
    CVConfig,
    DatasetCleaningConfig,
    ModelSpecConfig,
    PipelineConfig,
    RuntimeConfig,
    SearchConfig,
    VectorizerSpecConfig,
)
from yamelias.core.errors import StepExecutionError
from yamelias.core.manifest import write_manifest


def _train_temp_model(
    run_dir: Path,
    *,
    model_class: str = "LogisticRegression",
    model_params: dict | None = None,
    cleaning_cfg: DatasetCleaningConfig | None = None,
) -> tuple[Path, Path]:
    rows = []
    for i in range(12):
        rows.append(
            {
                "title": f"Hospital report {i}",
                "content": f"doctors confirmed clinical vaccine trial study {i}",
                "label": "real",
            }
        )
        rows.append(
            {
                "title": f"Alien hoax {i}",
                "content": f"secret miracle conspiracy alien shock rumor {i}",
                "label": "fake",
            }
        )
    df = pd.DataFrame(rows)
    cls_cfg = ClassificationConfig(
        enabled=True,
        elements=100,
        test_size=0.25,
        search=SearchConfig(method="grid", parameters={"scoring": "f1_macro"}),
        cv=CVConfig(method="stratified_kfold", parameters={"n_splits": 3, "shuffle": True}),
        models={
            "m1": ModelSpecConfig(
                name=model_class,
                **{"class": model_class},
                parameters=model_params if model_params is not None else {"clf__C": [1.0], "clf__max_iter": [50]},
            )
        },
        vectorizers={"TfidfVectorizer": VectorizerSpecConfig(parameters={"TfidfVectorizer__max_features": [50]})},
    )
    cls_dir = run_dir / "classification"
    res = run_classification(df, cls_cfg, RuntimeConfig(n_jobs=1, random_state=42), output_dir=cls_dir)
    slug, info = next(iter(res.model_artifacts.items()))
    meta = {"label_classes": res.label_classes}
    if cleaning_cfg is not None:
        meta["cleaning_config"] = cleaning_cfg.model_dump(mode="json")
    manifest_path = write_manifest(
        run_dir,
        config=PipelineConfig(),
        artifacts={f"model:{slug}": info["sha256"]},
        model_metadata=meta,
    )
    return Path(info["path"]), manifest_path


class TestVerifiedPredict(unittest.TestCase):
    def test_verified_predict_texts_and_file_decodes_labels_and_confidence(self):
        with tempfile.TemporaryDirectory() as tmp:
            run_dir = Path(tmp)
            model_path, manifest_path = _train_temp_model(run_dir)

            preds = predict_texts(
                [
                    "doctors confirmed clinical vaccine study",
                    "secret alien miracle conspiracy hoax",
                ],
                model_path=model_path,
                manifest_path=manifest_path,
            )
            self.assertEqual(len(preds), 2)
            self.assertEqual(preds["predicted_label"].tolist(), ["real", "fake"])
            self.assertIn("confidence", preds.columns)
            self.assertTrue((preds["confidence"] > 0.5).all())

            in_csv = run_dir / "unseen.csv"
            out_csv = run_dir / "preds.csv"
            pd.DataFrame({"content": ["clinical vaccine trial doctors"]}).to_csv(in_csv, index=False)
            file_preds = predict_file(
                in_csv,
                model_path=model_path,
                text_column="content",
                output_path=out_csv,
            )
            self.assertTrue(out_csv.exists())
            self.assertEqual(file_preds["predicted_label"].tolist(), ["real"])

    def test_tampered_joblib_blocked_before_joblib_load(self):
        with tempfile.TemporaryDirectory() as tmp:
            run_dir = Path(tmp)
            model_path, manifest_path = _train_temp_model(run_dir)
            # Tamper with pickle bytes
            with model_path.open("ab") as fh:
                fh.write(b"TAMPERED")

            with patch("yamelias.classification.predict.joblib.load") as mock_load:
                with self.assertRaises(StepExecutionError) as ctx:
                    verify_and_load_model(model_path, manifest_path=manifest_path)
                self.assertEqual(ctx.exception.code, "YAM-RUN-006")
                mock_load.assert_not_called()

    def test_missing_manifest_rejected_before_joblib_load(self):
        with tempfile.TemporaryDirectory() as tmp:
            fake_model = Path(tmp) / "unregistered.joblib"
            fake_model.write_bytes(b"not-a-pickle")
            with patch("yamelias.classification.predict.joblib.load") as mock_load:
                with self.assertRaises(StepExecutionError) as ctx:
                    verify_and_load_model(fake_model)
                self.assertEqual(ctx.exception.code, "YAM-RUN-006")
                mock_load.assert_not_called()

    def test_predict_applies_training_cleaning_handles_linear_svc_and_rejects_empty_bad_model(self):
        with tempfile.TemporaryDirectory() as tmp:
            run_dir = Path(tmp)
            clean_cfg = DatasetCleaningConfig(
                filter_english=True,
                clean_links=True,
                lowercase=True,
                remove_stopwords=False,
            )
            model_path, manifest_path = _train_temp_model(
                run_dir,
                model_class="LinearSVC",
                model_params={"clf__C": [1.0]},
                cleaning_cfg=clean_cfg,
            )

            # Blocker 1 + non-predict_proba regression:
            # Raw messy text is cleaned via manifest's cleaning_config before model.predict,
            # and LinearSVC (no predict_proba) still emits consistent 'confidence' column (None).
            preds = predict_texts(
                [
                    "BREAKING!! https://t.co/spam DOCTORS confirmed clinical vaccine study!!!",
                    "SHOCK!! www.hoax.test SECRET alien miracle conspiracy hoax!!!",
                ],
                model_path=model_path,
                manifest_path=manifest_path,
            )
            self.assertEqual(preds["predicted_label"].tolist(), ["real", "fake"])
            self.assertIn("confidence", preds.columns)
            self.assertTrue(preds["confidence"].isna().all())

            # Empty input must STILL verify model and fail on missing/bad model path
            with self.assertRaises(StepExecutionError) as ctx:
                predict_texts([], model_path=run_dir / "does_not_exist.joblib")
            self.assertEqual(ctx.exception.code, "YAM-RUN-006")

    def test_predict_requires_cleaning_dataset_when_training_datasets_differ(self):
        import json

        from yamelias.core.errors import ConfigError

        with tempfile.TemporaryDirectory() as tmp:
            run_dir = Path(tmp)
            model_path, manifest_path = _train_temp_model(run_dir)
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            manifest["model_metadata"] = {
                "label_classes": manifest["model_metadata"]["label_classes"],
                "cleaning_configs_by_dataset": {
                    "news_a": {
                        "cleaning_config": DatasetCleaningConfig(
                            filter_language=False, lowercase=True, remove_stopwords=False
                        ).model_dump(mode="json")
                    },
                    "news_b": {
                        "cleaning_config": DatasetCleaningConfig(
                            filter_language=False, lowercase=False, remove_stopwords=False
                        ).model_dump(mode="json")
                    },
                },
            }
            manifest_path.write_text(json.dumps(manifest), encoding="utf-8")

            with self.assertRaises(ConfigError) as err_ctx:
                predict_texts(["doctors hospital vaccine"], model_path=model_path, manifest_path=manifest_path)
            self.assertIn("cleaning_dataset", err_ctx.exception.hint or err_ctx.exception.cause)

            preds = predict_texts(
                ["doctors hospital vaccine"],
                model_path=model_path,
                manifest_path=manifest_path,
                cleaning_dataset="news_a",
            )
            self.assertEqual(preds["predicted_label"].tolist(), ["real"])

    def test_collect_cleaning_metadata_disambiguates_duplicate_dataset_names(self):
        import json

        from yamelias.cli.runner import _collect_cleaning_metadata
        from yamelias.core.config import DatasetEntryConfig, PipelineConfig, PreprocessingConfig
        from yamelias.core.errors import ConfigError

        cfg = PipelineConfig(
            preprocessing=PreprocessingConfig(
                enabled=True,
                datasets=[
                    DatasetEntryConfig(
                        file="a/train.csv",
                        config=DatasetCleaningConfig(filter_language=False, lowercase=True, remove_stopwords=False),
                    ),
                    DatasetEntryConfig(
                        file="b/train.csv",
                        config=DatasetCleaningConfig(filter_language=False, lowercase=False, remove_stopwords=False),
                    ),
                ],
            )
        )
        meta = _collect_cleaning_metadata(cfg)
        by_ds = meta["cleaning_configs_by_dataset"]
        self.assertEqual(len(by_ds), 2)
        self.assertNotIn("cleaning_config", meta)

        with tempfile.TemporaryDirectory() as tmp:
            run_dir = Path(tmp)
            model_path, manifest_path = _train_temp_model(run_dir)
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            manifest["model_metadata"] = {
                "label_classes": manifest["model_metadata"]["label_classes"],
                **meta,
            }
            manifest_path.write_text(json.dumps(manifest), encoding="utf-8")

            with self.assertRaises(ConfigError):
                predict_texts(["doctors hospital vaccine"], model_path=model_path, manifest_path=manifest_path)

            chosen = next(iter(by_ds))
            preds = predict_texts(
                ["doctors hospital vaccine"],
                model_path=model_path,
                manifest_path=manifest_path,
                cleaning_dataset=chosen,
            )
            self.assertEqual(preds["predicted_label"].tolist(), ["real"])


if __name__ == "__main__":
    unittest.main()
