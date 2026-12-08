import json
import tempfile
import unittest
from pathlib import Path

import pandas as pd

from yamelias.classification.predict import predict_texts
from yamelias.cli.runner import run_pipeline


def _write_smoke_csv(path: Path) -> None:
    rows = []
    for i in range(16):
        rows.append(
            {
                "title": f"Clinic study update {i} #Health",
                "content_text": f"Doctors published vaccine trial results number {i} at https://t.co/{i}",
                "class": "real",
            }
        )
    for i in range(14):
        rows.append(
            {
                "title": f"Viral rumor alert {i} #Hoax",
                "content_text": f"Miracle secret conspiracy cure claim {i} shocked everyone www.fake.test/{i}",
                "class": "fake",
            }
        )
    pd.DataFrame(rows).to_csv(path, index=False, encoding="utf-8")


class TestSmokePipelineIntegration(unittest.TestCase):
    def _run_end_to_end(self, backend: str) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            csv_path = tmp_dir / "smoke.csv"
            _write_smoke_csv(csv_path)

            storage_file = (
                tmp_dir / "corpus.db" if backend == "sqlite" else tmp_dir / "corpus.parquet"
            )
            exp_dir = tmp_dir / "experiments"
            cfg_path = tmp_dir / f"smoke_{backend}.yml"
            cfg_path.write_text(
                f"""
runtime:
  n_jobs: 1
  random_state: 42
  experiments_dir: "{exp_dir.as_posix()}"

storage:
  backend: {backend}
  path: "{storage_file.as_posix()}"
  table: corpus
  write_mode: replace

preprocessing:
  enabled: true
  deduplicate_across_datasets: true
  datasets:
    - file: "{csv_path.as_posix()}"
      source_name: smoke_src
      config:
        filter_english: false
        remove_stopwords: false
        clean_links: true
        generate_report: false
      variables:
        title_column: title
        content_text_column: content_text
        label_column: class
      prepare:
        dropna: true
        mapping_data:
          class:
            real: real
            fake: fake

topic_modeling:
  enabled: false

classification:
  enabled: true
  elements: 100
  test_size: 0.25
  balance_scope: train_only
  search:
    method: randomized
    parameters:
      scoring: f1_macro
      n_iter: 2
      verbose: 0
  cv:
    method: stratified_kfold
    parameters:
      n_splits: 3
      shuffle: true
  models:
    lr:
      name: Logistic Regression
      class: LogisticRegression
      parameters:
        clf__C: [0.5, 1.0]
        clf__max_iter: [50]
  vectorizers:
    TfidfVectorizer:
      parameters:
        TfidfVectorizer__max_features: [50, 100]
        TfidfVectorizer__ngram_range: [[1, 1], [1, 2]]
""",
                encoding="utf-8",
            )

            # Run twice to verify storage idempotence & disabled-step dir suppression
            res1 = run_pipeline(cfg_path, detect_language=False)
            res2 = run_pipeline(cfg_path, detect_language=False)

            self.assertEqual(res1["corpus_rows"], 30)
            self.assertEqual(res2["corpus_rows"], 30)
            run_dir = Path(res2["run_dir"])
            self.assertFalse((run_dir / "topic_modeling").exists())
            self.assertTrue((run_dir / "classification" / "results.csv").exists())
            self.assertTrue((run_dir / "manifest.json").exists())

            manifest = json.loads((run_dir / "manifest.json").read_text(encoding="utf-8"))
            self.assertEqual(manifest["random_state"], 42)
            self.assertTrue(len(manifest["input_hash"]) == 64)

    def test_end_to_end_sqlite_smoke(self):
        self._run_end_to_end("sqlite")

    def test_end_to_end_parquet_smoke(self):
        self._run_end_to_end("parquet")

    def test_per_step_only_stage_parallel_stages_and_verified_predict(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            csv_path = tmp_dir / "smoke.csv"
            _write_smoke_csv(csv_path)

            pq_path = tmp_dir / "corpus.parquet"
            exp_dir = tmp_dir / "experiments"
            cfg_path = tmp_dir / "parallel_smoke.yml"
            cfg_path.write_text(
                f"""
runtime:
  n_jobs: 2
  random_state: 42
  parallel_stages: true
  experiments_dir: "{exp_dir.as_posix()}"

storage:
  backend: parquet
  path: "{pq_path.as_posix()}"
  write_mode: replace

preprocessing:
  enabled: true
  datasets:
    - file: "{csv_path.as_posix()}"
      source_name: smoke_src
      config:
        filter_english: false
        remove_stopwords: false
      variables:
        title_column: title
        content_text_column: content_text
        label_column: class
      prepare:
        dropna: true
        mapping_data:
          class:
            real: real
            fake: fake

topic_modeling:
  enabled: true
  elements: 30
  options:
    lda_model_rush: true
    lda_model_rush_topic_range: [2, 3]

classification:
  enabled: true
  elements: 100
  test_size: 0.25
  search:
    method: grid
    parameters:
      scoring: f1_macro
  cv:
    method: stratified_kfold
    parameters:
      n_splits: 3
      shuffle: true
  models:
    lr:
      name: Logistic Regression
      class: LogisticRegression
      parameters:
        clf__C: [1.0]
        clf__max_iter: [50]
  vectorizers:
    TfidfVectorizer:
      parameters:
        TfidfVectorizer__max_features: [50]
""",
                encoding="utf-8",
            )

            # 1. Run ONLY preprocessing stage first
            prep_res = run_pipeline(cfg_path, only_stage="preprocessing", detect_language=False)
            self.assertEqual(prep_res["corpus_rows"], 30)
            self.assertFalse((Path(prep_res["run_dir"]) / "classification").exists())

            # 2. Run full pipeline with parallel_stages=True (topic + classification concurrently)
            full_res = run_pipeline(cfg_path, detect_language=False, use_spacy_topic=False)
            self.assertEqual(len(full_res["reports"]), 2)
            self.assertEqual(len(full_res["model_paths"]), 1)

            # 3. Run SHA-256-verified prediction directly against the produced model + manifest
            model_path = next(iter(full_res["model_paths"].values()))
            preds = predict_texts(
                ["doctors published vaccine trial results", "miracle secret conspiracy cure hoax"],
                model_path=model_path,
                manifest_path=full_res["manifest"],
            )
            self.assertEqual(preds["predicted_label"].tolist(), ["real", "fake"])


if __name__ == "__main__":
    unittest.main()
