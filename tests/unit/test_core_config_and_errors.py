import json
import os
import tempfile
import unittest
from pathlib import Path

from yamelias.core.config import (
    PipelineConfig,
    TopicModelingConfig,
    expand_env_vars,
    load_and_validate_config,
    redact_config,
)
from yamelias.core.errors import ConfigError, YameliasError
from yamelias.core.manifest import sha256_file, write_manifest
from yamelias.core.options import validate_settings


class TestCoreErrorsAndConfig(unittest.TestCase):
    def test_error_format_and_serialization(self):
        err = ConfigError(
            code="YAM-CFG-001",
            cause="Missing required field",
            origin="classification.test_size",
            hint="Set test_size between 0.05 and 0.95",
        )
        self.assertIsInstance(err, YameliasError)
        self.assertIn("YAM-CFG-001", str(err))
        self.assertIn("classification.test_size", str(err))
        payload = err.to_dict()
        self.assertEqual(payload["code"], "YAM-CFG-001")
        self.assertEqual(payload["stage"], "config")
        self.assertEqual(payload["origin"], "classification.test_size")

    def test_expand_env_vars_supports_defaults_and_rejects_missing(self):
        os.environ["YAMELIAS_TEST_TOKEN"] = "resolved_val"
        try:
            self.assertEqual(expand_env_vars("${YAMELIAS_TEST_TOKEN}"), "resolved_val")
            self.assertEqual(expand_env_vars("${YAMELIAS_UNSET_VAR:-fallback}"), "fallback")
            with self.assertRaises(ConfigError) as ctx:
                expand_env_vars("${YAMELIAS_DEFINITELY_UNSET}")
            self.assertEqual(ctx.exception.code, "YAM-CFG-002")
        finally:
            os.environ.pop("YAMELIAS_TEST_TOKEN", None)

    def test_rejects_literal_password_in_yaml(self):
        yaml_text = """
database:
  host: localhost
  port: 3306
  name: yamelias_corpus
  user: yamelias
  password: super_secret_plaintext
  table: corpus
"""
        with tempfile.TemporaryDirectory() as tmp:
            cfg_path = Path(tmp) / "bad.yml"
            cfg_path.write_text(yaml_text, encoding="utf-8")
            with self.assertRaises(ConfigError) as ctx:
                load_and_validate_config(cfg_path)
            self.assertEqual(ctx.exception.code, "YAM-CFG-003")

    def test_valid_sqlite_default_and_redacted_manifest(self):
        os.environ["YAMELIAS_TEST_PW"] = "p@ss:w/rd"
        yaml_text = """
runtime:
  n_jobs: 1
  random_state: 123
storage:
  backend: mysql
  host: db.local
  port: 3307
  name: yamelias_corpus
  user: yamelias
  password: ${YAMELIAS_TEST_PW}
  table: corpus
  write_mode: replace
"""
        try:
            with tempfile.TemporaryDirectory() as tmp:
                cfg_path = Path(tmp) / "ok.yml"
                cfg_path.write_text(yaml_text, encoding="utf-8")
                cfg = load_and_validate_config(cfg_path)
                self.assertIsInstance(cfg, PipelineConfig)
                self.assertEqual(cfg.runtime.n_jobs, 1)
                self.assertEqual(cfg.storage.backend, "mysql")
                self.assertEqual(cfg.storage.password.get_secret_value(), "p@ss:w/rd")

                redacted = redact_config(cfg)
                self.assertNotIn("p@ss:w/rd", json.dumps(redacted))

                manifest_path = write_manifest(Path(tmp), config=cfg, input_hash="abc123")
                raw = manifest_path.read_text(encoding="utf-8")
                self.assertNotIn("p@ss:w/rd", raw)
                manifest = json.loads(raw)
                self.assertEqual(manifest["input_hash"], "abc123")
                self.assertEqual(manifest["random_state"], 123)
                self.assertEqual(len(sha256_file(cfg_path)), 64)
        finally:
            os.environ.pop("YAMELIAS_TEST_PW", None)

    def test_empty_spacy_model_is_rejected(self):
        for name in ("", " ", "\t\n"):
            with self.subTest(name=name), self.assertRaisesRegex(ConfigError, "cannot be empty") as ctx:
                validate_settings(TopicModelingConfig, {"spacy_model": name})
            self.assertIn("spacy_model", ctx.exception.origin)
        settings = validate_settings(TopicModelingConfig, {"spacy_model": "es_core_news_sm"})
        self.assertEqual(settings.spacy_model, "es_core_news_sm")

    def test_pipeline_example_validates_without_env_vars(self):
        example = Path(__file__).resolve().parents[2] / "pipeline_example.yml"
        saved = os.environ.pop("YAMELIAS_DB_PASSWORD", None)
        try:
            cfg = load_and_validate_config(example, check_files=False)
        finally:
            if saved is not None:
                os.environ["YAMELIAS_DB_PASSWORD"] = saved
        self.assertEqual(cfg.storage.backend, "sqlite")
        self.assertTrue(cfg.preprocessing.enabled)

    def test_preflight_rejects_broken_sklearn_and_topic_configs(self):
        broken_configs = [
            # SVC precomputed kernel
            """
classification:
  enabled: true
  models:
    svc:
      name: SVC
      class: SVC
      parameters:
        clf__kernel: ['rbf', 'precomputed']
""",
            # AdaBoost removed SAMME.R algorithm
            """
classification:
  enabled: true
  models:
    ada:
      name: AdaBoost
      class: AdaBoostClassifier
      parameters:
        clf__algorithm: ['SAMME.R']
""",
            # DummyClassifier constant without constant value
            """
classification:
  enabled: true
  models:
    dummy:
      name: Dummy
      class: DummyClassifier
      parameters:
        clf__strategy: ['constant']
""",
            # GroupKFold cannot accept random_state
            """
classification:
  enabled: true
  cv:
    method: group_kfold
    parameters:
      n_splits: 3
      random_state: 42
""",
            # Topic modeling rush needs at least 2 topics
            """
topic_modeling:
  enabled: true
  options:
    lda_model_rush: true
    lda_model_rush_topic_range: [3]
""",
        ]
        with tempfile.TemporaryDirectory() as tmp:
            for idx, text in enumerate(broken_configs):
                cfg_path = Path(tmp) / f"broken_{idx}.yml"
                cfg_path.write_text(text, encoding="utf-8")
                with self.subTest(case=idx):
                    with self.assertRaises(ConfigError) as ctx:
                        load_and_validate_config(cfg_path)
                    self.assertTrue(ctx.exception.code.startswith("YAM-CFG-"))


if __name__ == "__main__":
    unittest.main()
