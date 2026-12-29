"""A misspelled option must stop the run with a clear error, never be ignored."""

import json
import tempfile
import typing
import unittest
import unittest.mock
from pathlib import Path

import yaml
from pydantic import BaseModel

from yamelias.core import config as config_module
from yamelias.core.config import PipelineConfig, load_and_validate_config
from yamelias.core.errors import ConfigError
from yamelias.core.options import describe_options

ROOT = Path(__file__).resolve().parents[2]


def load(data: dict) -> typing.Any:
    with tempfile.TemporaryDirectory() as folder:
        path = Path(folder) / "p.yml"
        path.write_text(yaml.safe_dump(data), encoding="utf-8")
        return load_and_validate_config(path)


class StrictOptions(unittest.TestCase):
    def error(self, data: dict) -> ConfigError:
        with self.assertRaises(ConfigError) as caught:
            load(data)
        return caught.exception

    def test_every_settings_class_rejects_unknown_options(self) -> None:
        for name, item in vars(config_module).items():
            if isinstance(item, type) and issubclass(item, BaseModel) and item is not BaseModel:
                with self.subTest(settings=name):
                    self.assertEqual(item.model_config.get("extra"), "forbid")

    def test_a_misspelled_section_suggests_the_right_name(self) -> None:
        error = self.error({"clasification": {"enabled": True}})
        self.assertEqual((error.code, error.origin), ("YAM-CFG-001", "clasification"))
        self.assertIn("Unknown option", error.cause)
        self.assertIn("'classification'", error.hint)

    def test_a_misspelled_option_inside_a_list_suggests_the_right_name(self) -> None:
        dataset = {"file": "x.csv", "config": {"lowercas": False}}
        error = self.error({"preprocessing": {"datasets": [dataset]}})
        self.assertEqual(error.origin, "preprocessing.datasets.0.config.lowercas")
        self.assertIn("'lowercase'", error.hint)

    def test_an_option_unlike_any_other_lists_the_valid_ones(self) -> None:
        error = self.error({"plugins": {"zzz": 1}})
        self.assertIn("disabled, enabled, required", error.hint)

    def test_every_problem_is_reported_at_once(self) -> None:
        error = self.error({"runtime": {"n_jobs": 0}, "storage": {"tabel": "x"}})
        self.assertIn("runtime.n_jobs", str(error))
        self.assertIn("storage.tabel", str(error))

    def test_a_secret_value_is_never_shown(self) -> None:
        error = self.error({"storage": {"passwrd": "hunter2"}, "runtime": {"n_jobs": "hunter2"}})
        self.assertNotIn("hunter2", str(error))

    def test_sections_starting_with_x_may_hold_shared_values(self) -> None:
        self.assertEqual(load({"x-common": {"anything": 1}}).runtime.random_state, 42)

    def test_options_inside_lists_and_named_groups_are_described(self) -> None:
        def describe(section: str) -> dict[str, dict]:
            options = describe_options(PipelineConfig.model_fields[section].annotation)
            json.dumps(options)  # --json must be able to print them
            return {item["option"]: item for item in options}

        for section in ("preprocessing", "topic_modeling", "classification", "llm", "rag"):
            for item in describe(section).values():
                self.assertNotIn("yamelias.", item["type"])
        classification = describe("classification")
        self.assertEqual(classification["models"]["type"], "dict[str, ModelSpecConfig]")
        self.assertEqual(classification["models.<name>.class"]["default"], "(required)")
        self.assertIn("evaluation.queries[].question", describe("rag"))
        self.assertIn("prompt_benchmark.prompts[]", " ".join(describe("llm")))

    def test_the_example_pipeline_only_uses_known_options(self) -> None:
        text = (ROOT / "pipeline_example.yml").read_text(encoding="utf-8")
        with unittest.mock.patch.dict("os.environ", {"YAMELIAS_DB_PASSWORD": "x"}):
            load(yaml.safe_load(text))


if __name__ == "__main__":
    unittest.main()
