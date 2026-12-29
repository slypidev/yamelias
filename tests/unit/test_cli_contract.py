"""Every step command works alone, without a pipeline YAML, and is easy for agents to use.

A step joins STEP_COMMANDS when it gets a CLI of its own.
"""

import contextlib
import json
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import pandas as pd
import yaml
from click.testing import CliRunner

from yamelias.cli.preprocess import preprocess_cli

# Step -> its command, the flags for a small run on ``data.csv``, and one valid option.
STEP_COMMANDS = {
    "preprocessing": (
        preprocess_cli,
        ["--input", "data.csv", "--set", "config.filter_english=false", "--set", "config.remove_stopwords=false"],
        "config.lowercase",
    ),
}


class ContractCase(unittest.TestCase):
    def setUp(self) -> None:
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.enterContext(contextlib.chdir(folder.name))
        texts = [f"Visit https://x.org NOW number {i}" for i in range(6)]
        data = {"title": ["A title"] * 6, "content_text": texts, "label": ["real", "fake"] * 3}
        pd.DataFrame(data).to_csv("data.csv", index=False)

    def invoke(self, command, *args: str, code: int = 0):
        result = CliRunner().invoke(command, list(args))
        self.assertEqual(result.exit_code, code, result.output)
        return result

    def json(self, command, *args: str, code: int = 0) -> dict:
        """Run with --json: standard output must hold one JSON document and nothing else."""
        return json.loads(self.invoke(command, *args, "--json", code=code).stdout)


class StepCommandContract(ContractCase):
    def each_step(self):
        for step, (command, args, option) in STEP_COMMANDS.items():
            with self.subTest(step=step):
                yield step, command, args, option

    def test_runs_without_a_pipeline_and_lists_its_files(self) -> None:
        for step, command, args, _ in self.each_step():
            with mock.patch("yamelias.cli.runner.run_pipeline", side_effect=AssertionError("YAML runner used")):
                result = self.json(command, *args, "--output-dir", "out")
            self.assertEqual((result["step"], result["status"]), (step, "ok"))
            self.assertGreater(len(result["files"]), 1)
            for file in result["files"].values():
                self.assertTrue(Path(file).is_file(), file)

    def test_saved_settings_repeat_the_run_and_fit_in_a_pipeline(self) -> None:
        from yamelias.core.config import load_and_validate_config

        for step, command, args, _ in self.each_step():
            first = self.json(command, *args, "--output-dir", "one")
            settings = first["files"]["settings"]
            second = self.json(command, "--step-config", settings, "--output-dir", "two")
            saved = [yaml.safe_load(Path(r["files"]["settings"]).read_text("utf-8")) for r in (first, second)]
            self.assertEqual(saved[0], saved[1])
            self.assertTrue(getattr(load_and_validate_config(settings), step).enabled)

    def test_check_finds_problems_and_writes_nothing(self) -> None:
        for _, command, args, _ in self.each_step():
            self.assertEqual(self.json(command, *args, "--check")["status"], "ok")
            Path("data.csv").rename("moved.csv")
            self.assertEqual(self.json(command, *args, "--check", code=1)["status"], "error")
            Path("moved.csv").rename("data.csv")
            self.assertEqual([p.name for p in Path().iterdir()], ["data.csv"])

    def test_describe_lists_every_option_with_type_and_default(self) -> None:
        for _, command, _, option in self.each_step():
            options = {item["option"]: item for item in self.json(command, "--describe")["options"]}
            self.assertLessEqual({"type", "default"}, set(options[option]))
            self.assertIn(option, self.invoke(command, "--describe").stdout)

    def test_a_misspelled_option_is_an_error_with_a_suggestion(self) -> None:
        for _, command, args, option in self.each_step():
            result = self.json(command, *args, "--set", f"{option}x=1", "--check", code=1)
            self.assertEqual(result["error"]["code"], "YAM-CFG-001")
            self.assertIn(option.rpartition(".")[2], result["error"]["hint"])

    def test_messages_never_mix_with_the_json(self) -> None:
        for _, command, args, _ in self.each_step():
            with mock.patch("pandas.read_csv", side_effect=lambda *_a, **_k: print("noise") or 1 / 0):
                result = CliRunner().invoke(command, [*args, "--output-dir", "out", "--json"])
            self.assertEqual(result.exit_code, 1)
            self.assertEqual(json.loads(result.stdout)["error"]["code"], "YAM-RUN-000")
            self.assertIn("noise", result.stderr)
            self.assertIn("ZeroDivisionError", result.stderr)

    def test_a_missing_output_folder_is_a_clear_error(self) -> None:
        for _, command, args, _ in self.each_step():
            self.assertIn("--output-dir", self.json(command, *args, code=1)["error"]["cause"])


class PreprocessCommand(ContractCase):
    QUICK = ("--set", "config.filter_english=false", "--set", "config.remove_stopwords=false")

    def run_json(self, *args: str, code: int = 0) -> dict:
        return self.json(preprocess_cli, *args, code=code)

    def test_cleans_the_same_as_the_yaml(self) -> None:
        from yamelias.cli.runner import run_pipeline

        result = self.run_json("--input", "data.csv", *self.QUICK, "--output-dir", "out")
        corpus = pd.read_parquet(result["files"]["corpus"])
        self.assertEqual(corpus["content"][0], "visit now number 0")
        self.assertEqual((result["rows"], result["labels"]), (6, {"fake": 3, "real": 3}))
        pipeline = yaml.safe_load(Path(result["files"]["settings"]).read_text("utf-8"))
        pipeline["storage"] = {"backend": "parquet", "path": "yaml.parquet"}
        Path("p.yml").write_text(yaml.safe_dump(pipeline), encoding="utf-8")
        run_pipeline("p.yml", only_stage="preprocessing")
        pd.testing.assert_frame_equal(corpus, pd.read_parquet("yaml.parquet"))

    def test_options_reach_every_input(self) -> None:
        Path("more.csv").write_text("title,content_text,label\nT,BRAND New Text,real\n", encoding="utf-8")
        result = self.run_json(
            "--input", "data.csv", "--input", "more.csv", *self.QUICK, "--set", "config.lowercase=false",
            "--format", "csv", "--output-dir", "out",
        )  # fmt: skip
        self.assertEqual(result["sources"], {"data": 6, "more": 1})
        texts = pd.read_csv(result["files"]["corpus"])["content"]
        self.assertEqual((texts[0], texts[6]), ("Visit NOW number 0", "BRAND New Text"))

    def test_saved_settings_work_on_another_file(self) -> None:
        first = self.run_json("--input", "data.csv", *self.QUICK, "--set", "source_name=a", "--output-dir", "out")
        Path("data.csv").rename("new.csv")
        result = self.run_json(
            "--step-config", first["files"]["settings"], "--input", "new.csv", "--output-dir", "two"
        )
        self.assertEqual(result["sources"], {"new": 6})

    def test_check_reports_missing_columns_even_without_preparation(self) -> None:
        for extra in ((), ("--set", "config.prepare_dataset=false")):
            error = self.run_json(
                "--input", "data.csv", "--set", "variables.label_column=klass", *extra, "--check", code=1
            )["error"]
            self.assertEqual(error["code"], "YAM-DAT-003")
            self.assertIn("content_text", error["hint"])

    def test_a_report_is_written_when_asked(self) -> None:
        result = self.run_json(
            "--input", "data.csv", *self.QUICK, "--set", "config.generate_report=true", "--output-dir", "out"
        )
        self.assertIn("Preprocessing Report", Path(result["files"]["report"]).read_text("utf-8"))

    def test_wrong_usage_is_explained(self) -> None:
        for args, expected in (
            (["--check"], "--input"),
            (["pipeline.yml"], "yamelias run"),
            (["--input", "data.csv", "--check", "--set", "nonsense"], "option=value"),
            (["--input", "data.csv", "--check", "--set", "config.lowercase.x=1"], "config.lowercase"),
            (["--check", "--step-config", "missing.yml"], "missing.yml"),
        ):
            with self.subTest(args=args):
                error = self.run_json(*args, code=1)["error"]
                self.assertIn(expected, f"{error['cause']} {error['hint']} {error['origin']}")


if __name__ == "__main__":
    unittest.main()
