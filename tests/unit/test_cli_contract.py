"""Every step command works alone, without a pipeline YAML, and is easy for agents to use.

A step joins STEP_COMMANDS when it gets a CLI of its own.
"""

import contextlib
import json
import os
import shutil
import tempfile
import unittest
from importlib.util import find_spec
from pathlib import Path
from unittest import mock

import click
import numpy as np
import pandas as pd
import yaml
from click.testing import CliRunner

from yamelias.cli.classify import classify_cli
from yamelias.cli.dl import dl_cli
from yamelias.cli.llm import llm_cli
from yamelias.cli.main import cli
from yamelias.cli.preprocess import preprocess_cli
from yamelias.cli.rag import rag_cli
from yamelias.cli.step_command import _as_text, json_text, run_step
from yamelias.cli.topic import topic_cli
from yamelias.cli.wordclouds import wordclouds_cli
from yamelias.core.language import load_stopwords
from yamelias.core.nlp import get_spacy_nlp
from yamelias.llm.pipeline import _check_model, _save_adapter
from yamelias.preprocessing.transforms import _stopword_set
from yamelias.rag.plan import _find_sentence_model
from yamelias.topic.pipeline import _tokenize_documents

TOPIC_OPTIONS = ("--set", "content_column=content_text", "--set", "options.lda_model_rush_topic_range=[1,2]")
# One worker: on Windows, the others would keep the temporary folder open.
CLASSIFY_QUICK = ("--set", "runtime.n_jobs=1", "--set", "runtime.device=cpu")
# Step -> its command, the flags for a small run on ``data.csv``, one valid option, and the flags that
# a second run needs besides its saved settings.
STEP_COMMANDS = {
    "preprocessing": (
        preprocess_cli,
        ["--input", "data.csv", "--set", "config.filter_english=false", "--set", "config.remove_stopwords=false"],
        "config.lowercase",
        [],
    ),
    "topic_modeling": (
        topic_cli,
        ["--input", "data.csv", *TOPIC_OPTIONS, "--set", "engine=nmf"],
        "content_column",
        ["--input", "data.csv"],
    ),
    "classification": (
        classify_cli,
        ["--input", "data.csv", "--set", "content_column=content_text", "--set", "cv.parameters.n_splits=2", *CLASSIFY_QUICK],
        "content_column",
        ["--input", "data.csv"],
    ),
    "llm": (
        llm_cli,
        ["--input", "data.csv", "--set", "content_column=content_text", "--set", "runtime.device=cpu"],
        "content_column",
        ["--input", "data.csv"],
    ),
    "deep_learning": (
        dl_cli,
        ["--input", "data.csv", "--set", "content_column=content_text", "--set", "runtime.device=cpu"],
        "content_column",
        ["--input", "data.csv"],
    ),
    "rag": (
        rag_cli,
        ["--input", "data.csv", "--set", "content_column=content_text"],
        "content_column",
        ["--input", "data.csv"],
    ),
    "wordclouds": (
        wordclouds_cli,
        ["--input", "data.csv", "--set", "text_column=content_text", "--set", "width=100", "--set", "height=100"],
        "text_column",
        ["--input", "data.csv"],
    ),
}


def split_words(texts: list[str], model: str, *, use_spacy: bool = True) -> list[list[str]]:
    """Stand in for spaCy, whose language model is not installed everywhere."""
    return [text.split() for text in texts if text.strip()]


def fake_training(split, config, runtime, *, device, adapter_dir, hf_token) -> dict:
    """Stand in for training a real model: always answers the first label."""
    if config.save_adapter:
        _save_adapter(mock.Mock(save_pretrained=lambda folder: (folder / "config.json").write_text("{}")), mock.Mock(), adapter_dir)
    return {"y_test_pred": [0] * len(split.y_test), "y_train_pred": [0] * len(split.y_train), "epoch_history": [{"epoch": 1.0, "train_loss": 0.5}]}


def fake_network(plan, config, runtime, *, checkpoint_dir) -> dict:
    """Stand in for training with PyTorch, which is not installed everywhere: always answers the first label."""
    proba = np.eye(len(plan.split.label_encoder.classes_))[[0] * len(plan.split.y_test)]
    history = [{"epoch": 1, "train_loss": 0.5, "val_loss": 0.6, "val_f1_macro": 0.4}]
    seconds = {"encode_seconds": 0.1, "fit_seconds": 0.1, "predict_seconds": 0.1}
    sizes = {"input_size": 9, "total_params": 9, "trainable_params": 9, "peak_vram_mb": None}
    return {
        "test_proba": proba, "train_pred": [0] * len(plan.fit_rows), "epoch_history": history, "best_epoch": 1,
        "stopped_early": False, "precision_used": "fp32", **seconds, **sizes,
    }  # fmt: skip


def save_tiny_tokenizer(folder: str) -> None:
    from tokenizers import Tokenizer, models, pre_tokenizers
    from transformers import PreTrainedTokenizerFast

    words = Tokenizer(models.WordLevel({"[UNK]": 0, "[EOS]": 1}, unk_token="[UNK]"))
    words.pre_tokenizer = pre_tokenizers.Whitespace()
    PreTrainedTokenizerFast(tokenizer_object=words, eos_token="[EOS]").save_pretrained(folder)


class ContractCase(unittest.TestCase):
    def setUp(self) -> None:
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.enterContext(contextlib.chdir(folder.name))
        texts = [f"Visit https://x.org NOW number {i}" for i in range(12)]
        patch = mock.patch("yamelias.topic.pipeline._tokenize_documents", side_effect=split_words)
        self.tokenizer = patch.start()
        self.addCleanup(patch.stop)
        for name, stand_in in (("_check_model", None), ("_run_hf_encoder_backend", fake_training)):
            patch = mock.patch(f"yamelias.llm.pipeline.{name}", side_effect=stand_in)
            setattr(self, name, patch.start())
            self.addCleanup(patch.stop)
        for name, stand_in in (("_check_libraries", None), ("_run_torch_backend", fake_network)):
            patch = mock.patch(f"yamelias.deep_learning.pipeline.{name}", side_effect=stand_in)
            patch.start()
            self.addCleanup(patch.stop)
        data = {"title": ["A title"] * 12, "content_text": texts, "label": ["real", "fake"] * 6}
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
        for step, (command, args, option, _) in STEP_COMMANDS.items():
            with self.subTest(step=step):
                yield step, command, args, option

    def test_runs_without_a_pipeline_and_lists_its_files(self) -> None:
        for step, command, args, _ in self.each_step():
            with mock.patch("yamelias.cli.runner.run_pipeline", side_effect=AssertionError("YAML runner used")):
                result = self.json(command, *args, "--output-dir", step)
            self.assertEqual((result["step"], result["status"]), (step, "ok"))
            self.assertGreater(len(result["files"]), 1)
            for file in result["files"].values():
                self.assertTrue(Path(file).is_file(), file)

    def test_saved_settings_repeat_the_run_and_fit_in_a_pipeline(self) -> None:
        from yamelias.core.config import load_and_validate_config

        for step, command, args, _ in self.each_step():
            first = self.json(command, *args, "--output-dir", f"{step}-1")
            settings = first["files"]["settings"]
            again = STEP_COMMANDS[step][3]
            second = self.json(command, "--step-config", settings, *again, "--output-dir", f"{step}-2")
            self.assertEqual({**first, "seconds": 0, "files": 0}, {**second, "seconds": 0, "files": 0})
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

    def test_check_and_run_reject_an_output_folder_that_is_a_file(self) -> None:
        for _, command, args, _ in self.each_step():
            for extra in ((), ("--check",)):
                error = self.json(command, *args, "--output-dir", "data.csv/out", *extra, code=1)["error"]
                self.assertEqual((error["code"], error["origin"]), ("YAM-CFG-012", "--output-dir"))

    def test_settings_of_another_step_are_never_replaced(self) -> None:
        Path("out").mkdir()
        pipeline = "storage: {}\nclassification: {}\npreprocessing: {}\ntopic_modeling: {}\n"
        for step, command, args, _ in self.each_step():
            for content in ("rag: {}\n" if step != "rag" else "llm: {}\n", pipeline):
                Path("out", "settings.yml").write_text(content, encoding="utf-8")
                for extra in ((), ("--check",)):
                    error = self.json(command, *args, "--output-dir", "out", *extra, code=1)["error"]
                    self.assertEqual(error["origin"], "--output-dir")
                self.assertEqual(Path("out", "settings.yml").read_text("utf-8"), content)

    def test_a_folder_can_be_used_again_by_the_same_step(self) -> None:
        for step, command, args, _ in self.each_step():
            for _ in range(2):
                self.json(command, *args, "--output-dir", step)

    def test_a_wrong_flag_is_also_a_json_error(self) -> None:
        for _, command, args, _ in self.each_step():
            self.assertIn("--inptu", self.json(command, *args, "--inptu", "x", code=1)["error"]["cause"])

    def test_an_unreadable_option_is_not_repeated(self) -> None:
        for _, command, args, option in self.each_step():
            for bad in (f"{option}=[sk-SECRET", "sk-SECRET"):
                output = self.invoke(command, *args, "--set", bad, "--check", "--json", code=1).output
                self.assertNotIn("SECRET", output)

    def test_a_missing_library_says_what_to_install(self) -> None:
        for _, command, args, _ in self.each_step():
            with mock.patch("yamelias.core.io.read_input_file", side_effect=ModuleNotFoundError("No module named 'x'")):
                error = self.json(command, *args, "--check", code=1)["error"]
            self.assertIn("pip install", error["hint"])

    def test_a_pipeline_as_argument_is_explained(self) -> None:
        for step, command, _, _ in self.each_step():
            error = self.json(command, "pipeline.yml", code=1)["error"]
            self.assertIn(f"yamelias run PIPELINE.yml --only {step}", error["hint"])

    def test_numbers_that_json_cannot_hold_become_null(self) -> None:
        self.assertEqual(json_text({"a": float("nan"), "b": 1.5}), '{"a": null, "b": 1.5}')

    def test_a_console_without_emojis_still_shows_the_result(self) -> None:
        @click.command()
        def command() -> None:
            run_step("x", False, lambda: {"words": "rocket \U0001f680 a\u00f1o"})

        result = CliRunner(charset="cp1252").invoke(command)
        self.assertEqual(result.exit_code, 0, result.output)
        self.assertIn("rocket \\U0001f680 a\u00f1o", result.stdout)

    def test_results_can_list_plain_values(self) -> None:
        self.assertEqual(_as_text({"files": ["a", {"b": 1}]}), "files:\n  a\n  b=1")


class PreprocessCommand(ContractCase):
    QUICK = ("--set", "config.filter_english=false", "--set", "config.remove_stopwords=false")

    def run_json(self, *args: str, code: int = 0) -> dict:
        return self.json(preprocess_cli, *args, code=code)

    def test_cleans_the_same_as_the_yaml(self) -> None:
        from yamelias.cli.runner import run_pipeline

        result = self.run_json("--input", "data.csv", *self.QUICK, "--output-dir", "out")
        corpus = pd.read_parquet(result["files"]["corpus"])
        self.assertEqual(corpus["content"][0], "visit now number 0")
        self.assertEqual((result["rows"], result["labels"]), (12, {"fake": 6, "real": 6}))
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
        self.assertEqual(result["sources"], {"data": 12, "more": 1})
        texts = pd.read_csv(result["files"]["corpus"])["content"]
        self.assertEqual((texts[0], texts[12]), ("Visit NOW number 0", "BRAND New Text"))

    def test_saved_settings_work_on_another_file(self) -> None:
        first = self.run_json("--input", "data.csv", *self.QUICK, "--set", "source_name=a", "--output-dir", "out")
        Path("data.csv").rename("new.csv")
        result = self.run_json(
            "--step-config", first["files"]["settings"], "--input", "new.csv", "--output-dir", "two"
        )
        self.assertEqual(result["sources"], {"new": 12})

    def test_default_cleaning_and_a_repeated_csv_run(self) -> None:
        rows = [
            "News,The hospital said that they counted the vaccine records of forty patients today,real",
            "Noticias,El hospital dijo que hoy han contado los registros de vacunas de cuarenta pacientes,fake",
        ]
        Path("mixed.csv").write_text("\n".join(["title,content_text,label", *rows]), encoding="utf-8")
        _stopword_set.cache_clear()
        self.addCleanup(_stopword_set.cache_clear)
        words = frozenset({"the", "that", "they", "of"})
        with mock.patch("yamelias.preprocessing.transforms.load_stopwords", return_value=words):
            first = self.run_json("--input", "mixed.csv", "--format", "csv", "--output-dir", "one")
            second = self.run_json(
                "--step-config", first["files"]["settings"], "--format", "csv", "--output-dir", "two"
            )
        texts = [Path(result["files"]["corpus"]).read_text("utf-8") for result in (first, second)]
        self.assertEqual(texts[0], texts[1])
        self.assertEqual(first["labels"], {"real": 1})
        self.assertIn("hospital said counted vaccine records forty patients today", texts[0])

    def test_settings_without_a_file_apply_to_the_input(self) -> None:
        text = "preprocessing: {datasets: [{config: {lowercase: false, filter_english: false, remove_stopwords: false}}]}"
        Path("options.yml").write_text(text, encoding="utf-8")
        result = self.run_json("--step-config", "options.yml", "--input", "data.csv", "--output-dir", "out")
        self.assertIn("NOW", pd.read_parquet(result["files"]["corpus"])["content"][0])
        for content in ("datasets: null", "datasets: 3", "datasets: [3]"):
            with self.subTest(content=content):
                Path("options.yml").write_text(f"preprocessing: {{{content}}}", encoding="utf-8")
                error = self.run_json("--step-config", "options.yml", "--input", "data.csv", "--check", code=1)
                self.assertEqual(error["error"]["code"], "YAM-CFG-001")

    def test_old_and_new_names_of_an_option_can_be_mixed(self) -> None:
        for saved, option in (("filter_english", "filter_language"), ("filter_language", "filter_english")):
            with self.subTest(saved=saved):
                Path("options.yml").write_text(
                    f"preprocessing: {{datasets: [{{config: {{{saved}: true, remove_stopwords: false}}}}]}}", encoding="utf-8"
                )
                args = ("--step-config", "options.yml", "--input", "data.csv", "--set", f"config.{option}=false")
                language = self.run_json(*args, "--check")["datasets"][0]["language"]
                self.assertFalse(language["other_languages_dropped"])

    def test_check_reports_missing_columns_even_without_preparation(self) -> None:
        for extra in ((), ("--set", "config.prepare_dataset=false")):
            error = self.run_json(
                "--input", "data.csv", "--set", "variables.label_column=klass", *extra, "--check", code=1
            )["error"]
            self.assertEqual(error["code"], "YAM-DAT-003")
            self.assertIn("content_text", error["hint"])

    def test_rows_kept_without_a_label_get_none(self) -> None:
        rows = pd.read_csv("data.csv")
        rows.loc[[0, 5], "label"] = None
        rows.to_csv("data.csv", index=False)
        mapping = "prepare.mapping_data={label: {real: true news, fake: hoax}}"
        report = ("--set", "config.generate_report=true")
        for extra in ((), ("--set", mapping), ("--set", mapping, "--set", "prepare.unmapped_label_policy=drop")):
            args = (*self.QUICK, "--set", "prepare.dropna=false", *extra, *report)
            result = self.json(preprocess_cli, "--input", "data.csv", *args, "--output-dir", "out")
            self.assertEqual((result["rows"], result["rows_without_label"]), (12, 2))
            self.assertEqual(list(result["labels"].values()), [5, 5])
            self.assertEqual(pd.read_parquet(result["files"]["corpus"])["label"].isna().sum(), 2)
            self.assertIn("(no label)", Path(result["files"]["report"]).read_text("utf-8"))
        rows.to_json("data.json", orient="records")
        rows.to_parquet("data.parquet")
        for file in ("data.csv", "data.json", "data.parquet"):
            for extra, expected in ((", none: no stance", {}), (", nan: unknown", {"unknown": 2})):
                mapping = ("--set", "prepare.mapping_data={label: {real: real, fake: fake" + extra + "}}")
                args = (*self.QUICK, "--set", "prepare.dropna=false", *mapping, "--output-dir", "out")
                result = self.json(preprocess_cli, "--input", file, *args)
                self.assertEqual(result["labels"], {"fake": 5, "real": 5, **expected}, file)

    def test_a_report_is_written_when_asked(self) -> None:
        result = self.run_json(
            "--input", "data.csv", *self.QUICK, "--set", "config.generate_report=true", "--output-dir", "out"
        )
        self.assertIn("Preprocessing Report", Path(result["files"]["report"]).read_text("utf-8"))

    def test_files_with_the_same_name_keep_their_own_report_section(self) -> None:
        for folder, text in (("d1", "alpha words"), ("d2", "omega words")):
            Path(folder).mkdir()
            Path(folder, "posts.csv").write_text(f"title,content_text,label\nT,{text},real\n", encoding="utf-8")
        result = self.run_json(
            "--input", "d1/posts.csv", "--input", "d2/posts.csv", *self.QUICK,
            "--set", "config.generate_report=true", "--output-dir", "out",
        )  # fmt: skip
        report = Path(result["files"]["report"]).read_text("utf-8")
        self.assertIn("alpha words", report)
        self.assertIn("omega words", report)

    def test_the_input_is_never_overwritten(self) -> None:
        Path("data.csv").rename("corpus.csv")
        before = Path("corpus.csv").read_bytes()
        for extra in ((), ("--check",)):
            error = self.run_json(
                "--input", "corpus.csv", *self.QUICK, "--format", "csv", "--output-dir", ".", *extra, code=1
            )["error"]
            self.assertEqual(error["origin"], "--output-dir")
        self.assertEqual(Path("corpus.csv").read_bytes(), before)

    def test_check_finds_missing_stopwords(self) -> None:
        load_stopwords.cache_clear()
        _stopword_set.cache_clear()
        with mock.patch("nltk.data.find", side_effect=LookupError), mock.patch("nltk.download"):
            error = self.run_json("--input", "data.csv", "--set", "config.filter_english=false", "--check", code=1)
        self.assertEqual(error["error"]["code"], "YAM-DAT-009")
        self.assertIn("remove_stopwords", error["error"]["hint"])

    def test_unreadable_files_are_explained(self) -> None:
        Path("latin.csv").write_bytes("title,content_text,label\nT,a\u00f1o,real\n".encode("cp1252"))
        Path("empty.csv").touch()
        Path("bad.json").write_text("{", encoding="utf-8")
        Path("bad.xlsx").write_text("not a workbook", encoding="utf-8")
        Path("bad.parquet").write_text("not parquet", encoding="utf-8")
        Path("folder.csv").mkdir()
        for name in ("latin.csv", "empty.csv", "bad.json", "bad.xlsx", "bad.parquet", "folder.csv"):
            with self.subTest(file=name):
                error = self.run_json("--input", name, "--check", code=1)["error"]
                self.assertEqual((error["code"], error["origin"]), ("YAM-DAT-001", name))
        self.assertIn("UTF-8", self.run_json("--input", "latin.csv", "--check", code=1)["error"]["hint"])

    def test_wrong_usage_is_explained(self) -> None:
        for args, expected in (
            (["--check"], "--input"),
            (["pipeline.yml"], "yamelias run"),
            (["--input", "data.csv", "--check", "--set", "nonsense"], "option=value"),
            (["--input", "data.csv", "--check", "--set", "config.lowercase.x=1"], "config.lowercase"),
            (["--check", "--step-config", "missing.yml"], "missing.yml"),
            (["--input", "data.csv", "--check", "--set", "enabled=false"], "enabled"),
            (["--input", "data.csv", "--check", "--set", "datasets=[]"], "--input"),
        ):
            with self.subTest(args=args):
                error = self.run_json(*args, code=1)["error"]
                self.assertIn(expected, f"{error['cause']} {error['hint']} {error['origin']}")


class TopicCommand(ContractCase):
    def setUp(self) -> None:
        super().setUp()
        words = {"real": "doctor hospital vaccine nurse clinic", "fake": "alien moon rocket hoax plot"}
        rows = [
            {"content_text": " ".join(words[label].split()[i % 3 :]), "label": label}
            for label in words
            for i in range(12)
        ]
        pd.DataFrame([*rows, {"content_text": "joke pun", "label": "satire"}]).to_csv("data.csv", index=False)

    def run_json(self, *args: str, code: int = 0) -> dict:
        return self.json(topic_cli, "--input", "data.csv", *TOPIC_OPTIONS, *args, code=code)

    def test_finds_the_same_topics_as_the_yaml(self) -> None:
        from yamelias.cli.runner import run_pipeline

        result = self.run_json("--set", "min_class_samples=2", "--set", "runtime.random_state=7", "--output-dir", "out")
        self.assertEqual([label["label"] for label in result["labels"]], ["fake", "real", "satire"])
        self.assertIn("min_class_samples", result["labels"][2]["skipped"])
        words = {(topic["label"], word) for topic in result["topics"] for word in topic["words"].split()}
        self.assertLessEqual({("fake", "rocket"), ("real", "vaccine")}, words)
        self.assertNotIn(("fake", "vaccine"), words)

        pipeline = yaml.safe_load(Path(result["files"]["settings"]).read_text("utf-8"))
        self.assertEqual(pipeline["runtime"]["random_state"], 7)
        pd.read_csv("data.csv").to_parquet("corpus.parquet")
        pipeline["storage"] = {"backend": "parquet", "path": "corpus.parquet"}
        Path("p.yml").write_text(yaml.safe_dump(pipeline), encoding="utf-8")
        with mock.patch("yamelias.report.topic.render_topic_report", return_value="r.html") as render:
            run_pipeline("p.yml", only_stage="topic_modeling")
        trials = [label["trials"] for label in json.loads(Path(result["files"]["topics"]).read_text("utf-8"))]
        self.assertEqual(trials, [summary.trials for summary in render.call_args.args[0]])

    def test_options_without_effect_are_not_offered(self) -> None:
        offered = {item["option"] for item in self.json(topic_cli, "--describe")["options"]}
        self.assertIn("runtime.random_state", offered)
        for option in ("enabled", "title_column", "options.lda_model_rush", "runtime.device"):
            self.assertNotIn(option, offered)
            for path in (option, f"{option}.x"):
                error = self.run_json("--set", f"{path}=1", "--check", code=1)["error"]
                self.assertIn(f"'{path}' cannot be set", error["cause"])

    def test_check_counts_the_documents_of_each_label(self) -> None:
        result = self.run_json("--set", "min_class_samples=2", "--check")
        self.assertEqual(result["labels"], [{"label": "fake", "documents": 12}, {"label": "real", "documents": 12}])
        self.assertEqual(result["too_small"], {"satire": 1})

    def test_check_and_run_explain_that_there_is_nothing_to_model(self) -> None:
        for extra in (("--check",), ("--output-dir", "out")):
            error = self.run_json("--set", "min_class_samples=50", *extra, code=1)["error"]
            self.assertEqual(error["code"], "YAM-DAT-010")
            self.assertIn("satire", error["cause"])

    def test_check_and_run_agree_on_the_numbers_of_topics(self) -> None:
        Path("p.yml").write_text(
            "topic_modeling: {options: {lda_model_rush: false, lda_model_rush_topic_range: [2]}}", encoding="utf-8"
        )
        args = ("--input", "data.csv", "--step-config", "p.yml", "--set", "content_column=content_text")
        for extra in (("--check",), ("--output-dir", "out")):
            with self.subTest(case="one number of topics", extra=extra):
                self.assertEqual(self.json(topic_cli, *args, *extra, code=1)["error"]["code"], "YAM-RUN-002")
            with self.subTest(case="more topics than documents", extra=extra):
                many = ("--set", "engine=nmf", "--set", "options.lda_model_rush_topic_range=[20,30]")
                self.assertEqual(self.run_json(*many, *extra, code=1)["error"]["code"], "YAM-DAT-010")

    def test_labels_of_different_types_are_accepted(self) -> None:
        rows = [{"content_text": f"some words {i % 3}", "label": label} for label in (1, "fake") for i in range(5)]
        Path("mixed.json").write_text(json.dumps(rows), encoding="utf-8")
        args = ("--input", "mixed.json", *TOPIC_OPTIONS, "--set", "engine=nmf")
        for extra in (("--check",), ("--output-dir", "out")):
            labels = self.json(topic_cli, *args, *extra)["labels"]
            self.assertEqual([label["label"] for label in labels], ["1", "fake"])

    def test_rows_without_text_or_label_are_left_out(self) -> None:
        rows = pd.read_csv("data.csv")
        extra_rows = pd.DataFrame(
            [{"content_text": "no label here", "label": None}] * 3 + [{"content_text": " ", "label": "blank"}] * 3
        )
        pd.concat([rows, extra_rows]).to_parquet("data.parquet")
        args = ("--input", "data.parquet", *TOPIC_OPTIONS, "--set", "engine=nmf", "--set", "min_class_samples=2")
        checked = self.json(topic_cli, *args, "--check")
        self.assertEqual([label["label"] for label in checked["labels"]], ["fake", "real"])
        self.assertEqual((checked["too_small"], checked["rows_without_label"]), ({"satire": 1}, 3))
        labels = self.json(topic_cli, *args, "--output-dir", "out")["labels"]
        self.assertEqual([label["label"] for label in labels], ["blank", "fake", "real", "satire"])
        self.assertIn("No usable tokens", labels[0]["skipped"])

    def test_more_than_twenty_topics_are_all_listed(self) -> None:
        result = self.run_json("--set", "options.lda_model_rush_topic_range=[22,23]", "--output-dir", "out")
        for label in result["labels"]:
            numbers = [topic["topic"] for topic in result["topics"] if topic["label"] == label["label"]]
            self.assertEqual(numbers, list(range(label["best_num_topics"])))

    def test_reads_its_section_of_a_whole_pipeline(self) -> None:
        text = (
            "storage: {backend: mysql, password: '${NOT_SET_ANYWHERE}'}\n"
            "topic_modeling: {engine: nmf, content_column: content_text, min_class_samples: 2}\nruntime: {random_state: 3, device: cpu}\n"
        )
        Path("p.yml").write_text(text, encoding="utf-8")
        result = self.json(topic_cli, "--input", "data.csv", "--step-config", "p.yml", "--output-dir", "out")
        saved = yaml.safe_load(Path(result["files"]["settings"]).read_text("utf-8"))
        self.assertEqual((saved["topic_modeling"]["engine"], saved["runtime"]["random_state"]), ("nmf", 3))

    def test_check_finds_a_missing_language_model(self) -> None:
        self.tokenizer.side_effect = _tokenize_documents
        get_spacy_nlp.cache_clear()
        with mock.patch("spacy.load", side_effect=OSError("[E050]")):
            error = self.run_json("--check", code=1)["error"]
        self.assertEqual(error["code"], "YAM-RUN-016")
        self.assertIn("spacy download", error["hint"])

    def test_wrong_usage_is_explained(self) -> None:
        for args, expected in (
            (["--check"], "--input"),
            (["--input", "data.csv", "--check"], "content_text"),
            (["--input", "data.csv", "--check", "--set", "enabled=false"], "enabled"),
            (["--input", "data.csv", "--check", "--set", "runtime.device=cpu"], "runtime.device"),
            (["--input", "data.csv", "--check", "--set", "runtime.n_job=1"], "n_jobs"),
        ):
            with self.subTest(args=args):
                self.assertIn(expected, str(self.json(topic_cli, *args, code=1)["error"]))

    def test_the_input_is_never_overwritten(self) -> None:
        pd.read_csv("data.csv").to_json("topics.json")
        error = self.json(topic_cli, "--input", "topics.json", "--output-dir", ".", code=1)["error"]
        self.assertEqual(error["origin"], "--output-dir")


class ClassifyCommand(ContractCase):
    BASE = ("--set", "content_column=content_text", "--set", "cv.parameters.n_splits=2", *CLASSIFY_QUICK)
    ONE_MODEL = ("--set", "models.nb={name: NB, class: ComplementNB}", "--set", "vectorizers={CountVectorizer: {}}")

    def setUp(self) -> None:
        super().setUp()
        words = {"real": "doctor hospital vaccine nurse clinic", "fake": "alien moon rocket hoax plot"}
        rows = [
            {"content_text": f"{words[label]} number{i}", "label": label, "source_dataset": f"s{i % 2}"}
            for label in words
            for i in range(12)
        ]
        pd.DataFrame([*rows, {"content_text": "joke pun", "label": "satire"}]).to_csv("data.csv", index=False)
        self.BASE = (*self.BASE, "--set", "min_class_samples=2")

    def run_json(self, *args: str, code: int = 0) -> dict:
        return self.json(classify_cli, "--input", "data.csv", *self.BASE, *args, code=code)

    def predict(self, model: str, text: str) -> dict:
        return json.loads(self.invoke(cli, "predict", "--model", model, "--text", text).stdout)[0]

    def test_trains_the_same_models_as_the_yaml(self) -> None:
        from yamelias.cli.runner import run_pipeline

        result = self.run_json("--set", "runtime.random_state=7", "--output-dir", "out")
        self.assertEqual([model["model"] for model in result["models"]], ["TfidfVectorizer_lr", "TfidfVectorizer_nb"])
        self.assertEqual((result["labels"], result["too_small"]), (["fake", "real"], {"satire": 1}))
        self.assertIn(result["best_model"], [model["model"] for model in result["models"]])
        pipeline = yaml.safe_load(Path(result["files"]["settings"]).read_text("utf-8"))
        self.assertEqual(pipeline["runtime"]["random_state"], 7)
        pd.read_csv("data.csv").to_parquet("corpus.parquet")
        pipeline["storage"] = {"backend": "parquet", "path": "corpus.parquet"}
        Path("p.yml").write_text(yaml.safe_dump(pipeline), encoding="utf-8")
        run = run_pipeline("p.yml", only_stage="classification")
        ours, theirs = (
            pd.read_csv(file)[["model_id", "cv_best_score", "test_f1_macro", "best_params"]]
            for file in (result["files"]["results"], Path(run["manifest"]).parent / "classification" / "results.csv")
        )
        pd.testing.assert_frame_equal(ours, theirs)

    def test_a_small_label_that_shrinks_the_others_is_told(self) -> None:
        rows = pd.DataFrame({"content_text": [f"joke pun{i}" for i in range(3)], "label": "satire"})
        rows = pd.concat([pd.read_csv("data.csv"), rows], ignore_index=True)
        rows.to_csv("data.csv", index=False)
        for extra in (("--check",), (*self.ONE_MODEL, "--set", "cv.parameters.n_splits=2", "--output-dir", "out")):
            [warning] = self.run_json(*extra)["warnings"]
            for expected in ("'satire'", "min_class_samples", "cap_per_class", "9 of 22"):
                self.assertIn(expected, warning)
            for fix in ("min_class_samples=5", "balance_strategy=cap_per_class"):
                self.assertNotIn("Balancing", str(self.run_json("--set", fix, *extra).get("warnings")))
        failed = self.run_json("--set", "cv.parameters.n_splits=5", "--check", code=1)
        self.assertIn("'satire'", failed["warnings"][0])
        text = self.invoke(classify_cli, "--input", "data.csv", *self.BASE, "--check")
        self.assertIn("'satire'", text.stderr)
        self.assertNotIn("'satire'", text.stdout)

    def test_new_texts_can_be_classified_with_every_model(self) -> None:
        ensembles = ("--set", "ensembles={enabled: true, k: 2, presets: [top_k], methods: [hard_voting]}")
        Path("manifest.json").write_text("{}", encoding="utf-8")  # of something else, one folder up
        result = self.run_json(*ensembles, "--output-dir", "out")
        self.assertEqual(len(result["ensembles"]), 1)
        models = [file for file in result["files"].values() if file.endswith(".joblib")]
        self.assertEqual(len(models), 3)
        for model in models:
            self.assertEqual(self.predict(model, "alien rocket hoax")["predicted_label"], "fake")

    def test_new_texts_are_cleaned_like_the_input(self) -> None:
        quick = ("--set", "config.filter_english=false", "--set", "config.remove_stopwords=false")
        columns = ("--set", "variables.title_column=label", "--output-dir", "clean")
        cleaned = self.json(preprocess_cli, "--input", "data.csv", *quick, *columns)["files"]
        args = ("--input", cleaned["corpus"], *self.BASE[2:], *self.ONE_MODEL, "--set", "title_column=null")
        plain = self.json(classify_cli, *args, "--output-dir", "plain")["files"]
        linked = self.json(classify_cli, *args, "--cleaned-with", cleaned["settings"], "--output-dir", "linked")["files"]
        metadata = [json.loads(Path(f["manifest"]).read_text("utf-8"))["model_metadata"] for f in (plain, linked)]
        self.assertNotIn("cleaning_config", metadata[0])
        self.assertFalse(metadata[1]["cleaning_config"]["remove_stopwords"])
        self.assertEqual(self.predict(linked["model:CountVectorizer_nb"], "ALIEN rocket")["predicted_label"], "fake")
        for wrong in ("missing.yml", plain["settings"]):
            self.assertEqual(self.run_json("--cleaned-with", wrong, "--check", code=1)["error"]["origin"], wrong)

    def test_files_are_classified_with_the_columns_of_the_training(self) -> None:
        rows = pd.read_csv("data.csv").rename(columns={"content_text": "headline"}).assign(body="same words")
        rows["body"] += rows.index.astype(str)
        rows.to_csv("data.csv", index=False)
        args = ("--set", "content_column=body", "--set", "title_column=headline")
        model = self.run_json(*args, *self.ONE_MODEL, "--output-dir", "out")["files"]["model:CountVectorizer_nb"]
        new = pd.DataFrame({"headline": ["alien moon rocket", "doctor nurse clinic"], "body": ["same", "same"]})
        new.to_csv("new.csv", index=False)
        predict = ("predict", "--model", model, "--output", "answers.csv", "--input")
        self.invoke(cli, *predict, "new.csv")
        self.assertEqual(pd.read_csv("answers.csv")["predicted_label"].tolist(), ["fake", "real"])
        self.assertIn("headlin", self.invoke(cli, *predict, "new.csv", "--title-column", "headlin", code=1).stderr)
        new.rename(columns={"headline": "h"}).to_csv("new.csv", index=False)
        with self.assertLogs("yamelias", "WARNING") as logs:
            self.invoke(cli, *predict, "new.csv")
        self.assertIn("--title-column", logs.output[0])
        self.invoke(cli, *predict, "new.csv", "--title-column", "h")
        self.assertEqual(pd.read_csv("answers.csv")["predicted_label"].tolist(), ["fake", "real"])
        with self.assertNoLogs("yamelias", "WARNING"):
            self.invoke(cli, *predict, "new.csv", "--title-column", "")
        self.invoke(cli, *predict, "new.csv", "--text-column", "", code=1)

    def test_a_model_trained_without_titles_expects_none(self) -> None:
        rows = pd.read_csv("data.csv")
        only_unused = rows["label"].map({"satire": "a title"})  # this label is too small to learn from
        for title in ({}, {"title": None}, {"title": only_unused}):
            rows.assign(**title).to_csv("data.csv", index=False)
            model = self.run_json(*self.ONE_MODEL, "--output-dir", "out")["files"]["model:CountVectorizer_nb"]
            pd.DataFrame({"content_text": ["alien moon"], "title": ["doctor nurse clinic hospital"]}).to_csv("new.csv")
            with self.assertNoLogs("yamelias", "WARNING"):
                self.invoke(cli, "predict", "--model", model, "--input", "new.csv", "--output", "answers.csv")
            self.assertEqual(pd.read_csv("answers.csv")["predicted_label"].tolist(), ["fake"])

    def test_check_shows_the_split_and_the_models(self) -> None:
        result = self.run_json("--check")
        self.assertEqual([row["label"] for row in result["labels"]], ["fake", "real"])
        self.assertEqual([row["train"] for row in result["labels"]], [9, 9])
        self.assertEqual(sum(row["test"] for row in result["labels"]), 5)
        self.assertEqual(result["too_small"], {"satire": 1})
        self.assertEqual(result["text_from"], ["content_text"])
        self.assertEqual([model["class"] for model in result["models"]], ["LogisticRegression", "ComplementNB"])

    def test_own_models_replace_the_starting_ones(self) -> None:
        result = self.run_json(*self.ONE_MODEL, "--check")
        self.assertEqual([model["model"] for model in result["models"]], ["CountVectorizer_nb"])

    def test_check_and_run_find_the_same_problems(self) -> None:
        model = "models.x={name: X, class: %s, parameters: {%s: [1]}}"
        for option, code, expected in (
            ("min_class_samples=50", "YAM-DAT-005", "2 distinct classes"),
            ("cv.parameters.n_splits=50", "YAM-DAT-005", "n_splits"),
            ("cv.parameters.n_split=2", "YAM-DAT-005", "n_split"),
            ("cv={method: group_kfold, parameters: {n_splits: 5}}", "YAM-DAT-005", "groups"),
            ("search.parameters.n_itr=2", "YAM-CFG-013", "n_itr"),
            ("search.parameters.scoring=f1_macor", "YAM-CFG-013", "f1_macor"),
            (model % ("LogisticRegresion", "clf__C"), "YAM-CFG-007", "LogisticRegression"),
            ("search.parameters.n_iter=0", "YAM-CFG-013", "n_iter"),
            ("search.parameters.refit=false", "YAM-CFG-013", "refit"),
            ("search={method: grid, parameters: {scoring: [accuracy, f1_macro]}}", "YAM-CFG-013", "refit"),
            ("search={method: halving_grid, parameters: {factor: 1}}", "YAM-CFG-013", "factor"),
            ("search={method: optuna, parameters: {timeout: abc}}", "YAM-CFG-013", "abc"),
            ("cv={method: group_kfold, parameters: {n_splits: abc}}", "YAM-DAT-005", "abc"),
            ("models.x={name: X, class: LinearSVC, parameters: {clf__C: []}}", "YAM-CFG-013", "clf__C"),
            ("models.a/b={name: X, class: LinearSVC}", "YAM-CFG-001", "a/b"),
            ("models={'../../up': {name: X, class: LinearSVC}}", "YAM-CFG-001", "../../up"),
            ("models=[]", "YAM-CFG-001", "models"),
            ("vectorizers=0", "YAM-CFG-001", "vectorizers"),
            ("runtime={random_state: 7}", "YAM-CFG-012", "runtime.random_state"),
            ("ensembles={enabled: true, model_ids: [lr, TfidfVectorizer_lr]}", "YAM-CFG-001", "TfidfVectorizer_lr"),
            (model % ("LogisticRegression", "clf__c"), "YAM-CFG-013", "clf__C"),
            ("vectorizers={TfidfVectoriser: {}}", "YAM-CFG-009", "TfidfVectorizer"),
        ):
            for extra in (("--check",), ("--output-dir", "out")):
                with self.subTest(option=option, extra=extra):
                    error = self.run_json("--set", option, *extra, code=1)["error"]
                    self.assertEqual(error["code"], code, error)
                    self.assertIn(expected, str(error))

    def test_repeated_texts_are_explained(self) -> None:
        rows = pd.read_csv("data.csv")
        pd.concat([rows, rows]).to_csv("data.csv", index=False)
        error = self.run_json("--check", code=1)["error"]
        self.assertEqual(error["code"], "YAM-DAT-004")
        self.assertIn("yamelias-preprocess", error["hint"])

    def test_results_of_others_are_never_overwritten(self) -> None:
        Path("run").mkdir()
        Path("run", "manifest.json").write_text("{}", encoding="utf-8")
        for extra in ((), ("--check",)):
            error = self.run_json("--output-dir", "run", *extra, code=1)["error"]
            self.assertIn("pipeline run", error["cause"])
        Path("run", "manifest.json").rename("run/results.csv")  # the classification folder inside a run
        self.assertIn("pipeline run", self.run_json("--output-dir", "run", code=1)["error"]["cause"])
        Path("data.csv").rename("results.csv")
        for name in ("results.csv", "manifest.json"):
            pd.read_csv("results.csv").to_json("manifest.json", orient="records")
            Path("settings.yml").write_text("classification: {}", encoding="utf-8")
            error = self.json(classify_cli, "--input", name, *self.BASE, "--output-dir", ".", code=1)["error"]
            self.assertIn("replace the input", error["cause"])

    def test_several_metrics_can_be_compared(self) -> None:
        search = "search={method: grid, parameters: {scoring: {f1: f1_macro, acc: accuracy}, refit: f1}}"
        self.assertEqual(self.run_json("--set", search, *self.ONE_MODEL, "--output-dir", "out")["status"], "ok")

    def test_cleaning_of_several_files_and_with_plugins(self) -> None:
        dataset = {"file": "a.csv", "config": {"transforms": ["lowercase", "my_plugin"]}}
        content = {"preprocessing": {"datasets": [dataset, {**dataset, "file": "b.csv"}]}, "plugins": {"enabled": ["my_plugin"]}}
        Path("s.yml").write_text(yaml.safe_dump(content), encoding="utf-8")
        args = (*self.ONE_MODEL, "--cleaned-with", "s.yml", "--output-dir", "out")
        manifest = json.loads(Path(self.run_json(*args)["files"]["manifest"]).read_text("utf-8"))
        self.assertEqual(manifest["model_metadata"]["preprocessor_plugins"], ["my_plugin"])
        self.assertEqual(manifest["config"]["plugins"]["enabled"], ["my_plugin"])
        content["preprocessing"]["datasets"][1] = {"file": "b.csv", "config": {"lowercase": False}}
        Path("s.yml").write_text(yaml.safe_dump(content), encoding="utf-8")
        self.assertIn("different ways", self.run_json(*args, "--check", code=1)["error"]["cause"])

    def test_the_report_shows_the_same_table_as_the_results_file(self) -> None:
        files = self.run_json(*self.ONE_MODEL, "--output-dir", "out")["files"]
        columns = list(pd.read_csv(files["results"]).columns)
        report = Path(files["report"]).read_text("utf-8")
        saved = json.loads(Path(files["report"]).with_suffix(".json").read_text("utf-8"))
        self.assertIn(json.dumps(columns), json.dumps(saved))
        self.assertIn("Confusion Matrix \u2014 CountVectorizer_nb", report)

    def test_describe_shows_what_is_used_when_not_set(self) -> None:
        result = self.json(classify_cli, "--describe")
        self.assertIn("lr", result["used_when_not_set"]["models"])
        offered = {item["option"] for item in result["options"]}
        self.assertLessEqual({"models.<name>.class", "runtime.device", "ensembles.enabled"}, offered)
        self.assertFalse({"enabled", "runtime.benchmark", "runtime.experiments_dir"} & offered)


class LLMCommand(ContractCase):
    BASE = ("--set", "content_column=content_text", "--set", "runtime.device=cpu")

    def run_json(self, *args: str, code: int = 0) -> dict:
        return self.json(llm_cli, "--input", "data.csv", *self.BASE, *args, code=code)

    def opening_the_model_fails(self, message: str):
        """Really check the model, with a stand-in for transformers: it may not be installed."""
        self._check_model.side_effect = _check_model
        transformers = mock.Mock()
        transformers.utils.find_adapter_config_file.return_value = None
        transformers.AutoConfig.from_pretrained.side_effect = OSError(message)
        return mock.patch("yamelias.llm.pipeline._require_llm_deps", return_value={"transformers": transformers})

    def test_trains_with_the_same_rows_as_the_yaml(self) -> None:
        from yamelias.cli.runner import run_pipeline

        result = self.run_json("--set", "runtime.random_state=7", "--output-dir", "out")
        pipeline = yaml.safe_load(Path(result["files"]["settings"]).read_text("utf-8"))
        pd.read_csv("data.csv").to_parquet("corpus.parquet")
        pipeline["storage"] = {"backend": "parquet", "path": "corpus.parquet"}
        Path("p.yml").write_text(yaml.safe_dump(pipeline), encoding="utf-8")
        run = run_pipeline("p.yml", only_stage="llm")
        self.assertEqual({name: run["llm_metrics"][name] for name in result["scores"]}, result["scores"])
        ours, theirs = (call.args for call in self._run_hf_encoder_backend.call_args_list)
        self.assertEqual(ours[0].x_train.tolist(), theirs[0].x_train.tolist())
        self.assertEqual(ours[1:], theirs[1:])

    def test_check_shows_the_work_ahead(self) -> None:
        result = self.run_json("--set", "epochs=3", "--set", "batch_size=4", "--check")
        self.assertEqual((result["train_rows"], result["test_rows"], result["training_steps"]), (9, 3, 9))
        self.assertEqual([row["label"] for row in result["labels"]], ["fake", "real"])
        self.assertEqual(result["text_from"], ["title", "content_text"])
        self._run_hf_encoder_backend.assert_not_called()

    def test_learning_to_answer_needs_no_labels(self) -> None:
        pd.DataFrame({"q": [f"question {i}" for i in range(10)], "a": ["answer"] * 10}).to_csv("qa.csv", index=False)
        args = ("--input", "qa.csv", "--set", "task=instruction_sft", "--set", "mode=causal_lora", "--set", "content_column=q")
        result = self.json(llm_cli, *args, "--set", "target_column=a", "--check")
        self.assertEqual((result["train_rows"], result["test_rows"]), (8, 2))
        self.assertEqual(self.json(llm_cli, *args, "--check", code=1)["error"]["code"], "YAM-DAT-003")

    def test_check_and_run_find_the_same_problems(self) -> None:
        with self.opening_the_model_fails("nope is not a local folder\nmore"):
            for option, code, expected in (
                ("base_model=nope", "YAM-CFG-014", "nope"),
                ("mode=causal_qlora", "YAM-RUN-010", "GPU"),
                ("hf_token_env=NOT_SET_ANYWHERE", "YAM-CFG-002", "NOT_SET_ANYWHERE"),
                ("min_class_samples=50", "YAM-DAT-005", "2 distinct classes"),
                ("task=instruction_sft", "YAM-CFG-001", "causal"),
            ):
                for extra in (("--check",), ("--output-dir", "out")):
                    with self.subTest(option=option, extra=extra):
                        error = self.run_json("--set", option, *extra, code=1)["error"]
                        self.assertEqual(error["code"], code, error)
                        self.assertIn(expected, str(error))
        self._run_hf_encoder_backend.assert_not_called()

    @unittest.skipUnless(find_spec("transformers") and find_spec("peft"), "Needs yamelias[llm]")
    def test_the_model_must_fit_the_work(self) -> None:
        """With the real library and tiny local models: what it accepts changes between versions."""
        from transformers import DistilBertConfig, OPTConfig

        self._check_model.side_effect = _check_model
        OPTConfig().save_pretrained("opt")
        save_tiny_tokenizer("opt")
        DistilBertConfig().save_pretrained("distilbert")
        Path("empty").mkdir()
        Path("adapter").mkdir()
        Path("adapter/adapter_config.json").write_text('{"base_model_name_or_path": "opt", "peft_type": "LORA"}')
        causal, encoder = "mode=causal_lora", "mode=encoder_classification"
        for model, mode, problem in (
            ("opt", causal, None),
            ("distilbert", encoder, None),
            ("adapter", causal, "start again"),  # it would silently lose what it learned
            ("distilbert", causal, "cannot be trained"),
            ("empty", encoder, "empty"),
        ):
            with self.subTest(model=model, mode=mode), mock.patch.dict(os.environ, HF_HUB_OFFLINE="1"):
                result = self.run_json("--set", f"base_model={model}", "--set", mode, "--check", code=int(bool(problem)))
                if problem:
                    self.assertEqual(result["error"]["code"], "YAM-CFG-014", result)
                    self.assertIn(problem, result["error"]["cause"])
        answers = ("base_model=opt", causal, "task=instruction_sft", "target_column=label")
        options = [part for option in answers for part in ("--set", option)]
        self.run_json(*options, "--check")
        long_prompt = f"prompt_benchmark.system_prompt={'word ' * 40}"
        error = self.run_json(*options, "--set", "max_length=16", "--set", long_prompt, "--check", code=1)["error"]
        self.assertEqual(error["code"], "YAM-DAT-006")

    def test_a_problem_without_a_message_is_still_explained(self) -> None:
        with self.opening_the_model_fails(""):
            self.assertIn("OSError", self.run_json("--check", code=1)["error"]["cause"])

    def test_an_old_adapter_is_not_reported_as_new(self) -> None:
        first = self.run_json("--output-dir", "out")["files"]
        self.assertIn("adapter_config.json", first)
        old = ("adapter_model.safetensors", "model-00001-of-00002.safetensors", "chat_template.jinja", "vocab.txt")
        for name in (*old, "my_notes.txt"):
            Path("out/adapter", name).touch()
        Path("out/adapter/config.bin").mkdir()
        self.assertNotIn("adapter_adapter_model.safetensors", self.run_json("--output-dir", "out")["files"])
        self.assertEqual([name for name in old if Path("out/adapter", name).exists()], [])
        self.assertTrue(Path("out/adapter/my_notes.txt").exists())
        files = self.run_json("--set", "save_adapter=false", "--output-dir", "out")["files"]
        self.assertFalse([name for name in files if name.startswith("adapter")])

    def test_nothing_that_is_needed_is_overwritten(self) -> None:
        self.run_json("--output-dir", "out")
        error = self.run_json("--set", "base_model=out/adapter", "--output-dir", "out", code=1)["error"]
        self.assertIn("adapter", error["cause"])
        for file in ("llm_metrics.csv", "manifest.json", "adapter/adapter_model.safetensors", "prompt_benchmark/x.csv"):
            folder = Path(file.replace("/", "_"))
            Path(folder, file).parent.mkdir(parents=True)
            Path(folder, file).touch()
            for extra in ((), ("--check",)):
                with self.subTest(file=file, extra=extra):
                    error = self.run_json("--output-dir", str(folder), *extra, code=1)["error"]
                    self.assertIn("not made by this command", error["cause"])
        for file in ("out/adapter/config.json", "out/prompt_benchmark/results.csv"):
            Path(file).parent.mkdir(exist_ok=True)
            shutil.copy("data.csv", file)
            with self.subTest(input=file):
                error = self.json(llm_cli, "--input", file, *self.BASE, "--output-dir", "out", code=1)["error"]
                self.assertEqual(error["origin"], "--output-dir")

    def test_options_without_effect_are_not_offered(self) -> None:
        offered = {item["option"] for item in self.json(llm_cli, "--describe")["options"]}
        self.assertLessEqual({"lora.r", "prompt_benchmark.prompts[].prompt", "runtime.device"}, offered)
        self.assertFalse({"enabled", "runtime.n_jobs", "runtime.cache_pipelines", "qlora.load_in_4bit"} & offered)


class RAGCommand(ContractCase):
    def setUp(self) -> None:
        super().setUp()
        towns = ("Madrid", "Lisbon", "Paris", "Rome", "Oslo", "Dublin")
        rows = [{"key": f"k{i}", "content": f"The mayor of {town} opened a museum."} for i, town in enumerate(towns)]
        pd.DataFrame([*rows, {"key": "k9", "content": None}]).to_csv("towns.csv", index=False)

    def run_json(self, *args: str, code: int = 0) -> dict:
        return self.json(rag_cli, "--input", "towns.csv", *args, code=code)

    def ask(self, question: str, expected: str) -> tuple[str, ...]:
        query = json.dumps([{"question": question, "expected_doc_ids": [expected]}])
        return ("--set", "id_column=key", "--set", f"evaluation.queries={query}")

    def test_same_result_as_the_yaml_and_the_index_can_be_asked(self) -> None:
        from yamelias.cli.main import cli as main_cli
        from yamelias.cli.runner import run_pipeline

        result = self.run_json(*self.ask("Who opened a museum in Lisbon?", "k1"), "--output-dir", "out")
        self.assertEqual((result["documents"], result["without_text"], result["questions"]), (6, 1, 1))
        self.assertEqual(result["scores"]["mean_hit_at_1"], 1.0)
        pipeline = yaml.safe_load(Path(result["files"]["settings"]).read_text("utf-8"))
        pd.read_csv("towns.csv").to_parquet("corpus.parquet")
        pipeline["storage"] = {"backend": "parquet", "path": "corpus.parquet"}
        Path("p.yml").write_text(yaml.safe_dump(pipeline), encoding="utf-8")
        run = run_pipeline("p.yml", only_stage="rag")
        self.assertEqual({name: run["rag_metrics"][name] for name in result["scores"]}, result["scores"])
        answer = self.json(main_cli, "rag", "query", "--index", "out/index", "--question", "Lisbon museum")
        self.assertEqual(answer["retrieved_chunks"][0]["doc_id"], "k1")

    def test_check_shows_the_work_ahead(self) -> None:
        result = self.run_json(*self.ask("Lisbon?", "k77"), "--check")
        self.assertEqual((result["documents"], result["pieces"], result["questions"]), (6, 6, 1))
        self.assertEqual(result["expected_but_not_found"], ["k77"])
        self.assertEqual(self.run_json("--check")["questions_from"], "auto_self_retrieval")

    @unittest.skipUnless(find_spec("sentence_transformers"), "Needs yamelias[rag]")
    def test_the_hint_only_names_options_that_exist(self) -> None:
        Path("empty").mkdir()
        dense = ("--set", "embedding.backend=sentence_transformers", "--set", "embedding.model_name=empty")
        hint = self.run_json(*dense, "--check", code=1)["error"]["hint"]
        self.assertIn("HF_TOKEN", hint)
        self.assertNotIn("hf_token_env", hint)

    def test_check_and_run_find_the_same_problems(self) -> None:
        api = ("generator.backend=openai_compatible", "generator.api_base_url=https://api.example.org/v1")
        for options, code, expected in (
            (("id_column=nope",), "YAM-DAT-003", "nope"),
            (("content_column=nope",), "YAM-DAT-003", "nope"),
            ((*api, "generator.api_key_env=NOT_SET_ANYWHERE"), "YAM-CFG-002", "NOT_SET_ANYWHERE"),
            (("generator.backend=hf_local", "generator.hf_token_env=NOT_SET_ANYWHERE"), "YAM-CFG-002", "NOT_SET"),
            (("vector_store.backend=faiss",), "YAM-CFG-001", "dense embeddings"),
        ):
            for extra in (("--check",), ("--output-dir", "out")):
                with self.subTest(options=options, extra=extra):
                    args = [part for option in options for part in ("--set", option)]
                    error = self.run_json(*args, *extra, code=1)["error"]
                    self.assertEqual(error["code"], code, error)
                    self.assertIn(expected, error["cause"])
        self.assertFalse(Path("out/index").exists())

    def test_what_is_not_used_is_not_checked(self) -> None:
        unused = ("generator.backend=hf_local", "generator.hf_token_env=NOT_SET_ANYWHERE", "evaluation.enabled=false")
        result = self.run_json(*[part for option in unused for part in ("--set", option)], "--check")
        self.assertEqual(result["questions"], 0)

    def test_a_missing_library_is_found_before_any_work(self) -> None:
        dense = ("--set", "embedding.backend=sentence_transformers")
        for options, package in (
            (dense, "sentence-transformers"),
            (("--set", "retrieval.reranker.enabled=true"), "sentence-transformers"),
            (("--set", "generator.backend=hf_local"), "torch"),
        ):
            with self.subTest(package=package), mock.patch("yamelias.rag.plan.find_spec", return_value=None):
                error = self.run_json(*options, "--check", code=1)["error"]
                self.assertEqual(error["code"], "YAM-RUN-013")
                self.assertIn(package, error["cause"])

    @unittest.skipUnless(find_spec("sentence_transformers") and find_spec("peft"), "Needs yamelias[llm,rag]")
    def test_the_models_must_exist_and_fit_the_work(self) -> None:
        """With the real library and local settings files, so nothing is downloaded."""
        from transformers import CLIPConfig, DistilBertConfig, OPTConfig

        OPTConfig().save_pretrained("opt")
        save_tiny_tokenizer("opt")
        OPTConfig(architectures=["OPTForCausalLM"]).save_pretrained("judge")
        DistilBertConfig().save_pretrained("distilbert")
        CLIPConfig().save_pretrained("clip")
        for file, content in (
            ("adapter/adapter_config.json", '{"base_model_name_or_path": "opt", "peft_type": "LORA"}'),
            ("orphan/adapter_config.json", '{"base_model_name_or_path": null, "peft_type": "LORA"}'),
            ("modular/modules.json", "[]"),
            ("broken/config.json", "{}"),
            ("all-MiniLM-L6-v2/notes.txt", ""),  # hides the known model of the same name
        ):
            Path(file).parent.mkdir()
            Path(file).write_text(content)
        Path("empty").mkdir()
        embed, rerank, write = (
            ("embedding.backend=sentence_transformers", "embedding.model_name"),
            ("retrieval.reranker.enabled=true", "retrieval.reranker.model_name"),
            ("generator.backend=hf_local", "generator.model_name"),
        )
        for (switch, option), model, problem in (
            (embed, "distilbert", None),
            (rerank, "distilbert", None),
            (write, "opt", None),
            (write, "adapter", None),  # a model trained by yamelias-llm can answer
            (embed, "modular", None),
            (rerank, "judge", None),
            (embed, "empty", "Cannot open"),
            (embed, str(Path("empty").resolve()), "empty"),
            (embed, "broken", "model_type"),
            (embed, "all-MiniLM-L6-v2", "Cannot open"),
            (embed, "towns.csv", "is a file"),
            (rerank, "empty", "Cannot open"),
            (rerank, "modular", "Cannot open"),
            (rerank, "clip", "cannot compare"),
            (write, "orphan", "base_model_name_or_path"),
            (write, "empty", "Cannot open"),
            (write, "distilbert", "cannot write answers"),
        ):
            with self.subTest(option=option, model=model), mock.patch.dict(os.environ, HF_HUB_OFFLINE="1"):
                args = ("--set", switch, "--set", f"{option}={model}", "--check")
                result = self.run_json(*args, code=int(bool(problem)))
                if problem:
                    self.assertEqual(result["error"]["origin"], f"rag.{option}")
                    self.assertIn(problem, result["error"]["cause"])

    def test_short_names_are_completed_like_the_library_does(self) -> None:
        known = {"cross-encoder/tiny": "config.json", "someone/tiny": "modules.json"}
        transformers = mock.Mock()
        transformers.utils.cached_file = lambda name, file: known.get(name) == file
        self.assertEqual(_find_sentence_model(transformers, "tiny", "cross-encoder"), ("cross-encoder/tiny", False))
        self.assertEqual(_find_sentence_model(transformers, "someone/tiny", "cross-encoder"), ("someone/tiny", True))
        for unknown in ("tiny", "nobody/tiny"):
            with self.assertRaises(OSError):
                _find_sentence_model(transformers, unknown, "sentence-transformers")

    def test_an_earlier_index_leaves_nothing_behind(self) -> None:
        for extra in ((), ("--set", "vector_store.persist=false")):
            with self.subTest(extra=extra):
                self.run_json("--output-dir", "out")
                Path("out/index/embeddings.npy").touch()  # of another kind of index
                Path("out/index/chroma_db").mkdir(exist_ok=True)
                Path("out/index/my_notes.txt").touch()
                files = self.run_json("--output-dir", "out", *extra)["files"]
                expected = {Path(file).name for name, file in files.items() if name.startswith("index/")}
                self.assertEqual({path.name for path in Path("out/index").iterdir()}, {*expected, "my_notes.txt"})

    @unittest.skipUnless(find_spec("chromadb"), "Needs chromadb")
    def test_a_chroma_index_holds_only_the_last_collection(self) -> None:
        import chromadb

        from yamelias.core.config import RAGConfig
        from yamelias.rag.chunker import chunk_corpus
        from yamelias.rag.store import LocalVectorStore

        folder = tempfile.TemporaryDirectory(ignore_cleanup_errors=True)  # Windows cannot delete an open database
        self.addCleanup(folder.cleanup)
        chunks, _ = chunk_corpus(pd.read_csv("towns.csv"), RAGConfig())
        for name in ("one", "two"):
            config = RAGConfig.model_validate(
                {
                    "embedding": {"backend": "sentence_transformers"},
                    "vector_store": {"backend": "chroma", "collection_name": f"col_{name}"},
                }
            )
            store, _ = LocalVectorStore.build(
                chunks,
                embed_cfg=config.embedding,
                store_cfg=config.vector_store,
                embed_fn=lambda texts: np.array([[len(text), 1.0] for text in texts]),
            )
            store.save(folder.name)
        client = chromadb.PersistentClient(path=str(Path(folder.name, "chroma_db")))
        self.assertEqual([getattr(item, "name", item) for item in client.list_collections()], ["col_two"])

    def test_nothing_that_is_needed_is_overwritten(self) -> None:
        for file in ("manifest.json", "rag_meta.json", "index/chunks.parquet"):
            folder = Path(file.replace("/", "_"))
            Path(folder, file).parent.mkdir(parents=True)
            Path(folder, file).touch()
            with self.subTest(file=file):
                error = self.run_json("--output-dir", str(folder), "--check", code=1)["error"]
                self.assertIn("not made by this command", error["cause"])
        self.run_json("--output-dir", "out")
        error = self.json(rag_cli, "--input", "out/index/chunks.parquet", "--output-dir", "out", code=1)["error"]
        self.assertEqual(error["origin"], "--output-dir")
        self.run_json("--output-dir", "out", "--set", "embedding.model_name=out/index/unused", "--check")

    def test_options_without_effect_are_not_offered(self) -> None:
        offered = {item["option"] for item in self.json(rag_cli, "--describe")["options"]}
        self.assertLessEqual({"chunking.chunk_size", "evaluation.queries[].question", "runtime.device"}, offered)
        self.assertFalse({"enabled", "runtime.n_jobs"} & offered)



class WordcloudsCommand(ContractCase):
    BASE = ("--input", "data.csv", "--set", "text_column=content_text", "--set", "width=120", "--set", "height=100")

    def run_json(self, *args: str, code: int = 0) -> dict:
        return self.json(wordclouds_cli, *self.BASE, *args, code=code)

    def test_draws_the_same_as_the_yaml(self) -> None:
        from yamelias.cli.runner import run_pipeline

        result = self.run_json("--set", "runtime.random_state=7", "--output-dir", "out")
        self.assertEqual([cloud["label"] for cloud in result["clouds"]], ["All Corpus", "fake", "real"])
        self.assertIn("Wordclouds Report", Path(result["files"]["report"]).read_text("utf-8"))
        pipeline = yaml.safe_load(Path(result["files"]["settings"]).read_text("utf-8"))
        pd.read_csv("data.csv").to_parquet("corpus.parquet")
        pipeline["storage"] = {"backend": "parquet", "path": "corpus.parquet"}
        Path("p.yml").write_text(yaml.safe_dump(pipeline), encoding="utf-8")
        run = run_pipeline("p.yml", only_stage="wordclouds")
        ours = [Path(result["files"][cloud["name"]]) for cloud in result["clouds"]]
        self.assertEqual([p.name for p in ours], [Path(p).name for p in run["wordclouds"]])
        self.assertEqual([p.read_bytes() for p in ours], [Path(p).read_bytes() for p in run["wordclouds"]])

    def test_the_check_and_the_run_find_the_same_error(self) -> None:
        pd.DataFrame({"content_text": [""], "label": ["real"]}).to_csv("empty.csv", index=False)
        for extra, code in (((), "YAM-DAT-010"), (("--set", "font_path=missing.ttf"), "YAM-CFG-013")):
            for mode in (("--check",), ("--output-dir", "out")):
                with self.subTest(extra=extra, mode=mode):
                    error = self.run_json("--input", "empty.csv", *extra, *mode, code=1)["error"]
                    self.assertEqual(error["code"], code)

    def test_only_wordclouds_needs_no_other_step(self) -> None:
        pd.read_csv("data.csv").rename(columns={"content_text": "content"}).to_parquet("corpus.parquet")
        Path("p.yml").write_text("storage: {backend: parquet, path: corpus.parquet}\n", encoding="utf-8")
        output = self.invoke(cli, "run", "p.yml", "--only", "wordclouds").stdout
        images = [p.name for p in Path("experiments").rglob("wordcloud_*.png")]
        self.assertEqual(sorted(images), ["wordcloud_corpus.png", "wordcloud_label_fake.png", "wordcloud_label_real.png"])
        self.assertIn("12 corpus rows", output)

    def test_check_shows_the_clouds_ahead(self) -> None:
        rows = pd.read_csv("data.csv")
        rows.loc[0, "label"] = None
        rows.to_csv("data.csv", index=False)
        result = self.run_json("--check")
        self.assertEqual(result["rows_without_label"], 1)
        clouds = {cloud["label"]: cloud for cloud in result["clouds"]}
        self.assertEqual(list(clouds), ["All Corpus", "fake", "real"])
        self.assertEqual(clouds["fake"]["top_words"]["visit"], 6)
        pd.read_csv("data.csv").drop(columns="label").to_csv("data.csv", index=False)
        result = self.run_json("--set", "per_label=false", "--check")
        self.assertEqual([cloud["name"] for cloud in result["clouds"]], ["corpus"])

    def test_check_and_run_find_the_same_problems(self) -> None:
        for option, code, expected in (
            ("text_column=body", "YAM-DAT-003", "content_text"),
            ("label_column=topic", "YAM-DAT-003", "per_label=false"),
            ("colormap=viridisx", "YAM-RUN-008", "viridisx"),
            ("background_color=whitex", "YAM-RUN-008", "whitex"),
            ("max_words=1", "YAM-CFG-001", "max_words"),
            ("runtime.n_jobs=2", "YAM-CFG-012", "runtime.n_jobs"),
        ):
            for extra in (("--check",), ("--output-dir", "out")):
                with self.subTest(option=option, extra=extra):
                    error = self.run_json("--set", option, *extra, code=1)["error"]
                    self.assertEqual(error["code"], code, error)
                    self.assertIn(expected, str(error))

    def test_nothing_to_draw_is_explained(self) -> None:
        off = ("--set", "per_label=false", "--set", "corpus_wide=false")
        for extra in (("--check",), ("--output-dir", "out")):
            self.assertIn("corpus_wide", self.run_json(*off, *extra, code=1)["error"]["hint"])
        pd.DataFrame({"content_text": ["", "12 3"], "label": ["a", "b"]}).to_csv("data.csv", index=False)
        for extra in (("--check",), ("--output-dir", "out")):
            self.assertEqual(self.run_json(*extra, code=1)["error"]["code"], "YAM-DAT-010")

    def test_a_label_named_like_the_whole_corpus_keeps_its_section(self) -> None:
        pd.read_csv("data.csv").replace({"label": {"fake": "All Corpus"}}).to_csv("data.csv", index=False)
        report = Path(self.run_json("--output-dir", "out")["files"]["report"]).read_text("utf-8")
        self.assertEqual(report.count("data:image/png"), 3)

    def test_the_results_of_a_pipeline_are_never_mixed(self) -> None:
        Path("run").mkdir()
        Path("run", "manifest.json").write_text("{}", encoding="utf-8")
        for extra in ((), ("--check",)):
            self.assertEqual(self.run_json("--output-dir", "run", *extra, code=1)["error"]["origin"], "--output-dir")
        Path("out").mkdir()
        Path("out", "wordcloud_corpus.png").write_bytes(b"mine")
        for extra in ((), ("--check",)):
            self.assertEqual(self.run_json("--output-dir", "out", *extra, code=1)["error"]["origin"], "--output-dir")
        self.assertEqual(Path("out", "wordcloud_corpus.png").read_bytes(), b"mine")


if __name__ == "__main__":
    unittest.main()
