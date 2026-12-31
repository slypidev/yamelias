"""Tests for the ``deep_learning`` step and ``yamelias-dl`` (T5.0).

The tests of the settings, the report and the wiring replace the training, so they need no PyTorch.
The classes marked with ``needs_torch`` train real networks.
"""

from __future__ import annotations

import json
import sys
import tempfile
import time
import unittest
from importlib.util import find_spec
from pathlib import Path
from typing import Any
from unittest import mock

import numpy as np
import pandas as pd
import yaml
from click.testing import CliRunner

from yamelias.cli import worker
from yamelias.cli.dl import dl_cli
from yamelias.cli.hub import _MODEL_SETTINGS as HUB_MODEL_SETTINGS
from yamelias.cli.main import cli
from yamelias.cli.runner import run_pipeline
from yamelias.cli.workflow_runner import plan_workflow_run, run_workflow
from yamelias.cli.workflow_worker import execute_job_request
from yamelias.colab.handover import build_bundle
from yamelias.core.cache import compute_semantic_cache_key, extract_with_file_digests
from yamelias.core.config import DeepLearningConfig, PipelineConfig, RuntimeConfig
from yamelias.core.errors import YameliasError
from yamelias.core.executor import JobResult, JobSpec
from yamelias.core.leaderboard import deep_learning_leaderboard_rows, read_leaderboard_csv
from yamelias.core.options import validate_settings
from yamelias.core.registry import get_step
from yamelias.core.splitting import split_corpus
from yamelias.deep_learning import pipeline
from yamelias.report.deep_learning import render_deep_learning_report

needs_torch = unittest.skipUnless(find_spec("torch"), "torch not installed")
SECRET = "TOPSECRETPATIENT"
WORDS = {"health": "doctor vaccine hospital nurse clinic", "sport": "goal team match player stadium"}
CPU = RuntimeConfig(device="cpu")


def corpus(rows: int = 30, *, noisy: bool = False) -> pd.DataFrame:
    """Return ``rows`` different texts of each label. ``noisy`` gives some of them the wrong label."""
    found = []
    for label, words in WORDS.items():
        other = next(name for name in WORDS if name != label)
        for i in range(rows):
            pair = words.split()[i % 5], words.split()[(i // 5) % 5]
            text = f"{pair[0]} said {SECRET} about {pair[1]} case{i}{label[0]}"
            found.append({"title": "", "content": text, "label": other if noisy and i % 4 == 0 else label})
    return pd.DataFrame(found)


def fake_network(plan: Any, config: Any, runtime: Any, *, checkpoint_dir: Path) -> dict[str, Any]:
    """Stand in for the training: it always answers the first label."""
    if config.save_checkpoint:
        checkpoint_dir.mkdir(parents=True, exist_ok=True)
        (checkpoint_dir / "model.pt").write_bytes(b"weights")
        (checkpoint_dir / "config.json").write_text("{}", encoding="utf-8")
    proba = np.tile([0.9, 0.1], (len(plan.split.y_test), 1))
    entry = {"train_loss": 0.5, "val_loss": 0.6, "val_f1_macro": 0.4, "val_accuracy": 0.5}
    return {
        "test_proba": proba, "train_pred": [0] * len(plan.fit_rows), "best_epoch": 1, "stopped_early": False,
        "epoch_history": [{"epoch": 1, **entry}, {"epoch": 2, **entry}], "precision_used": "fp32",
        "encode_seconds": 0.1, "fit_seconds": 1.5, "predict_seconds": 0.1, "input_size": 9,
        "total_params": 1234, "trainable_params": 1234, "peak_vram_mb": None,
    }  # fmt: skip


class InProcessExecutor:
    """Run the jobs of a workflow here, where the training is replaced."""

    def __init__(self) -> None:
        self.ran: list[str] = []

    def submit(self, job: JobSpec, resolved_inputs: dict[str, Any], *, event_log: Any = None, cancel_event: Any = None) -> JobResult:
        self.ran.append(job.job_id)
        started = time.perf_counter()
        result = execute_job_request(
            {
                "job_id": job.job_id, "step": job.step, "run_id": job.run_id, "attempt": job.attempt,
                "job_dir": str(job.job_dir), "with_config": job.with_config, "resolved_inputs": resolved_inputs,
            }
        )  # fmt: skip
        return JobResult(
            job.job_id, "ok", job.attempt, 0, time.perf_counter() - started, outputs=result["outputs"],
            metrics=result["metrics"], leaderboard_rows=result["leaderboard_rows"],
        )  # fmt: skip


class Case(unittest.TestCase):
    def setUp(self) -> None:
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name).resolve()
        self.csv = self.root / "data.csv"
        corpus().to_csv(self.csv, index=False)

    def assert_error(self, code: str, call: Any, *args: Any, words: tuple[str, ...] = (), **kwargs: Any) -> YameliasError:
        with self.assertRaises(YameliasError) as ctx:
            call(*args, **kwargs)
        self.assertEqual(ctx.exception.code, code, str(ctx.exception))
        for word in words:
            self.assertIn(word, str(ctx.exception))
        return ctx.exception

    def write(self, name: str, content: dict[str, Any]) -> Path:
        path = self.root / name
        path.write_text(yaml.safe_dump(content, sort_keys=False), encoding="utf-8")
        return path

    def dl(self, *args: Any, code: int = 0) -> dict[str, Any]:
        result = CliRunner().invoke(dl_cli, [*map(str, args), "--json"])
        self.assertEqual(result.exit_code, code, result.output)
        return json.loads(result.stdout)


class StubbedCase(Case):
    """Replaces the only two functions that need PyTorch."""

    def setUp(self) -> None:
        super().setUp()
        for name, stand_in in (("_check_libraries", None), ("_run_torch_backend", fake_network)):
            patch = mock.patch.object(pipeline, name, side_effect=stand_in)
            patch.start()
            self.addCleanup(patch.stop)


class SettingsTests(Case):
    def error(self, words: tuple[str, ...], **settings: Any) -> None:
        with self.subTest(settings=settings):
            self.assert_error("YAM-CFG-001", validate_settings, DeepLearningConfig, settings, words=words)

    def test_typos_are_explained(self) -> None:
        self.error(("Unknown option", "Did you mean 'learning_rate'?"), learning_rat=0.1)
        self.error(("Unknown option", "Did you mean 'patience'?"), early_stopping={"patiense": 2})

    def test_architectures_only_accept_what_they_can_read(self) -> None:
        for architecture in ("textcnn", "bilstm", "bigru"):
            for representation in ("tfidf_svd", "sentence_transformer"):
                self.error((architecture, representation, "embedding"), architecture=architecture, representation=representation)
        self.error(("mlp", "tfidf_svd or sentence_transformer"), architecture="mlp", representation="embedding")

    def test_the_representation_follows_the_architecture_when_it_is_not_set(self) -> None:
        found = {name: DeepLearningConfig(architecture=name).representation for name in ("mlp", "textcnn", "bilstm", "bigru")}
        self.assertEqual(found, {"mlp": "tfidf_svd", "textcnn": "embedding", "bilstm": "embedding", "bigru": "embedding"})

    def test_values_out_of_bounds(self) -> None:
        for name, value in {
            "val_size": 0, "test_size": 1, "learning_rate": 0, "dropout": 1, "label_smoothing": 1, "epochs": 0,
            "batch_size": 0, "momentum": 1, "grad_clip": -1, "num_layers": 0, "report_max_error_samples": -1,
            "optimizer": "lion", "scheduler": "step", "precision": "fp8", "pooling": "sum", "class_weight": "auto",
            "kernel_sizes": [], "tfidf_ngram_range": [2, 1],
        }.items():  # fmt: skip
            self.error((name,), **{name: value})
        self.error(("kernel_sizes",), kernel_sizes=[3, 0])
        self.error(("kernel_sizes", "repeat"), kernel_sizes=[3, 3])
        self.error(("hidden_dims",), hidden_dims=[64, 0])
        self.error(("batch_norm", "layer_norm"), batch_norm=True, layer_norm=True)
        self.error(("batch_norm", "batch_size"), batch_norm=True, batch_size=1)
        self.error(("sentence_model",), architecture="mlp", representation="sentence_transformer", sentence_model=" ")

    def test_a_yaml_round_trip_keeps_everything(self) -> None:
        settings = DeepLearningConfig(
            architecture="mlp", hidden_dims=[64, 32], tfidf_ngram_range=(1, 3), early_stopping={"monitor": "val_f1_macro"}
        )
        text = yaml.safe_dump({"deep_learning": settings.model_dump(mode="json")})
        self.assertEqual(validate_settings(PipelineConfig, yaml.safe_load(text)).deep_learning, settings)

    def test_describe_lists_nested_options(self) -> None:
        options = {item["option"]: item for item in self.dl("--describe")["options"]}
        self.assertEqual(options["early_stopping.monitor"]["type"], "val_loss | val_f1_macro")
        self.assertEqual(options["architecture"]["type"], "mlp | textcnn | bilstm | bigru")
        self.assertNotIn("enabled", options)


class MissingTorchTests(Case):
    def test_the_run_and_the_check_say_how_to_install_it(self) -> None:
        with mock.patch.dict(sys.modules, {"torch": None}):
            for flags in (["--check"], ["--output-dir", self.root / "out"]):
                error = self.dl("--input", self.csv, *flags, code=1)["error"]
                self.assertEqual(error["code"], "YAM-RUN-007")
                self.assertIn('pip install -e ".[dl]"', error["hint"])
        self.assertFalse((self.root / "out" / "dl_metrics.csv").exists())


class ValidationRowsTests(unittest.TestCase):
    def test_they_come_from_training_and_keep_every_label(self) -> None:
        split = split_corpus(corpus(), DeepLearningConfig(), 42)
        fit, val = pipeline._split_validation(split, 0.2, 42)
        self.assertEqual(sorted([*fit, *val]), list(range(len(split.x_train))))
        self.assertEqual(set(split.y_train[val]), {0, 1})
        self.assertEqual(set(split.y_train[fit]), {0, 1})
        again = pipeline._split_validation(split, 0.2, 42)
        self.assertEqual([*fit, *val], [*again[0], *again[1]])

    def test_a_label_with_one_row_stays_in_training(self) -> None:
        split = mock.Mock(y_train=np.array([0] * 6 + [1] * 6 + [2]), train_dates=None)
        for size in (0.01, 0.2, 0.95):
            fit, val = pipeline._split_validation(split, size, 0)
            self.assertIn(12, fit)
            self.assertEqual(set(split.y_train[val]), {0, 1})
            self.assertEqual(set(split.y_train[fit]), {0, 1, 2})

    def test_too_few_rows_are_explained(self) -> None:
        split = mock.Mock(y_train=np.array([0, 1]), train_dates=None)
        with self.assertRaises(YameliasError) as ctx:
            pipeline._split_validation(split, 0.2, 0)
        self.assertEqual(ctx.exception.code, "YAM-DAT-005")

    def test_with_dates_they_are_the_most_recent(self) -> None:
        rows = corpus().assign(published_at=pd.date_range("2024-01-01", periods=60).to_series().sample(frac=1, random_state=1).values)
        config = DeepLearningConfig(split={"strategy": "temporal"})
        split = split_corpus(rows, config, 42)
        fit, val = pipeline._split_validation(split, 0.2, 42)
        self.assertLess(split.train_dates[fit].max(), split.train_dates[val].min())
        self.assertLess(split.train_dates[val].max(), split.test_dates.min())


class ReportTests(StubbedCase):
    def render(self, *, redact: bool, **settings: Any) -> str:
        """Return everything that the report writes: the page and its JSON."""
        config = DeepLearningConfig(**settings)
        folder = self.root / f"report-{redact}-{len(settings)}"
        result = pipeline.run_deep_learning(corpus(), config, CPU, output_dir=folder / "run")
        self.assertGreater(len(result.failures_df), 0)
        page = render_deep_learning_report(result, config, folder, redact_samples=redact)
        return page.read_text("utf-8") + page.with_suffix(".json").read_text("utf-8")

    def test_it_shows_curves_scores_and_errors(self) -> None:
        text = self.render(redact=False)
        for expected in ("Train Loss", "Validation Loss", "Validation F1 Macro", "Confusion Matrix", "Scores by Label", "1,234", SECRET):
            self.assertIn(expected, text)

    def test_redaction_leaves_no_text_anywhere(self) -> None:
        text = self.render(redact=True).lower()
        self.assertIn("redact_samples=true", text)
        self.assertIn("validation loss", text)
        for row in corpus()["content"]:
            for word in (row, row.split()[-1]):
                self.assertNotIn(word.lower(), text)
        self.assertNotIn(SECRET.lower(), text)

    def test_the_number_of_errors_is_limited(self) -> None:
        self.assertEqual(self.render(redact=False, report_max_error_samples=2).count(SECRET), 4)  # page and JSON
        self.assertNotIn(SECRET, self.render(redact=False, report_max_error_samples=0, epochs=3))

    def test_the_metrics_files_hold_no_texts(self) -> None:
        self.render(redact=True)
        for file in self.root.rglob("dl_m*"):
            self.assertNotIn(SECRET, file.read_text("utf-8"))


class WorkflowTests(StubbedCase):
    def workflow(self, **changes: Any) -> Path:
        job = {"step": "deep_learning", "inputs": {"data": str(self.csv)}, "with": {"epochs": 2}, **changes.pop("job", {})}
        runtime = {"experiments_dir": str(self.root / "exp"), "device": "cpu"}
        return self.write("wf.yml", {"name": "demo", "runtime": runtime, "jobs": {"net": job}, **changes})

    def run_it(self, path: Path) -> tuple[dict[str, Any], list[str]]:
        executor = InProcessExecutor()
        return run_workflow(path, executor=executor), executor.ran

    def actions(self, path: Path) -> list[str]:
        return [job["action"] for job in plan_workflow_run(path)["jobs"]]

    def test_a_matrix_fills_the_leaderboard_and_is_cached(self) -> None:
        path = self.workflow(job={"matrix": {"architecture": ["mlp", "textcnn", "bilstm", "bigru"]}})
        run, ran = self.run_it(path)
        self.assertEqual((run["run_status"], len(ran)), ("ok", 4))
        rows = read_leaderboard_csv(Path(run["run_dir"]) / "leaderboard.csv")
        self.assertEqual(set(rows["job_id"]), set(ran))
        self.assertEqual(set(rows["entry_id"]), {"mlp", "textcnn", "bilstm", "bigru"})
        self.assertEqual(set(rows["stage"]), {"deep_learning"})
        checkpoints = list(Path(run["run_dir"]).rglob("checkpoint/model.pt"))
        self.assertEqual(len(checkpoints), 4)
        self.assertEqual(self.run_it(path)[1], [])
        self.assertEqual(self.actions(path), ["cached"] * 4)

    def test_only_what_changes_the_result_changes_the_cache(self) -> None:
        self.run_it(self.workflow())
        for changes, expected in (
            ({"retries": 2, "timeout_minutes": 5}, "cached"),
            ({"with": {"epochs": 3}}, "execute"),
            ({"redact_samples": True}, "execute"),
        ):
            with self.subTest(changes=changes):
                self.assertEqual(self.actions(self.workflow(job=changes)), [expected])

    def test_the_cache_key_follows_the_device_and_the_libraries(self) -> None:
        spec = get_step("deep_learning")
        self.assertTrue(spec.device_sensitive)

        def key(device: str = "cpu", torch: str = "2.6.0") -> str:
            return compute_semantic_cache_key(
                step_name=spec.name, step_version=spec.step_version, with_config={}, input_digests={}, random_state=1,
                device_class=device, device_sensitive=spec.device_sensitive, library_versions={"torch": torch},
            )  # fmt: skip

        self.assertEqual(key(), key(torch="2.6.1"))
        self.assertEqual(len({key(), key("cuda"), key(torch="2.7.0")}), 3)

    def test_a_local_sentence_model_is_hashed_when_it_is_used(self) -> None:
        folder = self.root / "model"
        folder.mkdir()
        (folder / "config.json").write_text("{}", encoding="utf-8")
        settings = {"architecture": "mlp", "representation": "sentence_transformer", "sentence_model": str(folder)}
        first = extract_with_file_digests("deep_learning", settings)
        self.assertEqual(list(first), ["with.sentence_model"])
        (folder / "config.json").write_text('{"a": 1}', encoding="utf-8")
        self.assertNotEqual(first, extract_with_file_digests("deep_learning", settings))
        self.assertEqual(extract_with_file_digests("deep_learning", {**settings, "representation": "tfidf_svd"}), {})

    def test_private_results_are_only_saved_redacted(self) -> None:
        public = self.root / "public"

        def save(output: str, *, redact: bool) -> dict[str, Any]:
            path = self.workflow(
                job={"inputs": {"data": {"path": str(self.csv), "private": True}}, "redact_samples": redact},
                storage_roots={"public": {"path": str(public), "allow_private": False}},
                save={"it": {"from": "net", "output": output, "to": "public"}},
            )
            return self.run_it(path)[0]

        self.assert_error("YAM-SEC-001", save, "report", redact=False)
        self.assert_error("YAM-SEC-001", save, "checkpoint", redact=True)  # its vocabulary holds words of the texts
        self.assertFalse(public.exists())
        report = Path(save("report", redact=True)["saved"]["it"]["destination"])
        self.assertNotIn(SECRET.lower(), report.read_text("utf-8").lower())

    def test_the_cleaning_settings_are_kept_in_the_manifest(self) -> None:
        cleaned = self.write("cleaned.yml", {"preprocessing": {}})
        run, _ = self.run_it(self.workflow(job={"inputs": {"data": str(self.csv), "cleaned_with": str(cleaned)}}))
        manifest = json.loads(next(Path(run["run_dir"]).rglob("job_manifest.json")).read_text("utf-8"))
        self.assertTrue(manifest["cleaned_with"].endswith(".yml"))

    def test_wrong_settings_are_found_before_running(self) -> None:
        path = self.workflow(job={"with": {"architecture": "textcnn", "representation": "tfidf_svd"}})
        self.assert_error("YAM-CFG-001", plan_workflow_run, path, words=("cannot use representation",))

    def test_leaderboard_rows(self) -> None:
        metrics = {"architecture": "bigru", "representation": "embedding", "test_f1_macro": 0.8, "test_accuracy": 0.9, "fit_seconds": 2, "device_used": "cuda"}
        (row,) = deep_learning_leaderboard_rows(metrics, job_id="net", shared_split=True)
        self.assertEqual((row["job_id"], row["primary_metric"], row["primary_score"]), ("net", "test_f1_macro", 0.8))
        self.assertEqual((row["model_id"], row["device"], row["shared_split"]), ("bigru · embedding", "cuda", True))


class LegacyPipelineTests(StubbedCase):
    MODELS = {"models": {"nb": {"name": "NB", "class": "MultinomialNB"}}, "vectorizers": {"TfidfVectorizer": {}}}

    def pipeline(self, *, shared: bool = False, **sections: Any) -> Path:
        corpus().to_parquet(self.root / "corpus.parquet")
        runtime = {"experiments_dir": str(self.root / "exp"), "n_jobs": 1, "device": "cpu", "shared_split": shared}
        storage = {"backend": "parquet", "path": str(self.root / "corpus.parquet")}
        return self.write("p.yml", {"runtime": runtime, "storage": storage, "deep_learning": {"enabled": True}, **sections})

    def test_only_this_stage(self) -> None:
        result = CliRunner().invoke(cli, ["run", str(self.pipeline()), "--only", "deep_learning", "--json"])
        self.assertEqual(result.exit_code, 0, result.output)
        summary = json.loads(result.stdout)
        run_dir = Path(summary["run_dir"])
        self.assertTrue((run_dir / "deep_learning" / "checkpoint" / "model.pt").is_file())
        self.assertEqual(list(read_leaderboard_csv(run_dir / "leaderboard.csv")["job_id"]), ["deep_learning"])
        manifest = json.loads((run_dir / "manifest.json").read_text("utf-8"))
        self.assertIn("deep_learning:checkpoint_model", manifest["artifacts"])

    def test_it_shares_the_split_with_classification(self) -> None:
        classification = {"enabled": True, **self.MODELS, "cv": {"parameters": {"n_splits": 2}}, "search": {"method": "grid"}}
        with self.assertLogs("yamelias", "WARNING") as logs:
            summary = run_pipeline(self.pipeline(shared=True, classification={**classification, "test_size": 0.3}))
        self.assertIn("classification's split for deep_learning; overriding deep_learning test_size", "\n".join(logs.output))
        rows = read_leaderboard_csv(Path(summary["run_dir"]) / "leaderboard.csv")
        self.assertEqual(dict(zip(rows["job_id"], rows["shared_split"])), {"classification": True, "deep_learning": True})
        artifact = json.loads(Path(summary["shared_split"]).read_text("utf-8"))
        self.assertEqual(summary["dl_metrics"]["test_samples"], artifact["test_count"])
        meta = json.loads((Path(summary["run_dir"]) / "deep_learning" / "dl_meta.json").read_text("utf-8"))
        self.assertEqual(meta["shared_split"]["source"], "classification")

    def test_stages_that_cannot_share_a_split_are_refused(self) -> None:
        for changes, words in (({"label_column": "topic"}, "label columns"), ({"split": {"strategy": "temporal"}}, "split policies")):
            path = self.pipeline(shared=True, classification={"enabled": True, **self.MODELS, **changes})
            with self.subTest(changes=changes):
                self.assert_error("YAM-CFG-013", run_pipeline, path, words=("classification and deep_learning", words))

    def test_colab_pack(self) -> None:
        settings = {"architecture": "mlp", "representation": "sentence_transformer"}
        for section, embeds in (({}, False), (settings, True)):
            path = self.pipeline(deep_learning=section, colab={"extras": []})
            out = self.root / f"bundle{embeds}"
            result = CliRunner().invoke(cli, ["colab", "pack", str(path), "--stage", "deep_learning", "--output-dir", str(out)])
            self.assertEqual(result.exit_code, 0, result.output)
            notebook = (out / "run_deep_learning_colab.ipynb").read_text("utf-8")
            self.assertIn(".[embeddings,dl]" if embeds else ".[dl]", notebook)
            self.assertTrue((out / "corpus_snapshot.parquet").is_file())


class MachinesTests(StubbedCase):
    def bundle(self, **settings: Any) -> str:
        folder = self.root / "job"
        folder.mkdir(exist_ok=True)
        job = JobSpec("net", "deep_learning", "run", folder, with_config=settings, attempt_id="a" * 32)
        build_bundle(job, {"data": str(self.csv)})
        return (folder / "colab_bundle" / "requirements.txt").read_text("utf-8")

    def test_colab_installs_what_the_settings_need(self) -> None:
        plain = self.bundle(epochs=2)
        self.assertIn("torch", plain)
        self.assertNotIn("sentence-transformers", plain)
        self.assertIn("sentence-transformers", self.bundle(architecture="mlp", representation="sentence_transformer"))

    def test_a_local_model_folder_does_not_leave_this_computer(self) -> None:
        settings = {"architecture": "mlp", "representation": "sentence_transformer", "sentence_model": str(self.root)}
        self.assert_error("YAM-CFG-016", self.bundle, words=("sentence_model",), **settings)
        self.assertIn("sentence_model", HUB_MODEL_SETTINGS)

    def test_workers_report_the_extra(self) -> None:
        for installed, expected in (({"torch", "scikit-learn"}, True), ({"torch"}, False)):
            with mock.patch.object(worker, "_version", side_effect=lambda name, has=installed: "1.0" if name in has else None):
                self.assertEqual("dl" in worker.detect_capabilities()["extras"], expected)


class NetworkCase(Case):
    """Small settings with which every network learns the corpus."""

    SMALL = {"epochs": 12, "batch_size": 8, "learning_rate": 0.01, "embedding_dim": 16, "hidden_dims": [16], "min_token_freq": 1}
    NETWORKS = {
        "mlp": {"svd_components": 8, "batch_norm": True, "scheduler": "cosine"},
        "textcnn": {"kernel_sizes": [2, 3], "num_filters": 8, "scheduler": "linear", "label_smoothing": 0.1},
        "bilstm": {"hidden_dim": 8, "pooling": "mean", "num_layers": 2, "scheduler": "reduce_on_plateau", "layer_norm": True},
        "bigru": {"hidden_dim": 8, "pooling": "last", "class_weight": "balanced", "optimizer": "adam", "grad_clip": 0.5},
    }

    def fit(self, architecture: str, *, data: pd.DataFrame | None = None, device: str = "cpu", **settings: Any) -> Any:
        config = DeepLearningConfig(architecture=architecture, **{**self.SMALL, **self.NETWORKS[architecture], **settings})
        out = self.root / f"{architecture}-{len(list(self.root.iterdir()))}"
        data = corpus() if data is None else data
        return pipeline.run_deep_learning(data, config, RuntimeConfig(device=device), output_dir=out)


@needs_torch
class TrainingTests(NetworkCase):
    """Real training of every architecture."""

    def test_every_network_learns_and_its_checkpoint_gives_the_same_answers(self) -> None:
        from yamelias.deep_learning import load_checkpoint

        for name in self.NETWORKS:
            with self.subTest(architecture=name):
                result = self.fit(name)
                self.assertGreater(result.metrics["test_f1_macro"], 0.9)
                self.assertGreater(result.metrics["total_params"], 0)
                self.assertLess(result.epoch_history[-1]["train_loss"], result.epoch_history[0]["train_loss"])
                self.assertEqual(sum(map(sum, result.confusion_matrix)), result.metrics["test_samples"])
                config = DeepLearningConfig(architecture=name)
                split = split_corpus(corpus(), config, 42)
                opened = load_checkpoint(result.checkpoint_dir)
                truth = split.label_encoder.inverse_transform(split.y_test)
                right = np.mean([a == b for a, b in zip(opened.predict(split.x_test.tolist()), truth)])
                self.assertAlmostEqual(right, result.metrics["test_accuracy"], places=5)
                self.assertEqual(opened.predict([]), [])
                self.assertEqual(len(opened.predict(["", "zzz unseen"])), 2)

    def test_the_other_options_also_train(self) -> None:
        for name, settings in (
            ("bilstm", {"pooling": "max", "bidirectional": False}),
            ("bilstm", {"pooling": "last", "num_layers": 1}),
            ("bigru", {"pooling": "max", "hidden_dims": []}),
            ("textcnn", {"optimizer": "sgd", "kernel_sizes": [2, 40], "grad_clip": 0}),
            ("mlp", {"batch_size": 5, "early_stopping": {"enabled": False}}),
        ):
            with self.subTest(architecture=name, settings=settings):
                self.assertEqual(len(self.fit(name, epochs=2, **settings).epoch_history), 2)

    def test_the_same_seed_repeats_the_run(self) -> None:
        import torch

        for name in self.NETWORKS:
            before = torch.random.get_rng_state()
            first, second = (self.fit(name, epochs=2) for _ in range(2))
            self.assertTrue(torch.equal(before, torch.random.get_rng_state()))
            for a, b in zip(first.epoch_history, second.epoch_history, strict=True):
                self.assertEqual({**a, "seconds": 0}, {**b, "seconds": 0})

    def test_the_scores_of_a_text_do_not_depend_on_its_batch(self) -> None:
        from yamelias.deep_learning import load_checkpoint

        texts = ["goal", "doctor vaccine hospital nurse clinic doctor said about", "team match"]
        for name in self.NETWORKS:
            opened = load_checkpoint(self.fit(name, epochs=1).checkpoint_dir)
            alone = np.concatenate([opened.predict_proba([text]) for text in texts])
            np.testing.assert_allclose(opened.predict_proba(texts), alone, atol=1e-5, err_msg=name)

    def test_early_stopping_keeps_the_best_weights(self) -> None:
        import torch

        from yamelias.deep_learning import training

        for monitor, best in (("val_loss", min), ("val_f1_macro", max)):
            stop = {"patience": 2, "monitor": monitor}
            snapshots = []
            real = training._BestWeights.update

            def spy(self: Any, model: Any, scores: Any, epoch: int, real: Any = real, seen: Any = snapshots) -> bool:
                seen.append({name: value.clone() for name, value in model.state_dict().items()})
                return real(self, model, scores, epoch)

            with mock.patch.object(training._BestWeights, "update", spy):
                result = self.fit("textcnn", data=corpus(noisy=True), epochs=60, early_stopping=stop)
            values = [entry[monitor] for entry in result.epoch_history]
            self.assertTrue(result.metrics["stopped_early"])
            self.assertEqual(result.metrics["best_epoch"], values.index(best(values)) + 1)
            self.assertEqual(len(values), result.metrics["best_epoch"] + 2)
            saved = torch.load(result.checkpoint_dir / "model.pt", weights_only=True)
            kept = snapshots[result.metrics["best_epoch"] - 1]
            self.assertTrue(all(torch.equal(saved[name], kept[name]) for name in saved))

    def test_schedulers_change_the_learning_rate(self) -> None:
        def rates(scheduler: str, **settings: Any) -> list[float]:
            history = self.fit("textcnn", scheduler=scheduler, epochs=4, early_stopping={"enabled": False}, **settings).epoch_history
            return [entry["learning_rate"] / 0.01 for entry in history]

        np.testing.assert_allclose(rates("none"), [1, 1, 1, 1])
        np.testing.assert_allclose(rates("linear"), [1, 0.75, 0.5, 0.25])
        np.testing.assert_allclose(rates("cosine"), [(1 + np.cos(np.pi * i / 4)) / 2 for i in range(4)])

    def test_gradient_clipping_and_class_weights(self) -> None:
        import torch

        from yamelias.deep_learning import training

        with mock.patch.object(torch.nn.utils, "clip_grad_norm_", wraps=torch.nn.utils.clip_grad_norm_) as clip:
            self.fit("textcnn", epochs=1, grad_clip=0)
            clip.assert_not_called()
            self.fit("textcnn", epochs=1, grad_clip=0.5)
            self.assertEqual({call.args[1] for call in clip.call_args_list}, {0.5})
        config = DeepLearningConfig(class_weight="balanced", label_smoothing=0.2)
        loss, _ = training._build_losses(torch, config, np.array([0, 0, 0, 1]), 3, "cpu")
        np.testing.assert_allclose(loss.weight, [4 / 9, 4 / 3, 4 / 3], rtol=1e-6)
        self.assertEqual(loss.label_smoothing, 0.2)

    def test_a_training_that_diverges_is_explained(self) -> None:
        with mock.patch("yamelias.deep_learning.training._train_epoch", return_value=float("nan")):
            self.assert_error("YAM-RUN-024", self.fit, "mlp", words=("epoch 1", "learning_rate"))

    def test_precision_follows_the_device(self) -> None:
        import torch

        from yamelias.deep_learning.training import resolve_precision

        self.assertEqual(resolve_precision(torch, "auto", "cpu"), "fp32")
        self.assertEqual(resolve_precision(torch, "auto", "mps"), "fp32")
        self.assert_error("YAM-CFG-013", resolve_precision, torch, "fp16", "cpu", words=("bf16, fp32",))
        for name in self.NETWORKS:
            self.assertEqual(self.fit(name, epochs=1, precision="bf16").metrics["precision_used"], "bf16")

    def test_nothing_of_an_older_checkpoint_is_left(self) -> None:
        out = self.root / "same"
        for config, expected in (
            (DeepLearningConfig(architecture="mlp", epochs=1), {"model.pt", "config.json", "vocab.json", "features.npz"}),
            (DeepLearningConfig(epochs=1), {"model.pt", "config.json", "vocab.json"}),
            (DeepLearningConfig(epochs=1, save_checkpoint=False), set()),
        ):
            result = pipeline.run_deep_learning(corpus(), config, CPU, output_dir=out)
            self.assertEqual({path.name for path in (out / "checkpoint").iterdir()}, expected)
            self.assertEqual(result.checkpoint_dir is not None, config.save_checkpoint)

    def test_a_damaged_checkpoint_is_explained(self) -> None:
        from yamelias.deep_learning import load_checkpoint

        folder = self.fit("mlp", epochs=1).checkpoint_dir
        (folder / "model.pt").write_bytes(b"not a model")
        self.assert_error("YAM-CFG-014", load_checkpoint, folder)
        self.assert_error("YAM-CFG-014", load_checkpoint, self.root / "missing")

    def test_texts_in_other_scripts(self) -> None:
        words = {"a": "अस्पताल डॉक्टर टीका", "b": "खेल टीम मैच"}
        rows = [{"content": f"{words[label]} {i}", "label": label} for i in range(20) for label in words]
        self.assertGreater(self.fit("textcnn", data=pd.DataFrame(rows)).metrics["test_f1_macro"], 0.9)

    def test_sentence_vectors(self) -> None:
        from yamelias.deep_learning import features, load_checkpoint

        def encode(texts: list[str], **_: Any) -> np.ndarray:
            return np.array([[sum(w in text for w in words.split()) for words in WORDS.values()] for text in texts], dtype=float)

        settings = {"representation": "sentence_transformer", "sentence_model": "some/model"}
        with (
            mock.patch.object(pipeline, "check_sentence_model") as check,
            mock.patch.object(features, "_load_sentence_model", return_value=mock.Mock(encode=encode)),
        ):
            result = self.fit("mlp", **settings)
            check.assert_called_once_with("some/model")
            self.assertEqual({path.name for path in result.checkpoint_dir.iterdir()}, {"model.pt", "config.json"})
            self.assertEqual(load_checkpoint(result.checkpoint_dir).predict(["goal team"]), ["sport"])
        self.assertGreater(result.metrics["test_f1_macro"], 0.9)

    @unittest.skipUnless(find_spec("sentence_transformers"), "sentence-transformers not installed")
    def test_a_folder_that_is_not_a_model(self) -> None:
        error = self.dl(
            "--input", self.csv, "--set", "architecture=mlp", "--set", "representation=sentence_transformer",
            "--set", f"sentence_model={self.root.as_posix()}", "--check", code=1,
        )["error"]  # fmt: skip
        self.assertEqual((error["code"], error["origin"]), ("YAM-CFG-014", "deep_learning.sentence_model"))

    def test_the_command_from_start_to_end(self) -> None:
        from yamelias.deep_learning import load_checkpoint

        cleaned = self.write("cleaned.yml", {"preprocessing": {"datasets": [{"file": "posts.csv"}]}})
        flags = [f"--set={name}={json.dumps(value)}" for name, value in self.SMALL.items()]
        plan = self.dl("--input", self.csv, *flags, "--check")
        self.assertEqual((plan["train_rows"] + plan["validation_rows"], plan["test_rows"]), (48, 12))
        for name in self.NETWORKS:
            with self.subTest(architecture=name):
                out = self.root / f"cli-{name}"
                command = ["--input", self.csv, *flags, "--set", f"architecture={name}", "--set", "runtime.device=cpu"]
                done = self.dl(*command, "--cleaned-with", cleaned, "--output-dir", out)
                self.assertGreater(done["scores"]["test_f1_macro"], 0.9)
                for file in done["files"].values():
                    self.assertTrue(Path(file).is_file(), file)
                self.assertEqual(len(load_checkpoint(out / "checkpoint").predict(["goal team"])), 1)
                manifest = json.loads((out / "manifest.json").read_text("utf-8"))
                self.assertIn("cleaning_config", json.dumps(manifest["model_metadata"]))
                again = self.dl("--input", self.csv, "--step-config", done["files"]["settings"], "--output-dir", self.root / f"again-{name}")
                self.assertEqual(again["scores"], done["scores"])

    def test_a_workflow_job_trains_in_its_own_process(self) -> None:
        jobs = {
            "net": {
                "step": "deep_learning", "inputs": {"data": str(self.csv)}, "redact_samples": True,
                "with": {**self.SMALL, "architecture": "bigru"},
            }
        }  # fmt: skip
        runtime = {"experiments_dir": str(self.root / "exp"), "device": "cpu"}
        run = run_workflow(self.write("wf.yml", {"name": "demo", "runtime": runtime, "jobs": jobs}))
        self.assertEqual(run["run_status"], "ok")
        self.assertEqual(len(list(Path(run["run_dir"]).rglob("checkpoint/model.pt"))), 1)
        for report in Path(run["run_dir"]).rglob("report_*"):
            self.assertNotIn(SECRET.lower(), report.read_text("utf-8").lower())


def cuda_works() -> bool:
    if not find_spec("torch"):
        return False
    import torch

    return torch.cuda.is_available()


@unittest.skipUnless(cuda_works(), "no CUDA GPU")
class GpuTests(NetworkCase):
    """The same networks on the GPU, in every precision that it has."""

    def test_every_network_learns_in_every_precision(self) -> None:
        import torch

        from yamelias.deep_learning import load_checkpoint
        from yamelias.deep_learning.training import resolve_precision

        kinds = ["fp32", "fp16", *(["bf16"] if resolve_precision(torch, "auto", "cuda") == "bf16" else [])]
        for name in self.NETWORKS:
            for precision in kinds:
                with self.subTest(architecture=name, precision=precision):
                    result = self.fit(name, device="cuda", precision=precision)
                    self.assertEqual((result.metrics["device_used"], result.metrics["precision_used"]), ("cuda", precision))
                    self.assertGreater(result.metrics["test_f1_macro"], 0.9)
                    self.assertGreater(result.metrics["peak_vram_mb"], 0)
                    self.assertEqual(load_checkpoint(result.checkpoint_dir).predict(["goal team match"]), ["sport"])


if __name__ == "__main__":
    unittest.main()
