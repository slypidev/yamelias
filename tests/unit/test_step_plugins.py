"""Tests for custom `step` plugins: allowlist, contract, workflows, cache, privacy and standalone CLI (T2.2)."""

from __future__ import annotations

import importlib
import json
import os
import shutil
import sys
import tempfile
import textwrap
import unittest
from dataclasses import replace
from pathlib import Path
from typing import Any
from unittest import mock

import pandas as pd
import yaml
from click.testing import CliRunner
from pydantic import BaseModel, ConfigDict

from yamelias.cli.main import cli
from yamelias.cli.workflow_runner import _job_digests, plan_workflow_run, run_workflow
from yamelias.core import registry as step_registry
from yamelias.core.config import PluginsConfig, RuntimeConfig
from yamelias.core.errors import ConfigError, PluginError, StepExecutionError
from yamelias.core.events import summarize_run_events
from yamelias.core.overwatch import ArtifactOverwatch
from yamelias.core.plugins import PluginSpec, load_step_plugins, run_step_plugin
from yamelias.core.registry import (
    PortSpec,
    StepDescriptor,
    StepRunContext,
    StepRunResult,
    workflow_steps,
)
from yamelias.core.workflow import load_and_validate_workflow, validate_workflow_dict

SECRET = "TOP_SECRET_PATIENT_42"

ACME_MODULE = '''
import os
from pathlib import Path

import pandas as pd
from pydantic import BaseModel, ConfigDict

from yamelias.core.plugins import PluginSpec
from yamelias.core.registry import PortSpec, StepDescriptor, StepRunResult

VERSION = "@VERSION@"


class StatsConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")
    column: str = "content"
    bonus: int = 0
    lexicon: str | None = None
    benchmark: str = "default"
    folder: str | None = None
    mode: str = "ok"


def run_stats(ctx):
    with open(os.environ["ACME_LOG"], "a", encoding="utf-8") as log:
        log.write(ctx.job_id + "\\n")
    print("noise on stdout")
    if ctx.config.mode == "crash":
        raise ValueError("bad column")
    if ctx.config.mode == "exit0":
        raise SystemExit(0)
    texts = pd.read_parquet(ctx.inputs["data"]) if ctx.inputs["data"].endswith(".parquet") else pd.read_csv(ctx.inputs["data"])
    words = int(texts[ctx.config.column].str.split().str.len().sum()) + ctx.config.bonus
    extra_text = ""
    if ctx.config.folder:
        folder_p = Path(ctx.config.folder)
        if folder_p.is_dir():
            extra_text = "|".join(sorted(p.read_text(encoding="utf-8") for p in folder_p.rglob("*") if p.is_file()))
    pd.DataFrame([{"words": words, "benchmark": ctx.config.benchmark, "folder_text": extra_text}]).to_csv(
        ctx.job_dir / "stats.csv", index=False
    )
    sample = "" if ctx.redact_samples else str(texts[ctx.config.column].iloc[0])
    (ctx.job_dir / "report.html").write_text(f"<html><body>{words} {sample}</body></html>", encoding="utf-8")
    (ctx.job_dir / "custom_manifest.json").write_text('{"owner":"plugin"}\\n', encoding="utf-8")
    outputs = {
        "stats": ctx.job_dir / "stats.csv",
        "report": str(ctx.job_dir / "report.html"),
        "manifest": ctx.job_dir / "custom_manifest.json",
    }
    if ctx.config.mode == "missing":
        del outputs["stats"]
    row = {"job_id": "spoofed", "entry_id": "words", "model_id": "stats", "primary_metric": "words", "primary_score": words}
    return StepRunResult(outputs=outputs, metrics={"words": words, "benchmark": ctx.config.benchmark}, leaderboard_rows=[row])


def check_stats(ctx):
    if ctx.config.mode == "exit0":
        raise SystemExit(0)
    return {"rows": len(pd.read_csv(ctx.inputs["data"]))}


def _spec(name, **extra):
    descriptor = StepDescriptor(
        name=name,
        config_section=name,
        config_model=StatsConfig,
        extras=(),
        inputs=(PortSpec("data", "dataset"),),
        outputs=(
            PortSpec("stats", "table"),
            PortSpec("report", "html_report"),
            PortSpec("manifest", "manifest"),
            PortSpec("settings", "settings"),
        ),
        run_fn=run_stats,
        check_fn=check_stats,
        **extra,
    )
    return PluginSpec(name=name, kind="step", factory=lambda: descriptor, version=VERSION)


def text_stats():
    return _spec("text_stats", supports_redaction=True)


def live_stats():
    return _spec("live_stats", cacheable=False)


def shout():
    return PluginSpec(name="shout", kind="preprocessor", factory=lambda text: text.upper() + " @VERSION@", version=VERSION)
'''


class _FakeEntryPoint:
    def __init__(self, name: str, obj: Any, dist: str = "acme", version: str = "1.0.0") -> None:
        self.name = name
        self.dist = mock.Mock(version=version)
        self.dist.name = dist
        self._obj = obj
        self.loaded = 0

    def load(self) -> Any:
        self.loaded += 1
        return self._obj


class _Config(BaseModel):
    model_config = ConfigDict(extra="forbid")
    size: int = 1


def _run_nothing(ctx: StepRunContext) -> StepRunResult:
    return StepRunResult()


def descriptor(name: str = "custom", **changes: Any) -> StepDescriptor:
    fields: dict[str, Any] = {
        "name": name,
        "config_section": name,
        "config_model": _Config,
        "extras": (),
        "inputs": (PortSpec("data", "dataset"),),
        "outputs": (PortSpec("table", "table"),),
        "run_fn": _run_nothing,
    }
    return StepDescriptor(**(fields | changes))


def entry_point(name: str = "custom", made: Any = None, *, version: str = "1.0.0", dist_version: str = "1.0.0") -> _FakeEntryPoint:
    built = descriptor(name) if made is None else made
    return _FakeEntryPoint(name, PluginSpec(name=name, kind="step", factory=lambda: built, version=version), version=dist_version)


def enable(*names: str, **extra: Any) -> PluginsConfig:
    return PluginsConfig(enabled=list(names), **extra)


def custom_workflow(plugins: dict[str, Any] | None = None, **job: Any) -> dict[str, Any]:
    return {
        "name": "demo",
        "plugins": {"enabled": ["custom"]} if plugins is None else plugins,
        "jobs": {"mine": {"step": "custom", "inputs": {"data": "a.csv"}, **job}},
    }


class StepPluginLoadingTests(unittest.TestCase):
    def assert_plugin_error(self, code: str, ep: _FakeEntryPoint, *words: str) -> None:
        with self.assertRaises(PluginError) as ctx:
            load_step_plugins(enable(ep.name), entry_points=[ep])
        self.assertEqual(ctx.exception.code, code)
        for word in words:
            self.assertIn(word, str(ctx.exception))

    def test_only_allowlisted_entry_points_are_loaded(self) -> None:
        good, evil = entry_point(), entry_point("evil")
        registry, steps = load_step_plugins(enable("acme:custom", required=["custom"]), entry_points=[evil, good])
        self.assertEqual((good.loaded, evil.loaded), (1, 0))
        self.assertEqual(list(steps), ["custom"])
        self.assertEqual(registry.active_versions(), {"step:custom": "1.0.0"})

    def test_disabled_wins_and_missing_required_plugin_fails(self) -> None:
        ep = entry_point()
        _, steps = load_step_plugins(enable("custom", disabled=["acme:custom"]), entry_points=[ep])
        self.assertEqual(steps, {})
        with self.assertRaises(PluginError) as ctx:
            load_step_plugins(enable("custom", disabled=["custom"], required=["custom"]), entry_points=[ep])
        self.assertEqual((ctx.exception.code, ep.loaded), ("YAM-PLG-001", 0))

    def test_invalid_descriptors_are_rejected(self) -> None:
        cases = {
            "not a descriptor": ({"name": "custom"}, "StepDescriptor"),
            "spoofed name": (descriptor("other"), "other"),
            "no run_fn": (descriptor(run_fn=None), "run_fn"),
            "bad run_fn": (descriptor(run_fn="x"), "run_fn"),
            "bad check_fn": (descriptor(check_fn="x"), "check_fn"),
            "bad config instance": (descriptor(config_model=_Config()), "config_model"),
            "bad config class": (descriptor(config_model=dict), "config_model"),
            "bad ports": (descriptor(outputs=("table",)), "PortSpec"),
        }
        for case, (made, word) in cases.items():
            with self.subTest(case):
                self.assert_plugin_error("YAM-PLG-002", entry_point(made=made), word)
        for name in ("classification", "merge_reports"):
            with self.subTest(name):
                self.assert_plugin_error("YAM-PLG-002", entry_point(name), "built-in")

    def test_a_failing_factory_is_a_load_error(self) -> None:
        def broken() -> StepDescriptor:
            raise RuntimeError("no GPU")

        ep = _FakeEntryPoint("custom", PluginSpec(name="custom", kind="step", factory=broken))
        self.assert_plugin_error("YAM-PLG-004", ep, "no GPU")

    def test_plugin_and_distribution_versions_are_part_of_the_step_version(self) -> None:
        versions = {
            load_step_plugins(enable("custom"), entry_points=[ep])[1]["custom"].step_version
            for ep in (
                entry_point(),
                entry_point(version="2.0.0"),
                entry_point(dist_version="2.0.0"),
                entry_point(made=descriptor(step_version="9")),
            )
        }
        self.assertEqual(len(versions), 4)

    def test_built_in_steps_are_never_changed(self) -> None:
        before = dict(step_registry.BUILTIN_STEPS), dict(step_registry.WORKFLOW_EXTRA_STEPS)
        wf = validate_workflow_dict(custom_workflow(), entry_points=[entry_point()])
        self.assertIn("custom", wf.steps)
        self.assertEqual((step_registry.BUILTIN_STEPS, step_registry.WORKFLOW_EXTRA_STEPS), before)
        self.assertNotIn("custom", workflow_steps())
        with self.assertRaises(ConfigError):
            validate_workflow_dict(custom_workflow({}), entry_points=[entry_point()])
        with self.assertRaises(ConfigError):
            workflow_steps(extra_steps={"rag": descriptor("rag")})


class StepPluginValidationTests(unittest.TestCase):
    def rejected(self, raw: dict[str, Any], *entry_points: _FakeEntryPoint) -> ConfigError:
        with self.assertRaises(ConfigError) as ctx:
            validate_workflow_dict(raw, entry_points=entry_points or [entry_point()])
        return ctx.exception

    def test_unapproved_step_is_unknown_and_never_loaded(self) -> None:
        ep = entry_point()
        for plugins in ({}, {"enabled": ["other"]}, {"enabled": ["custom"], "disabled": ["custom"]}):
            with self.subTest(plugins):
                error = self.rejected(custom_workflow(plugins), ep)
                self.assertEqual(error.code, "YAM-CFG-001")
                self.assertIn("plugins.enabled", error.hint or "")
        self.assertEqual(ep.loaded, 0)

    def test_settings_are_checked_with_the_model_of_the_plugin(self) -> None:
        error = self.rejected(custom_workflow(**{"with": {"sise": 3}}))
        self.assertEqual((error.code, error.origin), ("YAM-CFG-001", "jobs.mine.with.sise"))
        self.assertIn("size", error.hint or "")

        class Needy(BaseModel):
            model: str

        # A job without `with:` must fail before anything runs when a setting is required.
        error = self.rejected(custom_workflow(), entry_point(made=descriptor(config_model=Needy)))
        self.assertEqual(error.origin, "jobs.mine.with.model")

    def test_redaction_needs_support_from_the_plugin(self) -> None:
        raw = custom_workflow(redact_samples=True)
        self.assertEqual(self.rejected(raw).code, "YAM-CFG-015")
        validate_workflow_dict(raw, entry_points=[entry_point(made=descriptor(supports_redaction=True))])

    def test_yaml_dates_in_settings_stay_serializable(self) -> None:
        import datetime

        class Dated(BaseModel):
            since: datetime.date

        raw = custom_workflow(**{"with": {"since": datetime.date(2024, 1, 2)}})
        wf = validate_workflow_dict(raw, entry_points=[entry_point(made=descriptor(config_model=Dated))])
        self.assertEqual(wf.jobs["mine"].with_config, {"since": "2024-01-02"})


class StepPluginDigestTests(unittest.TestCase):
    def test_outputs_with_several_paths_are_hashed_by_content(self) -> None:
        # A resumed run writes to the same paths, so hashing only the paths would reuse old results.
        from yamelias.core.events import EventLog

        with tempfile.TemporaryDirectory() as tmp:
            model = Path(tmp) / "model.bin"
            produced = {"up": {"models": {"a": str(model)}}}
            wf = validate_workflow_dict(custom_workflow(), entry_points=[entry_point()])
            job = replace(wf.jobs["mine"], inputs={"data": {"from": "up", "output": "models"}})
            seen = set()
            arrival_hashes: list[str] = []
            for idx, content in enumerate(("one", "two", "one")):
                model.write_text(content, encoding="utf-8")
                log_path = Path(tmp) / f"events_{idx}.jsonl"
                staged = ArtifactOverwatch().stage_inputs(job, produced, event_log=EventLog(log_path, run_id="r"))
                seen.add(json.dumps(_job_digests(job, wf.steps["custom"], staged)))
                evt = json.loads(log_path.read_text(encoding="utf-8").strip())
                arrival_hashes.append(evt["data"]["sha256"])
        self.assertEqual(len(seen), 2)
        self.assertNotEqual(arrival_hashes[0], arrival_hashes[1])
        self.assertEqual(arrival_hashes[0], arrival_hashes[2])


class RunStepPluginTests(unittest.TestCase):
    def setUp(self) -> None:
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.dir = Path(tmp.name).resolve() / "job"
        self.dir.mkdir()
        (self.dir / "t.csv").write_text("a\n1\n", encoding="utf-8")
        (self.dir.parent / "outside.csv").write_text("a\n", encoding="utf-8")

    def run_with(self, returned: Any, **changes: Any) -> StepRunResult:
        ctx = StepRunContext(job_id="mine", job_dir=self.dir, config=_Config(), inputs={}, runtime=RuntimeConfig())
        return run_step_plugin(descriptor(run_fn=lambda _: returned, **changes), ctx)

    def test_result_is_normalized(self) -> None:
        import numpy as np

        result = self.run_with(
            StepRunResult(
                outputs={"table": Path("t.csv")},
                metrics={"n": np.int64(3), "nan": float("nan")},
                leaderboard_rows=[{"job_id": "spoofed", "primary_score": np.float32(1)}],
            ),
            outputs=(PortSpec("table", "table"), PortSpec("extra", "file", required=False)),
        )
        self.assertEqual(result.outputs, {"table": str(self.dir / "t.csv"), "extra": None})
        self.assertEqual(result.metrics, {"n": 3, "nan": None})
        self.assertEqual(result.leaderboard_rows, [{"stage": "custom", "job_id": "mine", "primary_score": 1.0}])

    def test_broken_results_are_rejected(self) -> None:
        (self.dir / "job_manifest.json").write_text("{}", encoding="utf-8")
        (self.dir / "settings.yml").write_text("x: 1\n", encoding="utf-8")
        cases = {
            "wrong type": ({"table": "t.csv"}, "YAM-PLG-005"),
            "missing": (StepRunResult(), "YAM-RUN-013"),
            "null": (StepRunResult(outputs={"table": None}), "YAM-RUN-013"),
            "not written": (StepRunResult(outputs={"table": "no.csv"}), "YAM-RUN-013"),
            "undeclared": (StepRunResult(outputs={"table": "t.csv", "tabel": "t.csv"}), "YAM-PLG-005"),
            "not a path": (StepRunResult(outputs={"table": 3}), "YAM-PLG-005"),
            "outside": (StepRunResult(outputs={"table": "../outside.csv"}), "YAM-PLG-005"),
            "whole folder": (StepRunResult(outputs={"table": self.dir}), "YAM-PLG-005"),
            "reserved manifest": (StepRunResult(outputs={"table": "job_manifest.json"}), "YAM-PLG-005"),
            "reserved settings": (StepRunResult(outputs={"table": "settings.yml"}), "YAM-PLG-005"),
            "bad rows": (StepRunResult(outputs={"table": "t.csv"}, leaderboard_rows=["x"]), "YAM-PLG-005"),  # type: ignore[list-item]
        }
        for case, (returned, code) in cases.items():
            with self.subTest(case), self.assertRaises((PluginError, StepExecutionError)) as ctx:
                self.run_with(returned)
            self.assertEqual(ctx.exception.code, code, case)

        def _exit0(_: StepRunContext) -> StepRunResult:
            raise SystemExit(0)

        ctx_exit = StepRunContext(job_id="mine", job_dir=self.dir, config=_Config(), inputs={}, runtime=RuntimeConfig())
        with self.assertRaises(PluginError) as exit_ctx:
            run_step_plugin(descriptor(run_fn=_exit0), ctx_exit)
        self.assertEqual(exit_ctx.exception.code, "YAM-PLG-005")


class InstalledPluginCase(unittest.TestCase):
    """Install a plugin package in a temporary site folder that this process and its children can see."""

    def setUp(self) -> None:
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name).resolve()
        self.site = self.root / "site"
        self.log = self.root / "runs.log"
        self.evil_marker = self.root / "evil_was_imported"
        self.install("1.0.0")
        self.write_dist("evil", "1.0.0", {"evil_step": "evil_steps:evil"})
        (self.site / "evil_steps.py").write_text(
            f"open({str(self.evil_marker)!r}, 'w').close()\nevil = None\n", encoding="utf-8"
        )
        search = os.pathsep.join(filter(None, [str(self.site), os.environ.get("PYTHONPATH", "")]))
        for patch in (
            mock.patch.dict(os.environ, {"PYTHONPATH": search, "ACME_LOG": str(self.log)}),
            mock.patch.object(sys, "path", [str(self.site), *sys.path]),
            # Modules with a temporary folder in their path must not be written nor kept.
            mock.patch.object(sys, "dont_write_bytecode", True),
        ):
            patch.start()
            self.addCleanup(patch.stop)
        self.addCleanup(self.forget)
        self.forget()
        self.csv = self.root / "a.csv"
        self.write_csv()

    def tearDown(self) -> None:
        self.assertFalse(self.evil_marker.exists(), "Security violation: a plugin outside the allowlist was imported.")

    def forget(self) -> None:
        sys.modules.pop("acme_steps", None)
        sys.modules.pop("evil_steps", None)
        importlib.invalidate_caches()

    def write_dist(self, name: str, version: str, entry_points: dict[str, str]) -> None:
        for old in self.site.glob(f"{name}-*.dist-info"):
            shutil.rmtree(old)
        info = self.site / f"{name}-{version}.dist-info"
        info.mkdir(parents=True)
        (info / "METADATA").write_text(f"Metadata-Version: 2.1\nName: {name}\nVersion: {version}\n", encoding="utf-8")
        lines = "\n".join(f"{k} = {v}" for k, v in entry_points.items())
        (info / "entry_points.txt").write_text(f"[yamelias.plugins]\n{lines}\n", encoding="utf-8")

    def install(self, version: str) -> None:
        names = ("text_stats", "live_stats", "shout")
        self.write_dist("acme", version, {name: f"acme_steps:{name}" for name in names})
        source = textwrap.dedent(ACME_MODULE).replace("@VERSION@", version)
        (self.site / "acme_steps.py").write_text(source, encoding="utf-8")
        self.forget()

    def write_csv(self, rows: int = 6) -> None:
        texts = [f"Hospital record {i} for {SECRET}." for i in range(rows)]
        pd.DataFrame({"content_text": texts, "label": ["real", "fake"] * (rows // 2)}).to_csv(self.csv, index=False)

    def write(self, name: str, content: dict[str, Any]) -> Path:
        path = self.root / name
        path.write_text(yaml.safe_dump(content, sort_keys=False), encoding="utf-8")
        return path

    def workflow(self, jobs: dict[str, Any], enabled: tuple[str, ...] = ("text_stats",), **extra: Any) -> Path:
        return self.write(
            "root.yml",
            {
                "name": "demo",
                "runtime": {"experiments_dir": str(self.root / "exp"), "device": "cpu", "n_jobs": 1},
                "plugins": {"enabled": list(enabled)},
                "jobs": jobs,
                **extra,
            },
        )

    def stats_job(self, step: str = "text_stats", **extra: Any) -> dict[str, Any]:
        job = {"step": step, "inputs": {"data": str(self.csv)}, **extra}
        job["with"] = {"column": "content_text", **extra.get("with", {})}
        return job

    def clean_job(self, **config: Any) -> dict[str, Any]:
        off = ("filter_language", "remove_stopwords", "fix_contractions", "prepare_dataset", "generate_report")
        return {
            "step": "preprocessing",
            "inputs": {"files": [str(self.csv)]},
            "with": {"config": {**dict.fromkeys(off, False), **config}},
        }

    def run_ok(self, path: Path, **options: Any) -> dict[str, Any]:
        result = run_workflow(path, **options)
        self.assertEqual(result["run_status"], "ok", result["jobs"])
        return result

    def actions(self, path: Path, **options: Any) -> dict[str, str]:
        return {job["job_id"]: job["action"] for job in plan_workflow_run(path, **options)["jobs"]}

    def runs(self) -> list[str]:
        return self.log.read_text(encoding="utf-8").split() if self.log.exists() else []

    def cli(self, *args: str, code: int = 0) -> dict[str, Any]:
        result = CliRunner().invoke(cli, [*args, "--json"])
        self.assertEqual(result.exit_code, code, result.output)
        return json.loads(result.stdout)


class StepPluginWorkflowTests(InstalledPluginCase):
    def test_flat_and_composite_jobs_run_end_to_end(self) -> None:
        self.write(
            "template.yml",
            {
                "inputs": {"data": "dataset"},
                "outputs": {"stats": {"from": "count", "output": "stats"}, "report": {"from": "count", "output": "report"}},
                "jobs": {"count": {"step": "text_stats", "inputs": {"data": {"from": "workflow", "input": "data"}}}},
            },
        )
        corpus = {"from": "clean", "output": "corpus"}
        path = self.workflow(
            {
                "clean": self.clean_job(),
                "flat": {"step": "text_stats", "inputs": {"data": corpus}, "with": {"bonus": 5}},
                "bench": {"workflow": "template.yml", "inputs": {"data": corpus}},
                "all": {
                    "step": "merge_reports",
                    "inputs": {"reports": [{"from": "flat", "output": "report"}, {"from": "bench", "output": "report"}]},
                },
            },
            storage_roots={"disk": {"path": str(self.root / "saved")}},
            save={"stats": {"from": "bench", "output": "stats", "to": "disk"}},
        )
        valid = self.cli("validate", str(path))
        self.assertEqual(valid["plugins"], {"step:text_stats": "1.0.0"})
        self.assertEqual(self.cli("run", str(path), "--check")["plugins"], {"step:text_stats": "1.0.0"})

        result = self.cli("run", str(path))
        self.assertEqual(sorted(self.runs()), ["bench/count", "flat"])
        run_dir = Path(result["run_dir"])
        manifest = json.loads((run_dir / "manifest.json").read_text(encoding="utf-8"))
        self.assertEqual(manifest["plugins"], {"step:text_stats": "1.0.0"})
        self.assertTrue(Path(result["saved"]["stats"]["destination"]).is_file())

        board = pd.read_csv(run_dir / "leaderboard.csv").set_index("job_id")
        self.assertEqual(set(board.index), {"flat", "bench/count"})
        self.assertEqual(board.loc["flat", "primary_score"], board.loc["bench/count", "primary_score"] + 5)
        self.assertEqual(set(board["stage"]), {"text_stats"})

        job_dir = run_dir / "jobs" / "bench" / "count"
        settings = yaml.safe_load((job_dir / "settings.yml").read_text(encoding="utf-8"))
        self.assertEqual(
            settings,
            {"text_stats": {"column": "content", "bonus": 0, "lexicon": None, "benchmark": "default", "folder": None, "mode": "ok"}},
        )
        job_manifest = json.loads((job_dir / "job_manifest.json").read_text(encoding="utf-8"))
        self.assertEqual(job_manifest["plugins"], {"step:text_stats": "1.0.0"})
        self.assertEqual(set(job_manifest["artifacts"]), {"stats", "report", "manifest", "settings"})
        rows = json.loads((job_dir / "leaderboard_rows.json").read_text(encoding="utf-8"))
        self.assertEqual([row["job_id"] for row in rows], ["bench/count"])

        events = [json.loads(line) for line in (run_dir / "events.jsonl").read_text(encoding="utf-8").splitlines()]
        arrived = {e["job_id"]: e["data"] for e in events if e["event"] == "arrived_local"}
        for job_id in ("flat", "bench/count"):
            self.assertEqual((arrived[job_id]["from_job"], arrived[job_id]["output"]), ("clean", "corpus"))
            self.assertEqual(len(arrived[job_id]["sha256"]), 64)

    def test_private_data_is_blocked_unless_the_plugin_redacts_its_report(self) -> None:
        def path(**job: Any) -> Path:
            private = {"data": {"path": str(self.csv), "private": True}}
            return self.workflow(
                {"mine": {**self.stats_job(**job), "inputs": private}},
                storage_roots={"cloud": {"path": str(self.root / "cloud"), "allow_private": False}},
                save={"report": {"from": "mine", "output": "report", "to": "cloud"}},
            )

        with self.assertRaises(StepExecutionError) as ctx:
            run_workflow(path())
        self.assertEqual(ctx.exception.code, "YAM-SEC-001")
        self.assertFalse((self.root / "cloud").exists())

        saved = self.run_ok(path(redact_samples=True))["saved"]["report"]
        self.assertTrue(saved["redacted"])
        self.assertNotIn(SECRET, Path(saved["destination"]).read_text(encoding="utf-8"))

    def test_cache_and_its_invalidation(self) -> None:
        lexicon = self.root / "words.txt"
        lexicon.write_text("one", encoding="utf-8")
        folder = self.root / "extra_dir"
        folder.mkdir()
        (folder / "x.txt").write_text("v1", encoding="utf-8")
        path = self.workflow({"mine": self.stats_job(**{"with": {"lexicon": str(lexicon), "folder": str(folder), "benchmark": "squad"}})})
        self.assertEqual(self.actions(path), {"mine": "execute"})
        first = self.run_ok(path)
        self.assertEqual(self.actions(path), {"mine": "cached"})
        second = self.run_ok(path)
        self.assertEqual((second["jobs"]["mine"]["status"], len(self.runs())), ("cached", 1))
        # Custom plugin manifest output stays custom_manifest.json on cache hit (not overwritten with job_manifest.json).
        self.assertEqual(Path(second["jobs"]["mine"]["outputs"]["manifest"]).name, "custom_manifest.json")
        self.assertEqual(json.loads(Path(second["jobs"]["mine"]["outputs"]["manifest"]).read_text(encoding="utf-8")), {"owner": "plugin"})
        cached_manifest = json.loads((Path(second["run_dir"]) / "jobs" / "mine" / "job_manifest.json").read_text(encoding="utf-8"))
        self.assertEqual(cached_manifest["plugins"], {"step:text_stats": "1.0.0"})
        self.assertTrue(Path(second["leaderboard"]).is_file())
        self.assertEqual(summarize_run_events(second["run_dir"])["jobs"]["mine"]["status"], "cached")
        self.assertEqual(self.actions(path, use_cache=False), {"mine": "execute"})
        self.assertEqual(self.actions(path, use_cache=False, resume_run_id=first["run_id"]), {"mine": "cached"})
        self.run_ok(path, resume_run_id=first["run_id"], use_cache=False)
        self.assertEqual(len(self.runs()), 1)

        # Plugin settings named like operational fields (e.g. benchmark) are scientific and invalidate cache.
        path_glue = self.workflow(
            {"mine": self.stats_job(**{"with": {"lexicon": str(lexicon), "folder": str(folder), "benchmark": "glue"}})}
        )
        self.assertEqual(self.actions(path_glue), {"mine": "execute"})
        glue_run = self.run_ok(path_glue)
        self.assertEqual(pd.read_csv(glue_run["jobs"]["mine"]["outputs"]["stats"])["benchmark"].iloc[0], "glue")

        # Editing a file inside a folder named in a plugin's with: invalidates cache too.
        (folder / "x.txt").write_text("v2", encoding="utf-8")
        self.assertEqual(self.actions(path_glue), {"mine": "execute"})
        v2_run = self.run_ok(path_glue)
        self.assertEqual(pd.read_csv(v2_run["jobs"]["mine"]["outputs"]["stats"])["folder_text"].iloc[0], "v2")

        # Restore root.yml pointing at squad before version/csv/lexicon checks.
        path = self.workflow({"mine": self.stats_job(**{"with": {"lexicon": str(lexicon), "folder": str(folder), "benchmark": "squad"}})})
        self.install("1.1.0")
        self.assertEqual(self.actions(path), {"mine": "execute"})
        self.assertEqual(self.actions(path, resume_run_id=first["run_id"]), {"mine": "invalidated"})
        self.run_ok(path)
        self.write_csv(rows=8)
        self.assertEqual(self.actions(path), {"mine": "execute"})
        self.run_ok(path)
        self.assertEqual(len(self.runs()), 5)
        # A file named in the settings counts too, because yamelias cannot know what the plugin reads.
        lexicon.write_text("two", encoding="utf-8")
        self.assertEqual(self.actions(path), {"mine": "execute"})

    def test_a_step_that_is_not_cacheable_always_runs(self) -> None:
        path = self.workflow({"mine": self.stats_job("live_stats")}, enabled=("acme:live_stats",))
        run_id = self.run_ok(path)["run_id"]
        self.assertEqual(self.actions(path), {"mine": "execute"})
        self.assertEqual(self.actions(path, resume_run_id=run_id), {"mine": "execute"})
        self.run_ok(path)
        self.run_ok(path, resume_run_id=run_id)
        self.assertEqual(len(self.runs()), 3)

    def test_plugin_failures_are_structured(self) -> None:
        for mode, code in {"crash": "YAM-PLG-005", "missing": "YAM-RUN-013"}.items():
            with self.subTest(mode):
                result = run_workflow(self.workflow({"mine": self.stats_job(**{"with": {"mode": mode}})}))
                self.assertEqual((result["run_status"], result["jobs"]["mine"]["error"]["code"]), ("failed", code))

    def test_preprocessor_plugins_work_in_workflows_and_their_version_counts(self) -> None:
        path = self.workflow({"clean": self.clean_job(transforms=["shout"])}, enabled=("shout",))
        outputs = self.run_ok(path)["jobs"]["clean"]["outputs"]
        self.assertTrue(pd.read_parquet(outputs["corpus"])["content"].str.endswith("1.0.0").all())
        self.assertEqual(self.actions(path), {"clean": "cached"})
        self.install("1.1.0")
        self.assertEqual(self.actions(path), {"clean": "execute"})

    def test_plugins_outside_the_allowlist_are_never_imported(self) -> None:
        path = self.workflow({"mine": {"step": "evil_step", "inputs": {"data": str(self.csv)}}})
        for run in (load_and_validate_workflow, plan_workflow_run, run_workflow):
            with self.subTest(run.__name__), self.assertRaises(ConfigError):
                run(path)
        # The child process runs this one, with the evil package installed next to it.
        self.run_ok(self.workflow({"mine": self.stats_job()}))
        listed = self.cli("plugins", "list")
        self.assertIn({"name": "evil_step", "distribution": "evil", "version": "1.0.0"}, listed["plugins"])
        self.assertIn("evil:evil_step", CliRunner().invoke(cli, ["plugins", "list"]).output)
        self.assertNotIn("evil_steps", sys.modules)

    def test_legacy_pipeline_rejects_step_plugin_loudly(self) -> None:
        from yamelias.cli.runner import run_pipeline

        legacy = self.write(
            "legacy.yml",
            {
                "plugins": {"enabled": ["text_stats"]},
                "preprocessing": {"enabled": False},
                "runtime": {"experiments_dir": str(self.root / "exp")},
            },
        )
        with self.assertRaises(PluginError) as ctx:
            run_pipeline(legacy)
        self.assertEqual(ctx.exception.code, "YAM-PLG-002")
        self.assertIn("only run in a 'jobs:' workflow", ctx.exception.cause)


class StandaloneStepTests(InstalledPluginCase):
    ENABLE = ("--enable-plugin", "text_stats")

    def step(self, *args: str, code: int = 0) -> dict[str, Any]:
        return self.cli("step", "text_stats", *args, code=code)

    def data(self) -> tuple[str, ...]:
        return ("--input", f"data={self.csv}", "--set", "column=content_text")

    def test_describe_and_check_write_nothing(self) -> None:
        described = self.step(*self.ENABLE, "--describe")
        self.assertIn({"option": "bonus", "type": "int", "default": 0}, described["options"])
        self.assertEqual([port["name"] for port in described["inputs"]], ["data"])
        self.assertEqual([port["name"] for port in described["outputs"]], ["stats", "report", "manifest", "settings"])

        out = self.root / "out"
        checked = self.step(*self.ENABLE, *self.data(), "--output-dir", str(out), "--check")
        self.assertEqual((checked["status"], checked["check"]), ("ok", {"rows": 6}))
        self.assertFalse(out.exists())
        self.assertEqual(self.runs(), [])

        # sys.exit(0) inside a plugin check or run must produce a structured YAM-PLG-005 error, never silent exit 0.
        self.assertEqual(
            self.step(*self.ENABLE, *self.data(), "--set", "mode=exit0", "--check", code=1)["error"]["code"],
            "YAM-PLG-005",
        )
        self.assertEqual(
            self.step(*self.ENABLE, *self.data(), "--set", "mode=exit0", "--output-dir", str(self.root / "ex"), code=1)["error"]["code"],
            "YAM-PLG-005",
        )

    def test_runs_alone_and_its_settings_repeat_the_run(self) -> None:
        out = self.root / "out"
        done = self.step(*self.ENABLE, *self.data(), "--set", "bonus=2", "--set", "runtime.random_state=7", "--output-dir", str(out))
        self.assertEqual((done["step"], done["status"]), ("text_stats", "ok"))
        self.assertTrue(Path(done["outputs"]["stats"]).is_file())
        settings = yaml.safe_load((out / "settings.yml").read_text(encoding="utf-8"))
        self.assertEqual((settings["text_stats"]["bonus"], settings["runtime"]["random_state"]), (2, 7))
        manifest = json.loads((out / "job_manifest.json").read_text(encoding="utf-8"))
        self.assertEqual((manifest["step"], manifest["plugins"]), ("text_stats", {"step:text_stats": "1.0.0"}))
        self.assertIn("stats", manifest["artifacts"])

        again = self.step(
            *self.ENABLE, "--input", f"data={self.csv}", "--step-config", str(out / "settings.yml"), "--output-dir", str(self.root / "b")
        )
        self.assertEqual(again["metrics"], done["metrics"])

    def test_refuses_plugins_that_are_not_enabled(self) -> None:
        for flags in ((), ("--enable-plugin", "live_stats"), (*self.ENABLE, "--disable-plugin", "acme:text_stats")):
            for mode in ("--describe", "--check"):
                with self.subTest(flags=flags, mode=mode):
                    error = self.step(*flags, *self.data(), mode, code=1)["error"]
                    self.assertEqual(error["code"], "YAM-PLG-001")
                    self.assertIn("--enable-plugin", error["hint"])
        # Naming the step does not allow it, and a settings file cannot allow it either.
        config = self.write("evil.yml", {"evil_step": {}, "plugins": {"enabled": ["evil_step"]}})
        error = self.cli("step", "evil_step", "--step-config", str(config), "--check", code=1)["error"]
        self.assertEqual(error["code"], "YAM-PLG-001")
        self.assertEqual(self.cli("step", "classification", "--describe", code=1)["error"]["code"], "YAM-CFG-012")

    def test_wrong_flags_are_structured_errors(self) -> None:
        inside = self.root / "inside"
        inside.mkdir()
        shutil.copy(self.csv, inside / "a.csv")
        cases = {
            "YAM-CFG-001": [[*self.data(), "--set", "bonsu=1"]],
            "YAM-CFG-006": [["--input", "data=missing.csv"]],
            "YAM-CFG-012": [
                [],
                ["--input", "data"],
                ["--input", f"dat={self.csv}"],
                [*self.data(), "--input", f"data={self.csv}"],
                [*self.data(), "--set", "runtime.benchmark=true"],
                ["--input", f"data={inside / 'a.csv'}", "--output-dir", str(inside)],
                ["--nope"],
            ],
        }
        for code, calls in cases.items():
            for args in calls:
                with self.subTest(args=args):
                    self.assertEqual(self.step(*self.ENABLE, *args, "--check", code=1)["error"]["code"], code)
        error = self.step(*self.ENABLE, *self.data(), code=1)["error"]
        self.assertEqual((error["code"], error["origin"]), ("YAM-CFG-012", "--output-dir"))
        self.assertEqual(self.runs(), [])


if __name__ == "__main__":
    unittest.main()
