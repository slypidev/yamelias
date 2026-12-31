"""Tests for reusable composite `workflow:` templates: wiring, scoping, cycles, layout and privacy (T2.1)."""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path
from typing import Any

import pandas as pd
import yaml
from click.testing import CliRunner

from yamelias.cli.main import cli
from yamelias.cli.workflow_runner import plan_workflow_run, run_workflow
from yamelias.core.cache import safe_job_dirname, safe_job_relpath
from yamelias.core.errors import ConfigError, StepExecutionError
from yamelias.core.events import summarize_run_events
from yamelias.core.workflow import (
    ValidatedWorkflow,
    load_and_validate_workflow,
    validate_workflow_dict,
)

SECRET = "TOP_SECRET_PATIENT_42"
CLEAN_WITH = {
    "config": {
        "filter_language": False,
        "remove_stopwords": False,
        "fix_contractions": False,
        "prepare_dataset": False,
        "generate_report": True,
    }
}
TRAIN_WITH = {
    "test_size": 0.25,
    "balance_strategy": "none",
    "cv": {"method": "stratified_kfold", "parameters": {"n_splits": 2, "shuffle": True}},
    "search": {"method": "grid", "parameters": {"scoring": "f1_macro"}},
    "vectorizers": {"TfidfVectorizer": {"parameters": {"TfidfVectorizer__max_features": [50]}}},
    "models": {
        "lr": {"name": "Logistic Regression", "class_name": "LogisticRegression", "parameters": {"clf__C": [1.0]}}
    },
}


def ref(job: str, output: str) -> dict[str, str]:
    return {"from": job, "output": output}


def bound(slot: str) -> dict[str, str]:
    return {"from": "workflow", "input": slot}


def write(path: Path, content: dict[str, Any]) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(yaml.safe_dump(content, sort_keys=False), encoding="utf-8")
    return path


def write_csv(path: Path, n_per_class: int = 8) -> Path:
    rows = []
    for i in range(n_per_class):
        rows.append({"content_text": f"Hospital doctors confirmed vaccine record {i} for {SECRET}.", "label": "real"})
        rows.append({"content_text": f"Alien rocket hoax broadcast {i} mentioning {SECRET}.", "label": "fake"})
    pd.DataFrame(rows).to_csv(path, index=False)
    return path


def train_template(train_with: dict[str, Any] | None = None) -> dict[str, Any]:
    """The template of the locked YAML sketch: train a classifier and merge its report."""
    return {
        "inputs": {"data": "dataset", "cleaned_with": {"kind": "settings", "required": False}},
        "outputs": {"best_model": ref("train", "best_model"), "report": ref("merge", "report")},
        "jobs": {
            "train": {
                "step": "classification",
                "inputs": {"data": bound("data"), "cleaned_with": bound("cleaned_with")},
                "with": train_with or {},
            },
            "merge": {"step": "merge_reports", "inputs": {"reports": [ref("train", "report")]}},
        },
    }


def clean_job(csv_path: str | Path = "a.csv", **extra: Any) -> dict[str, Any]:
    return {"step": "preprocessing", "inputs": {"files": [str(csv_path)]}, "with": CLEAN_WITH, **extra}


class CompositeTestCase(unittest.TestCase):
    def setUp(self) -> None:
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name).resolve()

    def write_root(self, jobs: dict[str, Any], **extra: Any) -> Path:
        return write(self.root / "root.yml", {"name": "demo", "jobs": jobs, **extra})

    def load(self, jobs: dict[str, Any], **extra: Any) -> ValidatedWorkflow:
        return load_and_validate_workflow(self.write_root(jobs, **extra))

    def assert_rejected(self, jobs: dict[str, Any], *words: str, code: str = "YAM-CFG-015", **extra: Any) -> None:
        with self.assertRaises(ConfigError) as ctx:
            self.load(jobs, **extra)
        self.assertEqual(ctx.exception.code, code, ctx.exception)
        text = f"{ctx.exception.origin} {ctx.exception.cause} {ctx.exception.hint}"
        for word in words:
            self.assertIn(word, text)


class CompositeValidationTests(CompositeTestCase):
    def setUp(self) -> None:
        super().setUp()
        self.template = write(self.root / "workflows" / "train.yml", train_template())

    def bench(self, **extra: Any) -> dict[str, Any]:
        return {
            "workflow": "workflows/train.yml",
            "inputs": {"data": ref("clean", "corpus"), "cleaned_with": ref("clean", "settings")},
            **extra,
        }

    def test_expands_and_wires_scoped_jobs_and_reports_groups_as_json(self) -> None:
        path = self.write_root(
            {
                # Declared before the composite: references do not depend on the order in the file.
                "final": {
                    "step": "merge_reports",
                    "inputs": {"reports": [ref("clean", "report"), ref("bench", "report")]},
                },
                "clean": clean_job(),
                "bench": self.bench(),
                "after": {"step": "wordclouds", "inputs": {"data": "b.csv"}, "needs": ["bench"]},
            },
            storage_roots={"models": {"path": str(self.root / "saved")}},
            save={"model": {**ref("bench", "best_model"), "to": "models"}},
        )
        wf = load_and_validate_workflow(path)
        self.assertEqual(set(wf.jobs), {"final", "clean", "bench/train", "bench/merge", "after"})
        self.assertEqual(
            wf.jobs["bench/train"].inputs,
            {"data": ref("clean", "corpus"), "cleaned_with": ref("clean", "settings")},
        )
        self.assertEqual(wf.dependencies["bench/train"], ("clean",))
        self.assertEqual(wf.dependencies["bench/merge"], ("bench/train",))
        self.assertEqual(wf.dependencies["final"], ("bench/merge", "clean"))
        self.assertEqual(wf.dependencies["after"], ("bench/merge", "bench/train"))
        self.assertEqual(wf.save_rules["model"].from_job, "bench/train")

        res = CliRunner().invoke(cli, ["validate", str(path), "--json"])
        self.assertEqual(res.exit_code, 0, res.output)
        payload = json.loads(res.stdout)
        self.assertEqual(payload["composite_groups"], {"bench": ["bench/train", "bench/merge"]})
        self.assertEqual(
            payload["composite_outputs"],
            {"bench": {"best_model": ref("bench/train", "best_model"), "report": ref("bench/merge", "report")}},
        )

    def test_two_level_nesting_with_scalar_and_list_inputs(self) -> None:
        # Paths are relative to the file that uses them, not to the root workflow.
        write(self.root / "workflows" / "leaf" / "train.yml", train_template())
        write(
            self.root / "workflows" / "mid.yml",
            {
                "inputs": {"files": "file_list", "extra": "html_report_list", "one": "html_report"},
                "outputs": {"model": ref("inner", "best_model"), "report": ref("all", "report")},
                "jobs": {
                    "prep": {"step": "preprocessing", "inputs": {"files": bound("files")}},
                    "inner": {"workflow": "leaf/train.yml", "inputs": {"data": ref("prep", "corpus")}},
                    "all": {
                        "step": "merge_reports",
                        "inputs": {"reports": [bound("one"), bound("extra"), ref("inner", "report")]},
                    },
                    "single": {"step": "merge_reports", "inputs": {"reports": bound("one")}},
                },
            },
        )
        wf = self.load(
            {
                "clean": clean_job(),
                "other": clean_job(),
                "outer": {
                    "workflow": "workflows/mid.yml",
                    "inputs": {
                        "files": ["x.csv", {"path": "y.csv", "private": True}],
                        "extra": [ref("clean", "report"), ref("other", "report")],
                        "one": ref("clean", "report"),
                    },
                },
            }
        )
        self.assertEqual(wf.jobs["outer/prep"].inputs["files"], ["x.csv", {"path": "y.csv", "private": True}])
        self.assertTrue(wf.jobs["outer/prep"].private)
        self.assertEqual(
            wf.jobs["outer/all"].inputs["reports"],
            [ref("clean", "report"), ref("clean", "report"), ref("other", "report"), ref("outer/inner/merge", "report")],
        )
        self.assertEqual(wf.jobs["outer/single"].inputs["reports"], [ref("clean", "report")])
        # An optional input that nobody passes leaves the slot of the step empty.
        self.assertNotIn("cleaned_with", wf.jobs["outer/inner/train"].inputs)
        self.assertEqual(wf.composite_groups["outer/inner"], ("outer/inner/train", "outer/inner/merge"))
        self.assertEqual(len(wf.composite_groups["outer"]), 5)
        self.assertEqual(wf.composite_outputs["outer"]["model"], ref("outer/inner/train", "best_model"))

    def test_the_same_template_can_be_used_twice(self) -> None:
        wf = self.load({"clean": clean_job(), "one": self.bench(), "two": self.bench()})
        self.assertEqual(set(wf.composite_groups), {"one", "two"})
        self.assertEqual(wf.dependencies["two/merge"], ("two/train",))

    def test_parent_settings_reach_children_and_explicit_child_settings_win(self) -> None:
        template = train_template()
        template["jobs"]["train"].update({"runs_on": "local", "retries": 0})
        template["jobs"]["merge"]["private"] = False
        write(self.template, template)
        parent = {
            "needs": "setup",
            "private": True,
            "runs_on": "desktop",
            "retries": 2,
            "timeout_minutes": 5,
            "continue_on_error": True,
            "redact_samples": True,
        }
        wf = self.load({"setup": clean_job(), "clean": clean_job(), "bench": self.bench(**parent)})
        train, merge = wf.jobs["bench/train"], wf.jobs["bench/merge"]
        self.assertEqual((train.runs_on, train.retries), ("local", 0))
        self.assertEqual((merge.runs_on, merge.retries), ("desktop", 2))
        for job in (train, merge):
            self.assertEqual(job.timeout_minutes, 5)
            self.assertTrue(job.continue_on_error)
            self.assertTrue(job.private, "A child must never remove the privacy mark of its parent.")
        self.assertTrue(train.redact_samples)
        # Only the first jobs of the template wait for the parent's needs.
        self.assertEqual(wf.dependencies["bench/train"], ("clean", "setup"))
        self.assertEqual(wf.dependencies["bench/merge"], ("bench/train",))

    def test_nested_needs_wait_for_every_job_of_a_composite(self) -> None:
        write(
            self.root / "workflows" / "mid.yml",
            {
                "inputs": {"data": "dataset"},
                "jobs": {
                    "first": {"workflow": "train.yml", "inputs": {"data": bound("data")}},
                    "second": {"workflow": "train.yml", "inputs": {"data": bound("data")}, "needs": ["first"]},
                },
            },
        )
        wf = self.load(
            {
                "setup": clean_job(),
                "outer": {"workflow": "workflows/mid.yml", "inputs": {"data": "a.csv"}, "needs": ["setup"]},
            }
        )
        self.assertEqual(wf.dependencies["outer/first/train"], ("setup",))
        self.assertEqual(wf.dependencies["outer/second/train"], ("outer/first/merge", "outer/first/train"))

    def test_matrix_inside_a_template_wires_into_lists(self) -> None:
        template = train_template()
        template["jobs"]["train"]["matrix"] = {"test_size": [0.2, 0.3]}
        template["outputs"] = {"reports": ref("train", "report"), "one": ref("train[test_size=0.2]", "report")}
        write(self.template, template)
        wf = self.load(
            {
                "clean": clean_job(),
                "bench": self.bench(),
                "final": {"step": "merge_reports", "inputs": {"reports": [ref("bench", "reports")]}},
                "short": {"step": "merge_reports", "inputs": {"reports": [ref("bench", "one")]}},
            }
        )
        cells = ("bench/train[test_size=0.2]", "bench/train[test_size=0.3]")
        self.assertEqual(wf.matrix_groups["bench/train"], cells)
        self.assertEqual(wf.dependencies["final"], cells)
        self.assertEqual(wf.dependencies["short"], cells[:1])

    def test_matrix_cells_differing_only_by_case_are_rejected(self) -> None:
        self.assert_rejected(
            {"train": {"step": "classification", "inputs": {"data": "a.csv"}, "matrix": {"title_column": ["abc", "ABC"]}}},
            "differing only by case",
        )
        template = train_template()
        template["jobs"]["train"]["matrix"] = {"title_column": ["abc", "ABC"]}
        write(self.template, template)
        self.assert_rejected({"clean": clean_job(), "bench": self.bench()}, "differing only by case")

    def test_recursive_templates_are_rejected_naming_the_cycle(self) -> None:
        write(self.root / "a.yml", {"jobs": {"b": {"workflow": "sub/b.yml"}}})
        write(self.root / "sub" / "b.yml", {"jobs": {"a": {"workflow": "../a.yml"}}})
        self.assert_rejected({"x": {"workflow": "a.yml"}}, "a.yml -> ", "b.yml -> ", "cycle")
        write(self.root / "self.yml", {"jobs": {"again": {"workflow": "./self.yml"}}})
        self.assert_rejected({"x": {"workflow": "self.yml"}}, "self.yml -> ", "cycle")
        self.assert_rejected({"x": {"workflow": "root.yml"}}, "root.yml -> ", "cycle")

    def test_dependency_cycles_through_a_composite_are_rejected(self) -> None:
        self.assert_rejected({"clean": clean_job(needs=["bench"]), "bench": self.bench()}, "cycle")
        self.assert_rejected({"clean": clean_job(), "bench": self.bench(needs=["bench"])}, "cycle")

    def test_missing_template_file(self) -> None:
        self.assert_rejected({"x": {"workflow": "nope.yml"}}, "jobs.x.workflow", "nope.yml", code="YAM-CFG-004")
        self.assert_rejected({"x": {"workflow": "workflows"}}, "jobs.x.workflow", code="YAM-CFG-004")

    def test_wrong_template_inputs(self) -> None:
        clean = clean_job()
        data = ref("clean", "corpus")

        def bench(**inputs: Any) -> dict[str, Any]:
            return {"clean": clean, "bench": {"workflow": "workflows/train.yml", "inputs": inputs}}

        self.assert_rejected(bench(data=data, dta=data), "dta", "cleaned_with, data")
        self.assert_rejected(bench(cleaned_with=ref("clean", "settings")), "missing required input 'data'")
        self.assert_rejected(bench(data=ref("clean", "report")), "jobs.bench.inputs.data", "html_report")
        self.assert_rejected(bench(data=[data]), "jobs.bench.inputs.data", "not a list")
        self.assert_rejected(bench(data=ref("clean", "nope")), "nope", "corpus")
        self.assert_rejected(bench(data=ref("ghost", "corpus")), "ghost", "bench, clean")

    def test_check_files_covers_template_inputs(self) -> None:
        path = self.write_root({"bench": {"workflow": "workflows/train.yml", "inputs": {"data": "missing.csv"}}})
        load_and_validate_workflow(path)
        with self.assertRaises(ConfigError) as ctx:
            load_and_validate_workflow(path, check_files=True)
        self.assertEqual(ctx.exception.code, "YAM-CFG-006")

    def test_wrong_references_to_template_outputs(self) -> None:
        def final(source: dict[str, str]) -> dict[str, Any]:
            return {
                "clean": clean_job(),
                "bench": self.bench(),
                "final": {"step": "merge_reports", "inputs": {"reports": [source]}},
            }

        self.assert_rejected(final(ref("bench", "nope")), "nope", "best_model, report")
        self.assert_rejected(final(ref("bench", "best_model")), "'model'")
        # The jobs inside a template are private to it: only its declared outputs can be used.
        self.assert_rejected(final(ref("bench/train", "report")), "bench/train", "outputs:")
        self.assert_rejected(
            {"clean": clean_job(), "bench": self.bench()},
            "save.m",
            "nope",
            storage_roots={"disk": {"path": "saved"}},
            save={"m": {**ref("bench", "nope"), "to": "disk"}},
        )

    def test_wrong_declarations_inside_a_template(self) -> None:
        jobs = {"clean": clean_job(), "bench": self.bench()}
        for change, word in (
            ({"save": {"m": {**ref("train", "report"), "to": "disk"}}}, "save"),
            ({"runtime": {"random_state": 1}}, "runtime"),
            ({"rag": {"enabled": True}}, "rag"),
            ({"inputs": {"data": "datset", "cleaned_with": "settings"}}, "datset"),
            ({"inputs": {"data": "html_report", "cleaned_with": "settings"}}, "html_report"),
            ({"jobs": {"train": {"step": "classification", "inputs": {"data": bound("dta")}}}}, "'dta' is not declared"),
            ({"outputs": {"m": ref("ghost", "report")}}, "ghost"),
            ({"outputs": {"m": ref("train", "nope")}}, "nope"),
        ):
            with self.subTest(change=change):
                write(self.template, {**train_template(), **change})
                self.assert_rejected(jobs, word)

    def test_workflow_input_in_a_root_workflow(self) -> None:
        for inputs in ({"files": bound("files")}, {"files": [bound("files")]}):
            self.assert_rejected({"clean": {"step": "preprocessing", "inputs": inputs}}, "inputs:", "files")

    def test_wrong_workflow_jobs(self) -> None:
        clean = clean_job()
        self.assert_rejected(
            {"clean": clean, "bench": self.bench(step="classification")}, "both 'step' and 'workflow'", code="YAM-CFG-001"
        )
        self.assert_rejected({"bench": {"needs": []}}, "'step' or 'workflow'", code="YAM-CFG-001")
        self.assert_rejected({"clean": clean, "bench": self.bench(**{"with": {"test_size": 0.3}})}, "`inputs:`")
        self.assert_rejected({"clean": clean, "bench": self.bench(matrix={"test_size": [0.2]})}, "matrix")
        for bad in ("a/b", "..", "a..b"):
            self.assert_rejected({bad: clean}, "Invalid job id", code="YAM-CFG-001")

    def test_a_template_validates_alone_but_does_not_run_alone(self) -> None:
        res = CliRunner().invoke(cli, ["validate", str(self.template), "--json"])
        self.assertEqual(res.exit_code, 0, res.output)
        self.assertEqual(json.loads(res.stdout)["inputs"]["data"], {"kind": "dataset", "required": True})
        for start in (run_workflow, plan_workflow_run):
            with self.assertRaises(ConfigError) as ctx:
                start(self.template)
            self.assertEqual(ctx.exception.code, "YAM-CFG-015")
            self.assertIn("data", ctx.exception.cause)

    def test_absolute_template_path_without_a_source_file(self) -> None:
        wf = validate_workflow_dict({"jobs": {"b": {"workflow": str(self.template), "inputs": {"data": "a.csv"}}}})
        self.assertEqual(list(wf.jobs), ["b/train", "b/merge"])


class JobFolderTests(unittest.TestCase):
    def test_scoped_ids_become_nested_folders(self) -> None:
        self.assertEqual(safe_job_relpath("train"), Path("train"))
        self.assertEqual(safe_job_relpath("outer/inner/leaf"), Path("outer", "inner", "leaf"))
        # A slash inside a matrix value is not a scope.
        cell = "train[base_model=Qwen/../Qwen2.5]"
        self.assertEqual(safe_job_relpath(cell), Path(safe_job_dirname(cell)))
        self.assertEqual(safe_job_relpath(f"bench/{cell}"), Path("bench", safe_job_dirname(cell)))

    def test_unsafe_segments_are_rejected(self) -> None:
        for bad in ("", "/a", "a/", "a//b", "../a", "a/..", "a/./b", "a/[k=v]"):
            with self.subTest(job_id=bad), self.assertRaises(ConfigError):
                safe_job_relpath(bad)


class CompositeExecutionTests(CompositeTestCase):
    def setUp(self) -> None:
        super().setUp()
        self.csv = write_csv(self.root / "posts.csv")
        self.experiments = self.root / "experiments"
        self.runtime = {"experiments_dir": str(self.experiments), "n_jobs": 1, "device": "cpu"}

    def test_run_layout_check_cache_and_resume_with_two_levels(self) -> None:
        leaf = write(self.root / "workflows" / "leaf" / "train.yml", train_template(TRAIN_WITH))
        write(
            self.root / "workflows" / "mid.yml",
            {
                "inputs": {"data": "dataset", "cleaned_with": "settings", "base": "html_report"},
                "outputs": {"best_model": ref("fit", "best_model"), "report": ref("merge", "report")},
                "jobs": {
                    "fit": {
                        "workflow": "leaf/train.yml",
                        "inputs": {"data": bound("data"), "cleaned_with": bound("cleaned_with")},
                    },
                    "merge": {
                        "step": "merge_reports",
                        "inputs": {"reports": [bound("base"), ref("fit", "report")]},
                    },
                },
            },
        )
        path = self.write_root(
            {
                "clean": clean_job(self.csv),
                "bench": {
                    "workflow": "workflows/mid.yml",
                    "inputs": {
                        "data": ref("clean", "corpus"),
                        "cleaned_with": ref("clean", "settings"),
                        "base": ref("clean", "report"),
                    },
                },
                # A single value is enough for a list input.
                "final": {"step": "merge_reports", "inputs": {"reports": ref("bench", "report")}},
            },
            runtime=self.runtime,
            storage_roots={"disk": {"path": str(self.root / "saved")}},
            save={"model": {**ref("bench", "best_model"), "to": "disk"}},
        )
        order = ["clean", "bench/fit/train", "bench/fit/merge", "bench/merge", "final"]
        runner = CliRunner()

        check = runner.invoke(cli, ["run", str(path), "--check", "--json"])
        self.assertEqual(check.exit_code, 0, check.output)
        plan = json.loads(check.stdout)
        self.assertEqual([j["job_id"] for j in plan["jobs"]], order)
        self.assertEqual({j["action"] for j in plan["jobs"]}, {"execute"})
        self.assertEqual(plan["composite_groups"]["bench"], order[1:4])
        self.assertFalse(self.experiments.exists())

        done = runner.invoke(cli, ["run", str(path), "--json"])
        self.assertEqual(done.exit_code, 0, done.output)
        first = json.loads(done.stdout)
        run_dir = Path(first["run_dir"])
        for job_id in order:
            self.assertTrue((run_dir / "jobs" / job_id / "job_manifest.json").is_file(), job_id)
            self.assertEqual(first["jobs"][job_id]["status"], "ok")
        self.assertEqual({p.name for p in (run_dir / "jobs").iterdir()}, {"clean", "bench", "final"})
        self.assertEqual(set(pd.read_csv(run_dir / "leaderboard.csv")["job_id"]), {"bench/fit/train"})
        self.assertTrue(Path(first["saved"]["model"]["destination"]).is_file())
        self.assertEqual(first["saved"]["model"]["from"], "bench/fit/train")
        manifest = json.loads((run_dir / "manifest.json").read_text(encoding="utf-8"))
        self.assertEqual(manifest["composite_groups"]["bench/fit"], order[1:3])

        events = [json.loads(line) for line in (run_dir / "events.jsonl").read_text(encoding="utf-8").splitlines()]
        arrivals = {(e["data"]["from_job"], e["job_id"]) for e in events if e["event"] == "arrived_local"}
        self.assertIn(("clean", "bench/fit/train"), arrivals)
        self.assertIn(("bench/fit/merge", "bench/merge"), arrivals)
        self.assertIn(("bench/merge", "final"), arrivals)

        # Every job of the second run comes from the cache, into its own nested folder.
        self.assertEqual({j["action"] for j in plan_workflow_run(path)["jobs"]}, {"cached"})
        second = run_workflow(path)
        self.assertEqual({s["status"] for s in second["jobs"].values()}, {"cached"})
        model = Path(second["jobs"]["bench/fit/train"]["outputs"]["best_model"])
        self.assertTrue(model.is_relative_to(Path(second["run_dir"]) / "jobs" / "bench" / "fit" / "train"))
        self.assertTrue(model.is_file())

        # Editing the innermost template invalidates its jobs and what follows, not what comes before.
        changed = json.loads(json.dumps(TRAIN_WITH))
        changed["models"]["lr"]["parameters"]["clf__C"] = [0.5]
        write(leaf, train_template(changed))
        plan = plan_workflow_run(path, resume_run_id=first["run_id"])
        self.assertEqual({j["job_id"]: j["action"] for j in plan["jobs"]}, dict.fromkeys(order, "invalidated") | {"clean": "cached"})
        resumed = run_workflow(path, resume_run_id=first["run_id"])
        self.assertEqual(resumed["run_dir"], str(run_dir))
        states = {k: v["status"] for k, v in summarize_run_events(run_dir)["jobs"].items()}
        self.assertEqual(states, dict.fromkeys(order, "ok") | {"clean": "cached"})

    def _private_workflow(self, output: str, *, redact: bool) -> Path:
        template = train_template(TRAIN_WITH)
        template["inputs"] = {"files": "file_list"}
        template["jobs"]["clean"] = {"step": "preprocessing", "inputs": {"files": bound("files")}, "with": CLEAN_WITH}
        template["jobs"]["train"]["inputs"] = {"data": ref("clean", "corpus")}
        template["jobs"]["merge"]["inputs"]["reports"].append(ref("clean", "report"))
        write(self.root / "private.yml", template)
        return self.write_root(
            {
                "bench": {
                    "workflow": "private.yml",
                    "redact_samples": redact,
                    "inputs": {"files": [{"path": str(self.csv), "private": True}]},
                }
            },
            runtime=self.runtime,
            storage_roots={"public": {"path": str(self.root / "public"), "allow_private": False}},
            save={"out": {**ref("bench", output), "to": "public"}},
        )

    def test_private_data_stays_tainted_through_a_composite(self) -> None:
        public = self.root / "public"
        for output, redact in (("report", False), ("best_model", True)):
            with self.subTest(output=output, redact=redact):
                with self.assertRaises(StepExecutionError) as ctx:
                    run_workflow(self._private_workflow(output, redact=redact))
                self.assertEqual(ctx.exception.code, "YAM-SEC-001")
                self.assertFalse(public.exists())

        result = run_workflow(self._private_workflow("report", redact=True))
        self.assertEqual(result["run_status"], "ok")
        self.assertTrue(all(state["tainted"] for state in result["jobs"].values()))
        self.assertTrue(result["saved"]["out"]["redacted"])
        saved = Path(result["saved"]["out"]["destination"]).read_text(encoding="utf-8")
        self.assertNotIn(SECRET.lower(), saved.lower())


if __name__ == "__main__":
    unittest.main()
