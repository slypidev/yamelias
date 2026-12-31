"""Tests for the workflow editor: YAML that keeps its comments, layout, conflicts, catalog and HTTP API (T6.1)."""

from __future__ import annotations

import copy
import datetime
import http.client
import json
import os
import random
import tempfile
import time
import unittest
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from pathlib import Path
from typing import Any
from unittest import mock

import yaml

from tests.unit.test_web_monitor import EVIL, TOKEN, MonitorCase, Reply
from yamelias.core import workflow_editor as editor
from yamelias.core.errors import ConfigError, DataError
from yamelias.core.registry import BUILTIN_STEPS
from yamelias.core.workflow import load_and_validate_workflow

TEMPLATE = """\
inputs:
  corpus: dataset
outputs:
  report: {from: train, output: report}
jobs:
  train:
    step: classification
    inputs:
      data: {from: workflow, input: corpus}
"""

FLOW = """\
# Owner: the data team
name: demo   # shown in the web

x-train: &train   # shared settings
  epochs: 3
  learning_rate: 2.0e-5
  preset: null

# ---- Settings ----
runtime:
  random_state: 7      # do not change
  experiments_dir: "exp"

storage_roots:
  disk: {path: ./saved, allow_private: true}

# ---- Jobs ----
jobs:
  # Clean the raw file first
  clean:
    step: preprocessing
    inputs:
      files:
        - raw.csv   # the old export
        - {path: "private.csv", private: true}

  # A classic baseline
  baseline:
    step: classification
    inputs: { data: {from: clean, output: corpus} }   # odd spacing
    matrix:
      test_size: [0.2, 0.3]
    retries: 1   # flaky disk

  # Fine-tuning
  tune:
    step: llm
    needs: [baseline]
    inputs:
      data: {from: clean, output: corpus}
    with:
      <<: *train
      batch_size: 4   # fits in 8 GB
    # keep this one last

  bench:
    workflow: bench.yml
    inputs:
      corpus: {from: clean, output: corpus}

  all:
    step: merge_reports
    inputs:
      reports:
        - {from: baseline, output: report}
        - {from: tune, output: report}
        - {from: bench, output: report}

# ---- Results ----
save:
  final: {from: all, output: report, to: disk}   # for the meeting
# the end
"""


def node(graph: dict[str, Any], job_id: str) -> dict[str, Any]:
    return next(item for item in graph["nodes"] if item["id"] == job_id)


def comments(text: str) -> list[str]:
    return [line[line.index("#") :] for line in text.splitlines() if "#" in line]


class EditorCase(unittest.TestCase):
    def setUp(self) -> None:
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name).resolve()
        (self.root / "bench.yml").write_text(TEMPLATE, encoding="utf-8")
        self.path = self.root / "flow.yml"
        self.write(FLOW)

    def write(self, text: str) -> None:
        self.path.write_bytes(text.encode("utf-8"))

    def graph(self) -> dict[str, Any]:
        document = editor.load_editor_document(self.path)
        self.assertEqual(document["errors"], [])
        return document["graph"]

    def assert_lines(self, before: str, after: str, *, removed: list[str], added: list[str]) -> None:
        """Check exactly which lines changed."""
        old, new = before.splitlines(), after.splitlines()
        rest = list(new)
        gone = [line for line in old if not (line in rest and rest.remove(line) is None)]
        self.assertEqual((gone, sorted(rest)), (removed, sorted(added)), after)


class ReadTests(EditorCase):
    def test_document_shows_the_authored_jobs(self) -> None:
        document = editor.load_editor_document(self.path)
        self.assertTrue(document["valid"])
        self.assertEqual(document["yaml_text"], FLOW)
        self.assertEqual(document["revision"], editor.compute_yaml_revision(FLOW.encode()))
        self.assertEqual(document["layout"], {"schema_version": "1.0", "nodes": {}, "viewport": None})
        graph = document["graph"]
        self.assertEqual([item["id"] for item in graph["nodes"]], ["clean", "baseline", "tune", "bench", "all"])
        self.assertEqual(graph["runtime"], {"random_state": 7})
        bench = node(graph, "bench")
        self.assertEqual((bench["kind"], bench["step"], bench["workflow"]), ("workflow", None, "bench.yml"))
        summary = bench["composite_summary"]
        self.assertEqual(summary["inputs"], [{"name": "corpus", "kind": "dataset", "required": True}])
        self.assertEqual(summary["outputs"], [{"name": "report", "kind": "html_report", "from": "train", "output": "report"}])
        self.assertEqual(summary["jobs"], [{"id": "train", "step": "classification", "workflow": None}])
        tune = node(graph, "tune")
        self.assertEqual(tune["with_config"], {"epochs": 3, "learning_rate": 2e-5, "preset": None, "batch_size": 4})
        self.assertIsNone(tune["composite_summary"])
        self.assertIn({"name": "data", "kind": "dataset", "required": True}, tune["ports"]["inputs"])

    def test_edges_cover_data_lists_and_needs(self) -> None:
        edges = {edge["id"]: edge for edge in self.graph()["edges"]}
        self.assertEqual(len(edges), 7)
        self.assertEqual(
            edges["data:bench.report->all.reports"],
            {
                "id": "data:bench.report->all.reports",
                "source": "bench",
                "source_ref": "bench",
                "source_output": "report",
                "target": "all",
                "target_input": "reports",
                "kind": "data",
                "port_kind": "html_report",
            },
        )
        self.assertEqual(edges["order:baseline->tune"]["kind"], "order")

    def test_an_invalid_workflow_still_returns_its_text(self) -> None:
        for text, has_graph in (
            (FLOW.replace("output: corpus} }", "output: nope} }"), True),
            (FLOW.replace("retries: 1", "retrys: 1"), False),
            ("jobs: [", False),
            ("jobs: {a: {step: llm, with: {d: 2020-13-45}}}", False),
        ):
            with self.subTest(text=text[-40:]):
                self.write(text)
                document = editor.load_editor_document(self.path)
                self.assertFalse(document["valid"])
                self.assertTrue(document["errors"][0]["code"].startswith("YAM-CFG"))
                self.assertEqual(document["yaml_text"], text)
                self.assertEqual(document["graph"] is not None, has_graph)

    def test_legacy_pipelines_are_refused(self) -> None:
        self.write("preprocessing: {datasets: []}\n")
        with self.assertRaisesRegex(ConfigError, "only supports workflows with a top-level `jobs:`"):
            editor.load_editor_document(self.path)

    def test_alias_bombs_are_refused(self) -> None:
        lines = ["x-0: &a0 [1, 1, 1, 1, 1, 1, 1, 1, 1, 1]"]
        lines += [f"x-{i}: &a{i} [{', '.join([f'*a{i - 1}'] * 10)}]" for i in range(1, 9)]
        for text in ("\n".join([*lines, "jobs: {}"]), "jobs: &a {b: *a}"):
            self.write(text)
            self.assertIn("too many", editor.load_editor_document(self.path)["errors"][0]["cause"])

    def test_merge_bombs_are_refused_at_once(self) -> None:
        lines = ["x-0: &a0 {a: 1, b: 2}"]
        lines += [f"x-{i}: &a{i} {{<<: [{', '.join([f'*a{i - 1}'] * 8)}]}}" for i in range(1, 13)]
        self.write("\n".join([*lines, "jobs: {}"]))
        start = time.perf_counter()
        error = editor.load_editor_document(self.path)["errors"][0]
        self.assertLess(time.perf_counter() - start, 1)
        self.assertEqual(error["code"], "YAM-CFG-005")
        self.assertIn("too many", error["cause"])


class RoundTripTests(EditorCase):
    def test_the_same_graph_changes_no_byte(self) -> None:
        for text in (FLOW, FLOW.replace("\n", "\r\n"), "\ufeff" + FLOW, FLOW.rstrip("\n")):
            self.write(text)
            # A browser writes 1.0 as 1.
            graph = json.loads(json.dumps(self.graph()).replace(".0,", ","))
            self.assertEqual(editor.apply_graph_to_yaml(text, graph), text)

    def test_edits_keep_every_other_line(self) -> None:
        graph = self.graph()
        node(graph, "tune")["with_config"].update({"batch_size": 2, "epochs": 5, "learning_rate": 3e-5})
        node(graph, "clean")["retries"] = 2
        graph["nodes"].append({"id": "words", "kind": "step", "step": "wordclouds"})
        graph["edges"].append(
            {"source": "clean", "source_output": "corpus", "target": "words", "target_input": "data", "kind": "data"}
        )
        graph["edges"].append({"source": "tune", "target": "words", "kind": "order"})
        revision = editor.compute_yaml_revision(FLOW.encode())
        saved = editor.save_editor_workflow(self.path, base_revision=revision, graph=graph)
        text = self.path.read_bytes().decode()
        self.assertEqual(saved["yaml_text"], text)
        self.assertNotEqual(saved["revision"], revision)
        self.assertEqual(saved["revision"], editor.compute_yaml_revision(text.encode()))
        self.assert_lines(
            FLOW,
            text,
            removed=["      batch_size: 4   # fits in 8 GB"],
            added=[
                "    retries: 2",
                "      batch_size: 2   # fits in 8 GB",
                "      epochs: 5",
                "      learning_rate: 3.0e-05",
                "",
                "  words:",
                "    step: wordclouds",
                "    inputs:",
                "      data: {from: clean, output: corpus}",
                "    needs: [tune]",
            ],
        )
        self.assertEqual(comments(text), comments(FLOW))
        self.assertLess(text.index("epochs: 5"), text.index("# keep this one last"))
        self.assertLess(text.index("needs: [tune]"), text.index("# ---- Results"))
        wf = load_and_validate_workflow(self.path)
        self.assertEqual(wf.jobs["tune"].with_config["learning_rate"], 3e-5)
        self.assertEqual(wf.dependencies["words"], ("clean", "tune"))

    def test_double_round_trip(self) -> None:
        graph = self.graph()
        node(graph, "baseline")["matrix"] = {"test_size": [0.2, 0.3, 0.4]}
        first = editor.apply_graph_to_yaml(FLOW, graph)
        self.write(first)
        before = load_and_validate_workflow(self.path)
        again = self.graph()
        self.assertEqual(node(again, "baseline")["matrix"], node(graph, "baseline")["matrix"])
        second = editor.apply_graph_to_yaml(first, again)
        self.assertEqual(second, first)
        self.assertEqual(comments(second), comments(FLOW))
        self.write(second)
        self.assertEqual(load_and_validate_workflow(self.path).config, before.config)
        # And back to the first values.
        node(again, "baseline")["matrix"] = {"test_size": [0.2, 0.3]}
        self.assertEqual(editor.apply_graph_to_yaml(second, again), FLOW)

    def test_removing_a_job_keeps_the_comments_of_the_others(self) -> None:
        graph = self.graph()
        graph["nodes"] = [item for item in graph["nodes"] if item["id"] != "baseline"]
        graph["edges"] = [edge for edge in graph["edges"] if edge["source"] != "baseline"]
        text = editor.apply_graph_to_yaml(FLOW, graph)
        self.write(text)
        wf = load_and_validate_workflow(self.path)
        self.assertNotIn("baseline", wf.config.jobs)
        self.assertEqual(wf.config.jobs["tune"].needs, [])
        self.assertEqual(len(wf.config.jobs["all"].inputs["reports"]), 2)
        self.assertEqual(set(comments(FLOW)) - set(comments(text)), {"# odd spacing", "# flaky disk"})

    def test_a_wire_can_be_changed_in_the_edges_or_in_the_node(self) -> None:
        graph = self.graph()
        graph["edges"] = [edge for edge in graph["edges"] if edge["id"] != "data:tune.report->all.reports"]
        by_edges = editor.apply_graph_to_yaml(FLOW, graph)
        graph = self.graph()
        del node(graph, "all")["inputs"]["reports"][1]
        self.assertEqual(editor.apply_graph_to_yaml(FLOW, graph), by_edges)
        self.assert_lines(FLOW, by_edges, removed=["        - {from: tune, output: report}"], added=[])

    def test_sections(self) -> None:
        graph = self.graph()
        graph["name"] = "renamed"
        graph["runtime"]["n_jobs"] = 2
        graph["save"]["cells"] = {"from": "tune", "output": "report", "to": "disk"}
        graph["storage_roots"]["disk"]["path"] = "./other"
        text = editor.apply_graph_to_yaml(FLOW, graph)
        self.assertIn("name: renamed   # shown in the web\n", text)
        self.assertIn('  experiments_dir: "exp"\n  n_jobs: 2\n\nstorage_roots:', text)
        self.assertIn("  disk: {path: ./other, allow_private: true}\n", text)
        self.assertIn("# for the meeting\n  cells: {from: tune, output: report, to: disk}\n# the end\n", text)
        graph["save"] = {}
        self.assertNotIn("save", yaml.safe_load(editor.apply_graph_to_yaml(FLOW, graph)))
        graph["runtime"]["experiments_dir"] = "elsewhere"
        with self.assertRaisesRegex(ConfigError, "folder of the runs"):
            editor.apply_graph_to_yaml(FLOW, graph)

    def test_changing_a_shared_value_does_not_change_the_others(self) -> None:
        for shared, other in (
            ("&w\n      epochs: 3  # why\n", "*w  # same"),
            ("&w {epochs: 3}\n", "{<<: *w, batch_size: 2}"),
        ):
            text = f"jobs:\n  a:\n    step: llm\n    with: {shared}  b:\n    step: llm\n    with: {other}\n"
            doc = yaml.safe_load(text)
            for changed, kept in (("a", "b"), ("b", "a")):
                with self.subTest(other=other, changed=changed):
                    nodes = [{"id": name} for name in doc["jobs"]]
                    settings = {**doc["jobs"][changed]["with"], "epochs": 9}
                    nodes["ab".index(changed)]["with_config"] = settings
                    after = yaml.safe_load(editor.apply_graph_to_yaml(text, {"nodes": nodes}))
                    self.assertEqual(after["jobs"][changed]["with"], settings)
                    self.assertEqual(after["jobs"][kept], doc["jobs"][kept])

    def test_new_values_are_read_as_they_were_written(self) -> None:
        values = ["yes", "no", "on", "~", "null", "1e-3", "010", "1:30", "2020-01-01", "a: b", "# x", " x", "*x", "", "=", "<<"]
        values += ["two\nlines\n", "two\n  lines", "tab\there\n", "\u00e1\u4e2d\U0001f600", "a\u2028b", "x" * 300]
        values += [None, True, 1, 1.5, 2e-5, 1e20, [], {}, [[1, "yes"], {"a": [{"b": None}]}], {"no": 1, "1": "x"}]
        text = "jobs:\n  a:\n    step: llm\n    with:  # settings\n      v: 0  # old\n      last: 1\n"
        for flow in (False, True):
            source = text if not flow else "jobs: {a: {step: llm, with: {v: 0, last: 1}}}\n"
            for value in values:
                with self.subTest(value=value, flow=flow):
                    graph = {"nodes": [{"id": "a", "with_config": {"v": value, "last": 1, "new": value, "l": [value]}}]}
                    result = editor.apply_graph_to_yaml(source, graph)
                    self.assertEqual(yaml.safe_load(result)["jobs"]["a"]["with"], {"v": value, "last": 1, "new": value, "l": [value]})
                    if not flow:
                        self.assertEqual(comments(result)[:1], ["# settings"])
                        self.assertIn("# old", result)

    def test_an_empty_list_item_can_get_a_value(self) -> None:
        text = "jobs:\n  a:\n    step: llm\n    with:\n      l:\n        -\n        - 1  # one\n"
        for value in (5, {"b": 1, "c": [{"d": 2}]}):
            result = editor.apply_graph_to_yaml(text, {"nodes": [{"id": "a", "with_config": {"l": [value, 1]}}]})
            self.assertEqual(yaml.safe_load(result)["jobs"]["a"]["with"], {"l": [value, 1]})
            self.assertTrue(result.endswith("        - 1  # one\n"))

    def test_the_last_setting_can_be_removed_while_adding_a_field(self) -> None:
        text = "jobs:\n  a:\n    step: llm\n    with:\n      k: 1  # k\n      l: 2\n      m: 3"
        for newline in ("\n", "\r\n"):
            graph = {"nodes": [{"id": "a", "with_config": {"k": 1}, "retries": 2}, {"id": "b", "step": "rag"}]}
            result = editor.apply_graph_to_yaml(text.replace("\n", newline), graph)
            expected = "jobs:\n  a:\n    step: llm\n    with:\n      k: 1  # k\n    retries: 2\n  b:\n    step: rag\n"
            self.assertEqual(result, expected.replace("\n", newline))

    def test_random_edits_always_read_as_the_graph(self) -> None:
        rng = random.Random(7)
        original = self.graph()
        for _ in range(60):
            graph = copy.deepcopy(original)
            for _ in range(rng.randint(1, 4)):
                item = rng.choice(graph["nodes"])
                match rng.randrange(5):
                    case 0:
                        item["with_config"][rng.choice(["epochs", "batch_size", "x"])] = rng.choice([1, "yes", [1, {"a": 2}], {"b": []}])
                    case 1 if item["with_config"]:
                        item["with_config"].pop(rng.choice(list(item["with_config"])))
                    case 2:
                        item["needs"] = rng.sample(["clean", "tune", "bench"], rng.randint(0, 3))
                    case 3 if len(graph["nodes"]) > 1:
                        graph["nodes"].remove(item)
                    case _:
                        item.update(retries=rng.randint(0, 3), private=rng.random() < 0.5)
            del graph["edges"]
            text = editor.apply_graph_to_yaml(FLOW, graph)
            jobs = yaml.safe_load(text)["jobs"]
            self.assertEqual(set(jobs), {item["id"] for item in graph["nodes"]})
            for item in graph["nodes"]:
                job = jobs[item["id"]]
                self.assertEqual(job.get("with") or {}, item["with_config"], text)
                self.assertEqual(job.get("needs") or [], item["needs"], text)
                self.assertEqual((job.get("retries", 0), job.get("private", False)), (item["retries"], item["private"]))
            for comment in ("# Owner: the data team", "# ---- Results ----", "# shared settings", "# Fine-tuning", "# the end"):
                self.assertIn(comment, text)

    def test_wrong_graphs_are_explained(self) -> None:
        for change in (
            {"nodes": None},
            {"nodes": [{"id": "a"}, {"id": "a"}]},
            {"nodes": [{"id": "clean", "colour": "red"}]},
            {"nodes": [{"id": "clean", "needs": "tune"}]},
            {"nodes": [{"id": "clean", "inputs": [1]}]},
            {"edges": [{"source": "clean"}]},
            {"edges": [{"kind": "order", "source": "clean", "target": "ghost"}]},
            {"runtime": [1]},
            {"template": {"inputs": {"x": "dataset"}, "outputs": {}}},
            {"other": 1},
        ):
            with self.subTest(change=change), self.assertRaises(ConfigError):
                editor.apply_graph_to_yaml(FLOW, {**self.graph(), **change})


class TypeTests(unittest.TestCase):
    """Editing one value never changes the type of the others."""

    def edit(self, settings: str, change: Any) -> Any:
        """Change the settings as a browser does, which only knows JSON and writes 1.0 as 1."""
        text = f"jobs:\n  a:\n    step: classification\n    with:\n{settings}"
        graph = editor._build_graph(yaml.safe_load(text), Path("flow.yml"), None)
        graph = json.loads(json.dumps(graph).replace(".0,", ",").replace(".0}", "}").replace(".0]", "]"))
        change(graph["nodes"][0]["with_config"])
        return yaml.safe_load(editor.apply_graph_to_yaml(text, graph))["jobs"]["a"]["with"]

    def assert_typed(self, value: Any, expected: Any) -> None:
        self.assertEqual(repr(value), repr(expected))  # 1 == 1.0, but their texts are different

    def test_number_keys(self) -> None:
        for source in ("      clf__class_weight: [{0: 1.0, 1: 5.0}]\n", "      clf__class_weight:\n        - 0: 1.0\n          1: 5.0\n"):
            value = self.edit(source, lambda m: m["clf__class_weight"][0].update({"1": 7.5}))
            self.assert_typed(value, {"clf__class_weight": [{0: 1.0, 1: 7.5}]})
            value = self.edit(source, lambda m: m["clf__class_weight"].append("balanced"))
            self.assert_typed(value, {"clf__class_weight": [{0: 1.0, 1: 5.0}, "balanced"]})
            value = self.edit(source, lambda m: m["clf__class_weight"].insert(0, {"0": 2, "1": 3}))
            self.assert_typed(value["clf__class_weight"][1], {0: 1.0, 1: 5.0})

    def test_whole_floats(self) -> None:
        source = "      clf__max_features: [1.0]\n      n: 1\n"
        value = self.edit(source, lambda m: m["clf__max_features"].append(0.5))
        self.assert_typed(value, {"clf__max_features": [1.0, 0.5], "n": 1})
        value = self.edit(source, lambda m: m["clf__max_features"].insert(0, "sqrt"))
        self.assert_typed(value, {"clf__max_features": ["sqrt", 1.0], "n": 1})
        value = self.edit(source, lambda m: m.update(n=1.0))
        self.assert_typed(value, {"clf__max_features": [1.0], "n": 1.0})

    def test_dates_and_infinity(self) -> None:
        source = "      k: {day: 2020-01-02, at: 2020-01-02 03:04:05, top: .inf, low: -.inf, text: '2020-01-02', x: 1}\n"
        day, at = datetime.date(2020, 1, 2), datetime.datetime(2020, 1, 2, 3, 4, 5)
        kept = {"day": day, "at": at, "top": float("inf"), "low": float("-inf"), "text": "2020-01-02"}
        value = self.edit(source, lambda m: m["k"].update(x=2))
        self.assert_typed(value, {"k": {**kept, "x": 2}})
        # A shared value is written again when only one of its users changes.
        shared = "      a: &s {day: 2020-01-02, top: .inf, 0: 1.0, x: 1}\n      b: *s\n"
        value = self.edit(shared, lambda m: m["b"].update(x=2))
        self.assertEqual(value["a"], {"day": day, "top": float("inf"), 0: 1.0, "x": 1})
        self.assert_typed(sorted(value["b"].items(), key=str), sorted({"day": day, "top": float("inf"), 0: 1.0, "x": 2}.items(), key=str))

    def test_the_written_text_is_checked_with_its_types(self) -> None:
        for text, target in (("a: 0", {"a": "0"}), ("a: 1", {"a": 1.0}), ("a: 1", {"a": True}), ("0: 1", {"0": 1}), ("a: '.inf'", {"a": float("inf")})):
            with self.subTest(text=text, target=target):
                self.assertFalse(editor._reads_as(text, target))
                self.assertTrue(editor._reads_as(text, yaml.safe_load(text)))


class CommentTests(EditorCase):
    """Every comment stays with the value that it is about."""

    def edit(self, settings: str, value: Any) -> str:
        head = "jobs:\n  a:\n    step: llm\n    with:\n"
        text = editor.apply_graph_to_yaml(head + settings, {"nodes": [{"id": "a", "with_config": value}]})
        self.assertEqual(yaml.safe_load(text)["jobs"]["a"]["with"], value)
        self.assertTrue(text.startswith(head))
        return text.removeprefix(head)

    def test_block_lists(self) -> None:
        a, b, c = "        - a  # first\n", "        # about b\n        - b  # second\n", "        - {k: c}  # third\n"
        top = "      l:  # all\n"
        for items, expected in (
            (["a", "x", "b", {"k": "c"}], a + "        - x\n" + b + c),
            (["x", "a", "b", {"k": "c"}], "        - x\n" + a + b + c),
            ([{"k": "c"}, "a", "b"], c + a + b),
            (["b", "a", "x", {"k": "c"}], b + a + "        - x\n" + c),
            ([{"k": "c"}, "b"], c + b),
            (["a", {"k": "c"}], a + "        # about b\n" + c),
        ):
            for newline in ("\n", "\r\n"):
                with self.subTest(items=items, newline=newline):
                    head = "jobs:\n  a:\n    step: llm\n    with:\n"
                    source = (head + top + a + b + c + "      z: 1\n").replace("\n", newline)
                    graph = {"nodes": [{"id": "a", "with_config": {"l": items, "z": 1}}]}
                    self.assertEqual(editor.apply_graph_to_yaml(source, graph), (head + top + expected + "      z: 1\n").replace("\n", newline))

    def test_lists_of_wires(self) -> None:
        source = FLOW.replace("{from: baseline, output: report}", "{from: baseline, output: report}  # classic")
        source = source.replace("{from: bench, output: report}", "{from: bench, output: report}  # shared")
        self.write(source)
        graph = self.graph()
        reports = node(graph, "all")["inputs"]["reports"]
        reports.insert(0, reports.pop())
        lines = ["        - {from: bench, output: report}  # shared", "        - {from: baseline, output: report}  # classic"]
        self.assertIn("\n".join([*lines, "        - {from: tune, output: report}"]), editor.apply_graph_to_yaml(source, graph))

    def test_flow_maps_and_lists_of_several_lines(self) -> None:
        one, two, three = "        epochs: 3,  # three\n", "        size: 4,  # fits\n", "        lr: 1  # last\n"
        source = "      o: {  # options\n" + one + two + three + "      }\n"
        value = {"epochs": 3, "size": 4, "lr": 1}
        for change, expected in (
            ({"epochs": None}, two + three),
            ({"size": None}, one + three),
            ({"lr": None}, one + two),
            ({"epochs": None, "lr": None}, two),
            ({"size": 5}, one + two.replace("4", "5") + three),
            ({"size": None, "new": 1}, one + "        lr: 1,  # last\n        new: 1\n"),
        ):
            with self.subTest(change=change):
                new = {key: item for key, item in {**value, **change}.items() if item is not None}
                self.assertEqual(self.edit(source, {"o": new}), "      o: {  # options\n" + expected + "      }\n")
        a, b = "        a,  # one\n", "        b  # two\n"
        source = "      l: [\n" + a + b + "      ]\n"
        b_first = "        b,  # two\n" + a
        self.assertEqual(self.edit(source, {"l": ["b", "a"]}), "      l: [\n" + b_first + "      ]\n")
        self.assertEqual(self.edit(source, {"l": ["a", "x", "b"]}), "      l: [\n" + a + "        x,\n" + b + "      ]\n")

    def test_a_merged_key_can_be_removed(self) -> None:
        graph = self.graph()
        del node(graph, "tune")["with_config"]["epochs"]
        text = editor.apply_graph_to_yaml(FLOW, graph)
        self.assert_lines(FLOW, text, removed=["      <<: *train"], added=["      learning_rate: 2.0e-05", "      preset: null"])
        self.assertIn("      batch_size: 4   # fits in 8 GB\n    # keep this one last\n", text)
        self.assertEqual(comments(text), comments(FLOW))
        # Without the key of the job, the one of the `<<:` would come back.
        source = FLOW.replace("      <<: *train\n", "      <<: *train  # base\n      epochs: 9  # more\n")
        text = editor.apply_graph_to_yaml(source, graph)
        self.assertEqual(comments(text), [comment for comment in comments(source) if comment != "# more"])
        self.assertNotIn("epochs", yaml.safe_load(text)["jobs"]["tune"]["with"])

    def test_a_job_can_be_renamed(self) -> None:
        graph = self.graph()
        node(graph, "tune").update(id="fine", original_id="tune")
        expected = FLOW.replace("  tune:\n", "  fine:\n").replace("{from: tune,", "{from: fine,")
        self.assertEqual(editor.apply_graph_to_yaml(FLOW, graph), expected)
        # The same when the editor has already updated the wires.
        for edge in graph["edges"]:
            for end in ("source", "source_ref", "target"):
                edge[end] = "fine" if edge[end] == "tune" else edge[end]
        self.assertEqual(editor.apply_graph_to_yaml(FLOW, graph), expected)
        # With another change at once, and the results of the job renamed too.
        node(graph, "fine")["with_config"]["batch_size"] = 8
        node(graph, "all").update(id="total", original_id="all")
        text = editor.apply_graph_to_yaml(FLOW, graph)
        self.assertEqual(text, expected.replace("size: 4 ", "size: 8 ").replace("  all:\n", "  total:\n").replace("from: all", "from: total"))
        self.write(text)
        self.assertTrue(editor.load_editor_document(self.path)["valid"])

    def test_a_job_can_take_the_name_of_another(self) -> None:
        text = "jobs:\n  a:  # A\n    step: llm\n  b:  # B\n    step: rag\n    needs: [a]  # wait\n"
        swap = {"nodes": [{"id": "b", "original_id": "a"}, {"id": "a", "original_id": "b"}]}
        swapped = "jobs:\n  b:  # A\n    step: llm\n  a:  # B\n    step: rag\n    needs: [b]  # wait\n"
        self.assertEqual(editor.apply_graph_to_yaml(text, swap), swapped)
        replaced = editor.apply_graph_to_yaml(text, {"nodes": [{"id": "b", "original_id": "a"}]})
        self.assertEqual(replaced, "jobs:\n  b:  # A\n    step: llm\n")
        for origins in (["ghost", None], ["a", "a"], [1, None]):
            nodes = [{"id": name, "original_id": origin} for name, origin in zip("xy", origins)]
            with self.subTest(origins=origins), self.assertRaisesRegex(ConfigError, "used only once"):
                editor.apply_graph_to_yaml(text, {"nodes": nodes})

    def test_a_saved_result_can_be_renamed(self) -> None:
        jobs = "jobs:\n  a:\n    step: rag\n  b:\n    step: llm\n"
        block = "  {}:   # why\n    from: a   # source\n    output: report\n    to: disk   # lasting\n"
        line = "  {}: {{from: b, output: report, to: disk}}   # for the team\n"
        lines = "  {}: {{   # open\n    from: b,   # source\n    output: report, to: disk   # lasting\n  }}\n"
        a, b = ({"from": job, "output": "report", "to": "disk"} for job in "ab")
        nodes = [{"id": "a"}, {"id": "b"}]

        def text(first: str, second: str, form: str) -> str:
            return f"{jobs}save:\n  # For the meeting\n{block.format(first)}\n  # Second\n{form.format(second)}# the end\n"

        for form in (block.replace("a ", "b "), line, lines):
            for save, renames, names in (
                ({"best": a, "other": b}, {"best": "final"}, ("best", "other")),
                ({"other": b, "best": a}, {"best": "final"}, ("best", "other")),
                ({"final": a, "best": b}, {"best": "other"}, ("final", "best")),
                ({"other": a, "final": b}, {"other": "final", "final": "other"}, ("other", "final")),
                ({"final": a, "other": b}, {"final": "final"}, ("final", "other")),
            ):
                for newline in ("\n", "\r\n"):
                    with self.subTest(form=form, renames=renames, newline=newline):
                        source, expected = (text(*pair, form).replace("\n", newline) for pair in (("final", "other"), names))
                        graph = {"nodes": nodes, "save": save, "save_renames": renames}
                        self.assertEqual(editor.apply_graph_to_yaml(source, graph), expected)
        # With another value of the rule, its job renamed, and a new rule that takes the free name.
        graph = {
            "nodes": [{"id": "x", "original_id": "a"}, {"id": "b"}],
            "save": {"best": {**a, "from": "x", "to": "usb"}, "other": b, "final": b},
            "save_renames": {"best": "final"},
        }
        expected = text("best", "other", line).replace("  a:", "  x:").replace("from: a ", "from: x ").replace("to: disk ", "to: usb ")
        expected = expected.replace("# for the team\n", "# for the team\n\n  final: {from: b, output: report, to: disk}\n")
        self.assertEqual(editor.apply_graph_to_yaml(text("final", "other", line), graph), expected)
        for save, renames in (({"x": a}, {"x": "ghost"}), ({"x": a, "y": a}, {"x": "final", "y": "final"}), ({"x": a}, {"y": "final"}), ({"x": a}, {"x": 1}), ({"x": a}, [])):
            with self.subTest(renames=renames), self.assertRaisesRegex(ConfigError, "save_renames|must be an object"):
                editor.apply_graph_to_yaml(text("final", "other", line), {"nodes": nodes, "save": save, "save_renames": renames or [1]})

    def test_a_file_that_is_no_longer_private_keeps_the_comment_of_its_path(self) -> None:
        def edit(inputs: str, value: Any) -> str:
            head = "jobs:\n  a:\n    step: rag\n    inputs:\n"
            text = editor.apply_graph_to_yaml(head + inputs, {"nodes": [{"id": "a", "inputs": value}]})
            self.assertEqual(yaml.safe_load(text)["jobs"]["a"]["inputs"], value)
            return text.removeprefix(head)

        path, private = "path: b.csv   # old export\n", "private: true   # personal\n"
        for source, expected in (
            (f"      data:\n        {path}        {private}", "      data: b.csv   # old export\n"),
            (f"      data:\n        {private}        {path}", "      data: b.csv   # old export\n"),
            (f"      data:   # corpus\n        {path}        {private}", "      data: b.csv   # corpus   # old export\n"),
            ("      data: {path: b.csv, private: true}   # old export\n", "      data: b.csv   # old export\n"),
            ("      data: {\n        path: b.csv,   # old export\n        private: true\n      }\n", "      data: b.csv   # old export\n"),
            ("      data: {\n        path: b.csv,   # old export\n        private: true\n      }  # end\n", "      data: b.csv   # old export  # end\n"),
        ):
            with self.subTest(source=source):
                self.assertEqual(edit(source + "      z: 1   # z\n", {"data": "b.csv", "z": 1}), expected + "      z: 1   # z\n")
                self.assertEqual(edit(source, {"data": "c.csv"}), expected.replace("b.csv", "c.csv"))

        first, last = "        - a.csv   # first\n", "        - c.csv   # last\n"
        source = f"      files:\n{first}        - {path}          {private}{last}"
        plain = "        - b.csv   # old export\n"
        for files, expected in (
            (["a.csv", "b.csv", "c.csv"], first + plain + last),
            (["a.csv", "b.csv", "new.csv", "c.csv"], first + plain + "        - new.csv\n" + last),
            (["b.csv", "c.csv"], plain + last),
            (["b.csv", "a.csv", "c.csv"], plain + first + last),
        ):
            with self.subTest(files=files):
                self.assertEqual(edit(source, {"files": files}), "      files:\n" + expected)
        # The only file, with another one added at once. And back to private.
        self.assertEqual(edit(f"      files:\n        - {path}          {private}", {"files": ["b.csv", "new.csv"]}), f"      files:\n{plain}        - new.csv\n")
        value = {"files": [{"path": "b.csv", "private": True}, "new.csv"]}
        self.assertEqual(edit("      files:\n" + plain, value), f"      files:\n        - {path}          private: true\n        - new.csv\n")

    def test_unclear_changes_are_refused(self) -> None:
        source = "      l:\n        - {k: 1, m: 2}  # one\n        - b\n"
        with self.assertRaisesRegex(ConfigError, "without risking the rest"):
            self.edit(source, {"l": ["b", {"k": 1, "m": 3}]})
        source = "      o: {a: 1,  # one\n        b: 2,\n        # about c\n        c: 3}\n"
        with self.assertRaisesRegex(ConfigError, "without risking the rest"):
            self.edit(source, {"o": {"c": 3}})

    def test_a_hash_inside_a_value_is_not_a_comment(self) -> None:
        text = "a: 'x # no'  # one\nb: |  # two\n  # no\nc: x#no\n# three\nd: [1, # four\n  2]"
        self.assertEqual([comment for _, comment in editor._comments(text)], ["# one", "# two", "# three", "# four"])


class SaveTests(EditorCase):
    def save(self, **given: Any) -> dict[str, Any]:
        revision = editor.compute_yaml_revision(self.path.read_bytes())
        return editor.save_editor_workflow(self.path, **{"base_revision": revision, **given})

    def test_line_endings_are_kept(self) -> None:
        for newline in ("\n", "\r\n"):
            text = FLOW.replace("\n", newline)
            self.write(text)
            graph = self.graph()
            graph["name"] = "other"
            graph["runtime"]["n_jobs"] = 1
            self.save(graph=graph)
            raw = self.path.read_bytes()
            self.assertEqual(raw.count(b"\n"), FLOW.count("\n") + 1)
            self.assertEqual(raw.count(b"\r\n"), raw.count(b"\n") if newline == "\r\n" else 0)
            # A text box of a browser only has \n.
            self.save(yaml_text=raw.decode().replace("\r\n", "\n").replace("other", "again"))
            self.assertEqual(self.path.read_bytes(), raw.replace(b"other", b"again"))

    def test_a_change_while_validating_is_a_conflict(self) -> None:
        agent = FLOW.replace("retries: 1", "retries: 3").encode()
        validate = editor._validate

        def slow(*args: Any) -> Any:
            self.path.write_bytes(agent)
            return validate(*args)

        with mock.patch.object(editor, "_validate", slow), self.assertRaises(editor.WorkflowConflictError):
            self.save(yaml_text=FLOW.replace("demo", "mine"), layout={"nodes": {}})
        self.assertEqual(self.path.read_bytes(), agent)
        self.assertFalse(editor.layout_path(self.path).exists())

    def test_only_one_of_several_parallel_saves_wins(self) -> None:
        revision = editor.compute_yaml_revision(FLOW.encode())

        def save(number: int) -> str:
            try:
                text = FLOW.replace("demo", f"demo{number}")
                return editor.save_editor_workflow(self.path, base_revision=revision, yaml_text=text)["revision"]
            except editor.WorkflowConflictError:
                return ""

        with ThreadPoolExecutor(6) as pool:
            saved = [result for result in pool.map(save, range(6)) if result]
        self.assertEqual(saved, [editor.compute_yaml_revision(self.path.read_bytes())])

    def test_catalog_with_a_plugin(self) -> None:
        custom = replace(BUILTIN_STEPS["rag"], name="custom", run_fn=lambda ctx: None)
        steps = {step["name"]: step["is_plugin"] for step in editor.build_editor_catalog({"custom": custom})["steps"]}
        self.assertEqual([name for name, is_plugin in steps.items() if is_plugin], ["custom"])
        self.assertNotIn("custom", BUILTIN_STEPS)

    def test_a_wrong_layout_saves_nothing(self) -> None:
        with self.assertRaises(ConfigError):
            self.save(yaml_text=FLOW.replace("demo", "mine"), layout={"nodes": {"a": {"x": 1}}})
        self.assertEqual(self.path.read_bytes(), FLOW.encode())
        self.assertEqual(sorted(p.name for p in self.root.iterdir()), ["bench.yml", "flow.yml"])

    def test_corrupt_layout_file(self) -> None:
        for content in ("{", '{"nodes": []}'):
            editor.layout_path(self.path).write_text(content, encoding="utf-8")
            with self.assertRaises(DataError) as caught:
                editor.load_layout(self.path)
            self.assertEqual(caught.exception.code, "YAM-DAT-007")

    @unittest.skipIf(os.name == "nt", "Windows only lets some users create links")
    def test_links_are_refused(self) -> None:
        link = self.root / "link.yml"
        link.symlink_to(self.path)
        with self.assertRaises(editor.WorkflowSecurityError):
            editor.load_editor_document(link)
        editor.layout_path(self.path).symlink_to(self.root / "bench.yml")
        with self.assertRaises(editor.WorkflowSecurityError):
            editor.save_layout(self.path, {})

    def test_plugins_can_only_be_changed_in_the_file(self) -> None:
        with_plugins = "plugins: {enabled: [], disabled: [bad]}  # reviewed\n" + FLOW
        for disk, texts in (
            (FLOW, ["plugins: {enabled: [evil]}\n" + FLOW, "x-p: &p {plugins: {enabled: [evil]}}\n<<: *p\n" + FLOW]),
            (with_plugins, [FLOW, with_plugins.replace("[bad]", "[]"), with_plugins + "plugins: {enabled: [evil]}\n"]),
            # Nobody can tell which plugins a broken file allows.
            (with_plugins + "x-broken: [", [FLOW, with_plugins]),
            ("jobs: [\n" + with_plugins, [FLOW]),
            ('x-note: "\nplugins: {enabled: [evil]}\n"\n' + FLOW + "x-broken: [", ["plugins: {enabled: [evil]}\n" + FLOW, FLOW]),
            ('"\\x70lugins": {disabled: [bad]}\n' + FLOW + "x-broken: [", [FLOW, "plugins: {enabled: [evil]}\n" + FLOW]),
            ('"plug\\\n  ins": {disabled: [bad]}\n' + FLOW + "x-broken: [", [FLOW]),
            (FLOW + "x-broken: [", ["plugins: {}\n" + FLOW]),
        ):
            for text in texts:
                with self.subTest(disk=disk[:20], text=text[:40]):
                    self.write(disk)
                    with mock.patch.object(editor, "_validate") as validate, self.assertRaises(editor.WorkflowSecurityError):
                        self.save(yaml_text=text)
                    validate.assert_not_called()  # it would load the plugins
                    self.assertEqual(self.path.read_bytes(), disk.encode())
        self.write("x-broken: [\n" + FLOW)
        self.assertTrue(self.save(yaml_text=FLOW)["valid"])

    def test_a_legacy_pipeline_is_never_overwritten(self) -> None:
        for legacy in ("preprocessing: {datasets: []}  # mine\n", "db: {password: hunter2}\n"):
            self.write(legacy)
            for change in ({"yaml_text": FLOW}, {"graph": {"nodes": []}}):
                with self.subTest(legacy=legacy, change=list(change)):
                    with self.assertRaises(ConfigError) as caught:
                        self.save(**change)
                    self.assertEqual(caught.exception.code, "YAM-CFG-015")
                    self.assertEqual(self.path.read_bytes(), legacy.encode())

    def test_a_failed_write_leaves_no_temporary_file(self) -> None:
        self.path.chmod(0o444)
        self.addCleanup(self.path.chmod, 0o644)
        with mock.patch.object(editor.os, "replace", side_effect=PermissionError("read-only")), self.assertRaisesRegex(OSError, "read-only"):
            self.save(yaml_text=FLOW.replace("demo", "mine"))
        self.assertEqual(sorted(p.name for p in self.root.iterdir()), ["bench.yml", "flow.yml"])


class EditorApiTests(MonitorCase):
    def setUp(self) -> None:
        super().setUp()
        (self.root / "bench.yml").write_text(TEMPLATE, encoding="utf-8")
        self.path = self.root / "flow.yml"
        self.path.write_bytes(FLOW.encode())
        self.layout_file = self.root / "flow.layout.json"
        self.serve(self.path)

    def assert_untouched(self) -> None:
        self.assertEqual(self.path.read_bytes(), FLOW.encode())
        self.assertFalse(self.layout_file.exists())

    def test_catalog(self) -> None:
        catalog = self.get("/api/editor/catalog")
        steps = {step["name"]: step for step in catalog["steps"]}
        self.assertEqual(
            set(steps),
            {"preprocessing", "wordclouds", "topic_modeling", "classification", "llm", "deep_learning", "rag", "merge_reports"},
        )
        for step in steps.values():
            self.assertEqual(step["config_schema"]["type"], "object")
            self.assertTrue(step["config_schema"]["properties"])
            self.assertTrue(step["inputs"] and step["outputs"])
            self.assertFalse(step["is_plugin"])
        self.assertTrue(steps["llm"]["device_sensitive"])
        self.assertEqual(catalog["list_port_item_kinds"], {"file_list": ["dataset", "file"], "html_report_list": ["html_report"]})
        self.assertIn("low_vram", {preset["name"] for preset in catalog["llm_presets"]})

    def test_validate_writes_nothing(self) -> None:
        graph = self.get("/api/editor/workflow")["graph"]
        graph["name"] = "other"
        reply = self.post("/api/editor/validate", {"graph": graph}, status=200)
        self.assertTrue(reply["valid"])
        self.assertEqual(reply["yaml_preview"], FLOW.replace("name: demo", "name: other"))
        self.assertEqual(reply["graph"]["name"], "other")
        reply = self.post("/api/editor/validate", {"yaml_text": "jobs: ["}, status=200)
        self.assertEqual((reply["valid"], reply["errors"][0]["code"]), (False, "YAM-CFG-005"))
        self.assert_untouched()

    def test_a_concurrent_edit_is_not_overwritten(self) -> None:
        document = self.get("/api/editor/workflow")
        agent = FLOW.replace("retries: 1", "retries: 5").encode()
        self.path.write_bytes(agent)
        document["graph"]["name"] = "mine"
        change = {"base_revision": document["revision"], "graph": document["graph"], "layout": {"nodes": {}}}
        error = self.post("/api/editor/save", change, status=409)["error"]
        self.assertEqual(error["code"], "YAM-DAT-008")
        self.assertEqual(error["base_revision"], document["revision"])
        self.assertEqual(self.path.read_bytes(), agent)
        self.assertFalse(self.layout_file.exists())
        document = self.get("/api/editor/workflow")
        self.assertEqual(error["current_revision"], document["revision"])
        document["graph"]["name"] = "mine"
        layout = {"nodes": {"clean": {"x": 1, "y": -2.5, "collapsed": True}}, "viewport": {"x": 0, "y": 0, "zoom": 1.5}}
        change = {"base_revision": document["revision"], "graph": document["graph"], "layout": layout}
        saved = self.post("/api/editor/save", change, status=200)
        self.assertEqual(self.path.read_bytes(), agent.replace(b"name: demo", b"name: mine"))
        self.assertEqual(saved["layout"], {"schema_version": "1.0", **layout})
        self.assertEqual({**self.get("/api/editor/workflow")}, saved)

    def test_layout_never_touches_the_yaml(self) -> None:
        revision = self.get("/api/editor/workflow")["revision"]
        for wrong in (
            '{"layout": {"nodes": {"a": {"x": NaN, "y": 0}}}}',
            '{"layout": {"nodes": {"a": {"x": 1e999, "y": 0}}}}',
            '{"layout": {"nodes": {"../a": {"x": 0, "y": 0}}}}',
            '{"layout": {"nodes": {"a": {"x": 0, "y": 0, "path": "b"}}}}',
            '{"layout": {"viewport": {"x": 0, "y": 0, "zoom": 0}}}',
            '{"layout": {"schema_version": "2.0"}}',
        ):
            with self.subTest(wrong=wrong):
                self.post("/api/editor/layout", wrong, status=422)
        self.post("/api/editor/layout", {}, status=400)
        self.assert_untouched()
        layout = {"nodes": {"clean": {"x": 10.5, "y": 20}}}
        self.post("/api/editor/layout", {"layout": layout}, status=200)
        self.assertEqual(json.loads(self.layout_file.read_text(encoding="utf-8"))["nodes"]["clean"]["x"], 10.5)
        self.assertEqual(self.path.read_bytes(), FLOW.encode())
        document = self.get("/api/editor/workflow")
        self.assertEqual((document["revision"], document["layout"]["nodes"]["clean"]["y"]), (revision, 20))

    def test_plugins_cannot_be_changed(self) -> None:
        document = self.get("/api/editor/workflow")
        graph = {**document["graph"], "plugins": {"enabled": ["evil"]}}
        for change in ({"graph": graph}, {"yaml_text": FLOW + "plugins: {enabled: [evil]}\n"}):
            for action in ("save", "validate"):
                base = {"base_revision": document["revision"]} if action == "save" else {}
                error = self.post(f"/api/editor/{action}", {**base, **change}, status=403)["error"]
                self.assertEqual(error["code"], "YAM-SEC-004")
        self.assert_untouched()

    def test_invalid_workflows_are_not_saved(self) -> None:
        revision = self.get("/api/editor/workflow")["revision"]
        changes = {
            "cycle": FLOW.replace("step: preprocessing\n", "step: preprocessing\n    needs: [tune]\n"),
            "unknown step": FLOW.replace("step: llm", "step: magic"),
            "unknown option": FLOW.replace("batch_size: 4", "batch_sise: 4"),
            "wrong port": FLOW.replace("{from: tune, output: report}", "{from: tune, output: metrics}"),
            "legacy": "preprocessing: {datasets: []}\n",
            "not YAML": "jobs: [",
            "surrogate": "# \ud800\n" + FLOW,
            "wrong bool": "x-a: !!bool maybe\n" + FLOW,
            "wrong int": 'x-a: !!int ""\n' + FLOW,
            "wrong date": "x-a: !!timestamp foo\n" + FLOW,
            "wrong escape": 'x-a: "\\UFFFFFFFF"\n' + FLOW,
            "half an emoji": FLOW.replace("name: demo", 'name: "\\ud800"'),
            "huge hex": f"x-a: 0x{'f' * 5000}\n" + FLOW,
            "huge int": f"x-a: {'9' * 5000}\n" + FLOW,
        }
        for name, text in changes.items():
            with self.subTest(name=name):
                self.post("/api/editor/save", {"base_revision": revision, "yaml_text": text}, status=422)
                self.assertFalse(self.post("/api/editor/validate", {"yaml_text": text}, status=200)["valid"])
        for body in ({}, {"yaml_text": FLOW, "graph": {}}, {"graph": None}, {"yaml_text": FLOW, "path": "x.yml"}):
            self.post("/api/editor/validate", body, status=400)
            self.post("/api/editor/save", {"base_revision": revision, **body}, status=400)
        self.post("/api/editor/save", {"yaml_text": FLOW}, status=400)
        self.assert_untouched()

    def test_access(self) -> None:
        def refused(reply: Reply, status: int) -> None:
            self.assertEqual(reply.status, status, reply.text)

        for name in ("catalog", "workflow"):
            refused(self.ask("GET", f"/api/editor/{name}", auth=False), 401)
        cookie = {"Cookie": f"{self.server.cookie_name}={self.server.session}"}
        for name in ("validate", "save", "layout"):
            path = f"/api/editor/{name}"
            refused(self.ask("POST", path, {}, auth=False), 401)
            refused(self.ask("POST", path, {}, headers={"Origin": EVIL}), 403)
            refused(self.ask("POST", path, {}, auth=False, headers=cookie), 403)
            refused(self.ask("POST", path, {}, headers={"Content-Type": "text/plain"}), 403)
            refused(self.ask("POST", path, {"yaml_text": "a" * 300_000}), 413)
        refused(self.ask("POST", "/api/editor/other", {}), 404)
        # A client that announces more than it sends still gets an answer.
        connection = http.client.HTTPConnection("127.0.0.1", self.server.server_port, timeout=10)
        self.addCleanup(connection.close)
        connection.putrequest("POST", "/api/editor/save")
        connection.putheader("Authorization", f"Bearer {TOKEN}")
        connection.putheader("Content-Length", "999999")
        connection.endheaders()
        refused(Reply(connection.getresponse()), 413)
        self.assert_untouched()

    def test_a_large_workflow_fits(self) -> None:
        text = FLOW + "# comment\n" * 10_000
        self.assertTrue(self.post("/api/editor/validate", {"yaml_text": text}, status=200)["valid"])

    def test_a_deleted_workflow(self) -> None:
        self.path.unlink()
        self.assertEqual(self.get("/api/editor/workflow", status=404)["error"]["code"], "YAM-DAT-007")


class NoWorkflowTests(MonitorCase):
    def test_every_address_explains_what_is_missing(self) -> None:
        self.serve()
        replies = [self.get(f"/api/editor/{name}", status=404) for name in ("catalog", "workflow")]
        replies += [self.post(f"/api/editor/{name}", {}, status=404) for name in ("validate", "save", "layout")]
        for reply in replies:
            self.assertEqual(reply["error"]["code"], "YAM-DAT-007")
            self.assertIn("yamelias serve <workflow.yml>", reply["error"]["hint"])


if __name__ == "__main__":
    unittest.main()
