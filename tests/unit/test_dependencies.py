"""The tested versions, and the tool that checks newer ones."""

import importlib.util
import sys
import tomllib
import unittest
from pathlib import Path
from unittest import mock

from packaging.requirements import Requirement

ROOT = Path(__file__).resolve().parents[2]
_spec = importlib.util.spec_from_file_location("check_updates", ROOT / "tools" / "check_updates.py")
check_updates = importlib.util.module_from_spec(_spec)
sys.modules[_spec.name] = check_updates
_spec.loader.exec_module(check_updates)

NOT_IN_THE_TESTED_ENVIRONMENT = {"pymysql", "pytest", "ruff", "google-colab-cli"}


class RequirementsFile(unittest.TestCase):
    def test_every_dependency_has_an_exact_version_that_pyproject_accepts(self) -> None:
        pins = check_updates.parse_pins((ROOT / "requirements.txt").read_text(encoding="utf-8"))
        project = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))["project"]
        groups = [project["dependencies"], *project["optional-dependencies"].values()]
        for text in {req for group in groups for req in group}:
            wanted = Requirement(text)
            name = check_updates.normalize(wanted.name)
            if name == "yamelias" or name in NOT_IN_THE_TESTED_ENVIRONMENT:
                continue
            with self.subTest(dependency=name):
                self.assertIn(name, pins)
                version = pins[name].partition("==")[2]
                self.assertTrue(wanted.specifier.contains(version), f"{pins[name]} is not {text}")


class CheckUpdatesTool(unittest.TestCase):
    def test_pins_ignore_comments_and_hardware_tags(self) -> None:
        pins = check_updates.parse_pins(
            "# note\ntorch==2.11.0+cu128\nMy_Lib==1.0  # why\nmodel @ https://x/m.whl\n-e file:///x\n"
        )
        self.assertEqual(
            pins, {"torch": "torch==2.11.0", "my-lib": "My_Lib==1.0", "model": "model @ https://x/m.whl"}
        )

    def test_failures_and_future_warnings_are_read_from_the_output(self) -> None:
        output = (
            "ERROR: test_a (tests.x)\nFAIL: test_b (tests.y)\nFAIL  stage: rag: 0 reports\nPASS  stage: llm: ok\n"
            "lib.py:3: FutureWarning: 'x' is going away\nlib.py:4: ResourceWarning: unclosed\n"
        )
        self.assertEqual(
            check_updates.parse_failures(output),
            {"test_a (tests.x)", "test_b (tests.y)", "end-to-end: stage: rag"},
        )
        self.assertEqual(check_updates.parse_warnings(output), {"FutureWarning: 'x' is going away"})

    def test_the_cause_is_the_library_whose_old_version_removes_a_failure(self) -> None:
        result = check_updates.Result
        held = {
            "a": result(failures={"two"}),
            "b": result(failures={"one", "two"}),
            "c": result(failures={"one"}),
            "d": result(install_error="conflict"),
        }
        self.assertEqual(
            check_updates.culprits(result(failures={"one", "two"}), held), {"a": {"one"}, "c": {"two"}}
        )

    def test_older_versions_are_tried_until_one_works(self) -> None:
        checker = check_updates.Checker(ROOT, "3.13", full=False)
        checker.pins["lib"] = "lib==1.0"
        answers = {
            "lib<1.10": check_updates.Result({"lib": "lib==1.9.2"}, {"broken"}),
            "lib<1.9": check_updates.Result({"lib": "lib==1.8.0"}, set()),
        }
        with mock.patch.object(checker, "check", side_effect=lambda _label, limits: answers[limits[0]]):
            advice = checker.newest_working("lib", "1.10.1", {"broken"})
        self.assertEqual(advice, "lib==1.8.0 works: limit it to lib<1.9")


if __name__ == "__main__":
    unittest.main()
