"""The tested versions, and the tool that checks newer ones."""

import importlib.util
import subprocess
import sys
import tempfile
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
            "FAIL  LLM: top-5 answers: none\n"
            "lib.py:3: FutureWarning: 'x' is going away\nlib.py:4: ResourceWarning: unclosed\n"
        )
        self.assertEqual(
            check_updates.parse_failures(output),
            {"test_a (tests.x)", "test_b (tests.y)", "end-to-end: stage: rag", "end-to-end: LLM: top-5 answers"},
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
            "lib<1.9": check_updates.Result({"lib": "lib==1.8.0"}, {"broken by 1.8 only"}),
            "lib<1.8": check_updates.Result({"lib": "lib==1.7.0"}, {"broken by another library"}),
        }
        with mock.patch.object(checker, "check", side_effect=lambda _label, limits: answers[limits[0]]) as check:
            advice = checker.newest_working("lib", "1.10.1", {"broken by another library"})
        self.assertEqual(advice, "lib==1.7.0 works: limit it to lib<1.8")
        labels = [call.args[0] for call in check.call_args_list]
        self.assertEqual(len(set(labels)), 3, "each attempt needs an environment of its own")

    def test_environments_are_deleted_after_each_check(self) -> None:
        for freeze_code, expected in ((0, ""), (1, "freeze failed")):
            with self.subTest(freeze=freeze_code), tempfile.TemporaryDirectory() as work:
                checker = check_updates.Checker(Path(work), "3.13", full=False)

                def uv(*args: str, code: int = freeze_code) -> subprocess.CompletedProcess[str]:
                    if args[0] == "venv":
                        Path(args[-1]).mkdir()
                    code = code if args[:2] == ("pip", "freeze") else 0
                    return subprocess.CompletedProcess(args, code, "lib==1.0", "freeze failed")

                with (
                    mock.patch.object(checker, "uv", side_effect=uv),
                    mock.patch.object(checker, "run_tests", return_value=("", set())),
                    mock.patch.object(check_updates, "LOGS", Path(work)),
                ):
                    result = checker.check("one", [])
                self.assertEqual(result.install_error, expected)
                self.assertFalse(Path(work, "one").exists())

    def test_messages_of_a_passing_run_are_not_failures(self) -> None:
        checker = check_updates.Checker(ROOT, "3.13", full=False)
        for code, expected in ((0, set()), (1, {"printed by a test"}), (None, {"unit tests stopped with exit code 3"})):
            done = subprocess.CompletedProcess([], 3 if code is None else code, "ERROR: printed by a test\n" if code is not None else "")
            with mock.patch.object(check_updates.subprocess, "run", return_value=done):
                self.assertEqual(checker.run_tests("python")[1], expected)

    def test_versions_are_not_saved_without_the_end_to_end_test(self) -> None:
        with (
            mock.patch.object(check_updates, "E2E", ROOT / "missing.py"),
            mock.patch.object(check_updates.Checker, "check", side_effect=AssertionError("nothing to install")),
            mock.patch.object(sys, "argv", ["check_updates.py", "--accept"]),
        ):
            self.assertEqual(check_updates.main(), 2)

    def test_accept_keeps_the_header(self) -> None:
        with tempfile.TemporaryDirectory() as folder:
            file = Path(folder, "requirements.txt")
            file.write_text("# note\n\nold==1\n", encoding="utf-8")
            with mock.patch.object(check_updates, "REQUIREMENTS", file):
                check_updates.accept({"b": "b==2", "a": "a==1"})
            self.assertEqual(file.read_text(encoding="utf-8"), "# note\n\na==1\nb==2\n")

    def test_everything_installed_has_a_tested_version(self) -> None:
        pins = check_updates.parse_pins((ROOT / "requirements.txt").read_text(encoding="utf-8"))
        names = {check_updates.package_name(req) for req in check_updates.direct_requirements(full=True)}
        self.assertLessEqual(names, set(pins))

    def test_llm_extra_declares_scikit_learn(self) -> None:
        project = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))["project"]
        llm_deps = {check_updates.normalize(Requirement(r).name) for r in project["optional-dependencies"]["llm"]}
        self.assertIn("scikit-learn", llm_deps)


if __name__ == "__main__":
    unittest.main()
