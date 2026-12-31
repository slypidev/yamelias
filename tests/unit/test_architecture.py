"""Guardrails: which package may import which, where the language libraries are used, and no new giant functions.

Known exceptions are listed in tests/architecture_baseline.txt, which may only shrink.
"""

import ast
import os
import subprocess
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
PACKAGE = ROOT / "src" / "yamelias"
BASELINE = "tests/architecture_baseline.txt"
MAX_FUNCTION_LINES = 100

STEPS = {"preprocessing", "topic", "classification", "llm", "deep_learning", "rag"}
# Package -> packages it may import, besides itself. A new package must be added here.
ALLOWED = {
    "core": set(),
    "report": {"core"},
    **{step: {"core"} for step in STEPS},
    "colab": {"core"},
    "cli": {"core", "report", "colab", *STEPS},
}
# What each language needs is decided once, in core/language.py and core/nlp.py, so that every step can use it.
LANGUAGE_LIBRARIES = {"contractions", "nltk", "spacy"}
# How a text is split into words is decided once, in core/words.py: a pattern like this one cuts the words of Hindi.
WORD_PATTERNS = (r"[^\W", r"\w\w+", r"\w{")
# Step commands must work without the YAML runner: only the main command may use it.
YAML_ENTRY_POINTS = ("yamelias.cli.runner", "yamelias.cli.main")
YAML_USER = "cli/main.py"


def imported_modules(tree: ast.AST, package: str) -> set[str]:
    """Return every module imported anywhere in ``tree``, lazy imports included."""
    found = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            found.update(alias.name for alias in node.names)
        elif isinstance(node, ast.ImportFrom):
            base = node.module or ""
            if node.level:
                parents = package.split(".")
                parents = parents[: len(parents) - node.level + 1]
                base = ".".join([*parents, base] if base else parents)
            # "from yamelias import report" names the package in the alias, not in the module.
            if base in {"yamelias", "yamelias.cli"}:
                found.update(f"{base}.{alias.name}" for alias in node.names)
            else:
                found.add(base)
    return found


def import_violations(path: str, source: str) -> dict[str, int]:
    """Return forbidden imports in one file, ``path`` being relative to the package."""
    package = path.split("/")[0]
    allowed = ALLOWED.get(package, set()) | {package}
    dotted = ".".join(["yamelias", *path.split("/")[:-1]])
    violations = {}
    for module in imported_modules(ast.parse(source), dotted):
        top, _, inside = module.partition(".")
        if top in LANGUAGE_LIBRARIES and package != "core":
            violations[f"import {path} -> {top}"] = 0
        if top != "yamelias" or not inside:
            continue
        target = inside.split(".")[0]
        crosses_layer = target in ALLOWED and target not in allowed
        uses_yaml = path != YAML_USER and any(
            module == entry or module.startswith(f"{entry}.") for entry in YAML_ENTRY_POINTS
        )
        if crosses_layer or uses_yaml:
            violations[f"import {path} -> {module}"] = 0
    return violations


def word_patterns(path: str, source: str) -> dict[str, int]:
    """Return the file if it has its own pattern to split texts into words."""
    if path.startswith("core/"):
        return {}
    texts = [n.value for n in ast.walk(ast.parse(source)) if isinstance(n, ast.Constant) and isinstance(n.value, str)]
    found = any(pattern in text for text in texts for pattern in WORD_PATTERNS)
    return {f"words {path}": 0} if found else {}


def long_functions(path: str, source: str) -> dict[str, int]:
    """Return functions over the limit in one file, with their length in lines."""
    found = {}

    def visit(node: ast.AST, scope: str) -> None:
        for child in ast.iter_child_nodes(node):
            name = scope
            if isinstance(child, ast.FunctionDef | ast.AsyncFunctionDef | ast.ClassDef):
                name = f"{scope}.{child.name}" if scope else child.name
                lines = child.end_lineno - child.lineno + 1
                if not isinstance(child, ast.ClassDef) and lines > MAX_FUNCTION_LINES:
                    key = f"long {path} {name}"
                    found[key] = max(lines, found.get(key, 0))
            visit(child, name)

    visit(ast.parse(source), "")
    return found


def current_violations() -> dict[str, int]:
    found = {}
    for file in sorted(PACKAGE.rglob("*.py")):
        path = file.relative_to(PACKAGE).as_posix()
        source = file.read_text(encoding="utf-8")
        found |= import_violations(path, source) | long_functions(path, source) | word_patterns(path, source)
    return found


def parse_baseline(text: str) -> dict[str, int]:
    """Parse ``import a -> b`` and ``long file function = lines`` entries."""
    entries = {}
    for line in text.splitlines():
        if line.strip() and not line.startswith("#"):
            key, _, lines = line.partition(" = ")
            entries[key.strip()] = int(lines or 0)
    return entries


def grown(new: dict[str, int], old: dict[str, int]) -> list[str]:
    """Return entries of ``new`` that are missing from ``old`` or larger than there."""
    return sorted(f"{key} = {size}" for key, size in new.items() if size > old.get(key, -1))


def git(*args: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        ["git", *args], cwd=ROOT, capture_output=True, text=True, encoding="utf-8", check=False
    )


class ArchitectureTests(unittest.TestCase):
    maxDiff = None

    def setUp(self) -> None:
        self.baseline = parse_baseline((ROOT / BASELINE).read_text(encoding="utf-8"))
        self.current = current_violations()

    def test_every_package_has_a_layer(self) -> None:
        found = {p.name for p in PACKAGE.iterdir()} - {"__init__.py", "__pycache__"}
        self.assertEqual(found, set(ALLOWED), "Code goes in a package declared in ALLOWED.")

    def test_no_new_violation(self) -> None:
        self.assertEqual(grown(self.current, self.baseline), [], "See rules 1, 5 and 6 in AGENTS.md. Split words with core/words.py.")

    def test_improvements_are_recorded(self) -> None:
        improved = grown(self.baseline, self.current)
        self.assertEqual(improved, [], f"Now better: delete or lower these lines in {BASELINE}.")

    def test_baseline_only_shrinks(self) -> None:
        # GitHub Actions sets BASELINE_REF: after a push to main, origin/main is the new commit.
        ref = os.environ.get("BASELINE_REF") or "origin/main"
        if git("rev-parse", "--verify", f"{ref}^{{commit}}").returncode:
            self.assertNotIn("BASELINE_REF", os.environ, f"Cannot read {ref}.")
            self.skipTest(f"{ref} is not available here; GitHub Actions compares with it")
        if git("cat-file", "-e", f"{ref}:{BASELINE}").returncode:
            self.skipTest(f"{ref} has no baseline yet")
        previous = parse_baseline(git("show", f"{ref}:{BASELINE}").stdout)
        self.assertEqual(grown(self.baseline, previous), [], "Ask the owner.")


class GuardrailSelfTests(unittest.TestCase):
    """Prove that the checks above notice a broken rule."""

    def test_forbidden_imports_are_found_however_they_are_written(self) -> None:
        for source in (
            "import yamelias.report.engine",
            "from yamelias.report import engine",
            "from yamelias import report",
            "from ..report import engine",
            "from .. import report",
            "def f():\n    from yamelias.report.engine import ReportEngine",
        ):
            with self.subTest(source=source):
                self.assertEqual(len(import_violations("core/x.py", source)), 1)

    def test_only_the_main_command_may_use_the_yaml_runner(self) -> None:
        for source in (
            "from yamelias.cli.runner import run_pipeline",
            "from yamelias.cli import runner",
            "from .runner import run_pipeline",
            "from . import runner",
            "from .main import cli",
        ):
            for path in ("cli/steps.py", "cli/helper.py"):
                with self.subTest(source=source, path=path):
                    self.assertEqual(len(import_violations(path, source)), 1)
        self.assertEqual(import_violations("cli/main.py", "from .runner import run_pipeline"), {})
        self.assertEqual(import_violations("cli/steps.py", "from .runner_utils import x"), {})

    def test_only_core_may_load_the_language_libraries(self) -> None:
        for source in (
            "import spacy",
            "from nltk.corpus import stopwords",
            "def f():\n    import contractions",
        ):
            with self.subTest(source=source):
                self.assertEqual(len(import_violations("topic/x.py", source)), 1)
                self.assertEqual(import_violations("core/x.py", source), {})
        self.assertEqual(import_violations("topic/x.py", "import spacy_like"), {})

    def test_only_core_may_have_patterns_to_split_words(self) -> None:
        for source in ('re.compile(r"[^\\W\\d_]{2,}")', 'X = r"(?u)\\b\\w\\w+\\b"', 'X = r"\\w{2,}"'):
            with self.subTest(source=source):
                self.assertEqual(word_patterns("rag/x.py", source), {"words rag/x.py": 0})
                self.assertEqual(word_patterns("core/x.py", source), {})
        self.assertEqual(word_patterns("rag/x.py", 're.compile(r"[^\\w\\s]")'), {})

    def test_the_root_module_may_not_import_packages(self) -> None:
        self.assertEqual(len(import_violations("__init__.py", "from .report import engine")), 1)

    def test_allowed_imports_pass(self) -> None:
        self.assertEqual(import_violations("rag/x.py", "from yamelias.core import config"), {})
        self.assertEqual(import_violations("rag/x.py", "from .store import Store"), {})
        self.assertEqual(import_violations("core/x.py", "from yamelias import __version__"), {})

    def test_function_length_limit(self) -> None:
        def method(lines: int) -> str:
            return "class A:\n    def f(self):\n" + "        pass\n" * (lines - 1)

        self.assertEqual(long_functions("x.py", method(MAX_FUNCTION_LINES)), {})
        self.assertEqual(long_functions("x.py", method(101)), {"long x.py A.f": 101})
        # A second function with the same name must not hide the first.
        self.assertEqual(long_functions("x.py", method(101) + method(2)), {"long x.py A.f": 101})

    def test_baseline_growth_is_found(self) -> None:
        old = {"long a f": 150}
        self.assertEqual(grown({"long a f": 140}, old), [])
        self.assertEqual(grown({"long a f": 151}, old), ["long a f = 151"])
        self.assertEqual(grown({"import a -> b": 0}, old), ["import a -> b = 0"])


if __name__ == "__main__":
    unittest.main()
