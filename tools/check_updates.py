"""Find out which new library versions break yamelias, and which versions still work.

    uv run --no-project tools/check_updates.py            # core steps, a few minutes
    uv run --no-project tools/check_updates.py --full     # also LLM, RAG and the end-to-end test
    uv run --no-project tools/check_updates.py --accept   # --full, then save the new versions if they pass

1. Installs the versions in requirements.txt and runs the tests: they must pass.
2. Installs the newest version of everything and runs the same tests.
3. If something breaks, puts one library at a time back to its tested version to find the cause,
   then looks for the newest version that works.

Every virtual environment is temporary and deleted at the end. Your own .venv and requirements.txt are
not touched (except by --accept). Exit code: 0 nothing breaks, 1 something breaks, 2 the check could not run.
"""

import argparse
import os
import re
import shutil
import subprocess
import sys
import tempfile
import tomllib
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
REQUIREMENTS = ROOT / "requirements.txt"
LOGS = ROOT / "experiments" / "updates"
E2E = ROOT / "tests" / "e2e" / "run_e2e.py"  # personal, not in the repository
FULL_EXTRAS = ("optuna", "embeddings", "llm", "rag")
FULL_PACKAGES = ("chromadb", "bitsandbytes")
MODEL = "en-core-web-sm"  # installed from a URL, so it is not in pyproject.toml
PARALLEL = 4
MAX_OLDER_VERSIONS = 6
TEST_TIMEOUT = 1200


class CheckError(Exception):
    """The check itself could not run."""


@dataclass
class Result:
    versions: dict[str, str] = field(default_factory=dict)
    failures: set[str] = field(default_factory=set)
    warnings: set[str] = field(default_factory=set)
    install_error: str = ""


def normalize(name: str) -> str:
    return re.sub(r"[-_.]+", "-", name).lower()


def package_name(requirement: str) -> str:
    return normalize(re.match(r"[A-Za-z0-9._-]+", requirement)[0])


def parse_pins(text: str) -> dict[str, str]:
    """Map each package to its whole requirement line, without local tags such as +cu128."""
    lines = (line.split(" #")[0].strip() for line in text.splitlines())
    return {
        package_name(line): re.sub(r"(==[^+;\s]+)\+\w+", r"\1", line)
        for line in lines
        if line and line[0] not in "#-"
    }


def direct_requirements(full: bool) -> list[str]:
    """Return what pyproject.toml asks for, without building the project."""
    project = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))["project"]
    extras = project["optional-dependencies"]
    names = re.search(r"\[(.*)\]", extras["all"][0])[1].split(",")
    names.remove("mysql")  # no test uses a MySQL server, so its version proves nothing
    wanted = [*names, *(FULL_EXTRAS if full else ())]
    found = [*project["dependencies"], *(req for name in wanted for req in extras[name])]
    return sorted({*found, *(FULL_PACKAGES if full else ())})


def parse_failures(output: str) -> set[str]:
    """Read failed tests (unittest) and failed checks (end-to-end test)."""
    unit = re.findall(r"^(?:ERROR|FAIL): (.+)$", output, re.MULTILINE)
    e2e = re.findall(r"^FAIL  ([\w .-]+(?:: [\w .-]+)?): ", output, re.MULTILINE)
    return {*unit, *(f"end-to-end: {name}" for name in e2e)}


def parse_warnings(output: str) -> set[str]:
    """Read warnings about features that a future version will remove or change."""
    return set(re.findall(r"\b((?:Pending)?(?:Deprecation|Future)Warning: .+)$", output, re.MULTILINE))


def culprits(broken: Result, held: dict[str, Result]) -> dict[str, set[str]]:
    """Map each library to the failures that disappear when it goes back to its tested version."""
    fixes = {
        name: broken.failures - result.failures
        for name, result in held.items()
        if not result.install_error
    }
    return {name: fixed for name, fixed in fixes.items() if fixed}


def below(version: str) -> str:
    """Exclude the whole minor version that failed: 1.10.3 gives <1.10, and 5.0.1 gives <5.0."""
    return "<" + ".".join(version.split(".")[:2])


class Checker:
    def __init__(self, work: Path, python: str, full: bool) -> None:
        self.work, self.python, self.full = work, python, full
        self.pins = parse_pins(REQUIREMENTS.read_text(encoding="utf-8"))
        self.requirements = [*direct_requirements(full), self.pins[MODEL]]

    def uv(self, *args: str) -> subprocess.CompletedProcess[str]:
        return subprocess.run(
            ["uv", *args], cwd=ROOT, capture_output=True, text=True, encoding="utf-8", errors="replace"
        )

    def check(self, label: str, constraints: list[str]) -> Result:
        """Install the requirements under ``constraints`` in a new environment and run the tests."""
        env = self.work / label
        try:
            return self._check(label, env, constraints)
        finally:
            shutil.rmtree(env, ignore_errors=True)  # each one can take several GB; main() reports leftovers

    def _check(self, label: str, env: Path, constraints: list[str]) -> Result:
        limits = self.work / f"{label}.txt"
        limits.write_text("\n".join(constraints), encoding="utf-8")
        created = self.uv("venv", "--python", self.python, str(env))
        if created.returncode:
            return Result(install_error=created.stderr.strip())
        python = str(env / ("Scripts/python.exe" if os.name == "nt" else "bin/python"))
        backend = ["--torch-backend", "auto"] if self.full else []
        install = self.uv(
            "pip", "install", "--directory", str(ROOT), "--python", python, "--upgrade",
            "-c", str(limits), *backend, *self.requirements,
        )  # fmt: skip
        if install.returncode:
            return Result(install_error=install.stderr.strip())
        freeze = self.uv("pip", "freeze", "--directory", str(ROOT), "--python", python)
        if freeze.returncode:
            return Result(install_error=freeze.stderr.strip())
        output, failures = self.run_tests(python)
        LOGS.mkdir(parents=True, exist_ok=True)
        (LOGS / f"{label}.log").write_text(output, encoding="utf-8")
        return Result(parse_pins(freeze.stdout), failures, parse_warnings(output))

    def run_tests(self, python: str) -> tuple[str, set[str]]:
        """Return everything the tests printed, and the names of those that failed."""
        commands = [["-W", "default", "-m", "unittest", "discover", "-s", "tests", "-t", "."]]
        if self.full and E2E.exists():
            commands.append([str(E2E)])
        env = {**os.environ, "PYTHONPATH": "src", "PYTHONUTF8": "1"}
        output, failures = "", set()
        for command in commands:
            name = "end-to-end test" if command[0] == str(E2E) else "unit tests"
            try:
                run = subprocess.run(
                    [python, *command], cwd=ROOT, env=env, timeout=TEST_TIMEOUT,
                    stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                    text=True, encoding="utf-8", errors="replace",
                )  # fmt: skip
            except subprocess.TimeoutExpired:
                failures.add(f"{name} did not finish in {TEST_TIMEOUT} s")
                continue
            output += run.stdout
            if run.returncode:
                stopped = {f"{name} stopped with exit code {run.returncode}"}
                failures |= parse_failures(run.stdout) or stopped
        return output, failures

    def hold_each(self, names: list[str]) -> dict[str, Result]:
        """Test the newest of everything except one library, for every library in ``names``."""
        # The end-to-end test uses the graphics card and one output folder: one at a time.
        with ThreadPoolExecutor(1 if self.full else PARALLEL) as pool:
            results = pool.map(lambda name: self.check(f"hold-{name}", [self.pins[name]]), names)
            return dict(zip(names, results, strict=True))

    def newest_working(self, name: str, version: str, others: set[str]) -> str:
        """Try older versions of one library until only the failures of ``others`` are left."""
        for attempt in range(MAX_OLDER_VERSIONS):
            limit = below(version)
            result = self.check(f"older-{name}-{attempt}", [f"{name}{limit}"])
            if result.install_error:
                break
            pin = result.versions.get(name, "")
            if pin == self.pins[name]:
                break
            if result.failures <= others:
                return f"{pin} works: limit it to {name}{limit}"
            version = pin.partition("==")[2]
        return f"only the tested version is known to work: {self.pins[name]}"


def show(title: str, lines: list[str]) -> None:
    print(f"\n{title}" + "".join(f"\n  {line}" for line in lines or ["none"]), flush=True)


def explain(checker: Checker, newest: Result) -> None:
    """Print which libraries cause the failures and which versions work."""
    direct = {package_name(req) for req in checker.requirements}
    changed = sorted(
        name for name in direct & set(newest.versions) & set(checker.pins)
        if newest.versions[name] != checker.pins[name]
    )  # fmt: skip
    print(f"\nTesting {len(changed)} updated libraries one by one...", flush=True)
    causes = culprits(newest, checker.hold_each(changed))
    for name, fixed in causes.items():
        version = newest.versions[name].partition("==")[2]
        lines = [f"breaks: {test}" for test in sorted(fixed)]
        show(f"CAUSE: {name} {version}", [*lines, checker.newest_working(name, version, newest.failures - fixed)])
    unexplained = newest.failures - set().union(*causes.values())
    if unexplained:
        show("No single direct library explains these (it may be an indirect one, or a combination):", sorted(unexplained))


def accept(pins: dict[str, str]) -> None:
    """Save tested versions, keeping the comments at the top of requirements.txt."""
    text = REQUIREMENTS.read_text(encoding="utf-8")
    header = text[: re.search(r"^[^#\n]", text, re.MULTILINE).start()]
    body = "\n".join(pins[name] for name in sorted(pins))
    REQUIREMENTS.write_text(f"{header}{body}\n", encoding="utf-8", newline="\n")
    print("\nrequirements.txt updated.")


def run(checker: Checker, save: bool) -> int:
    print("Testing the versions in requirements.txt...", flush=True)
    tested = checker.check("tested", list(checker.pins.values()))
    if tested.install_error or tested.failures:
        raise CheckError(tested.install_error or "\n".join(sorted(tested.failures)))
    print("Passed. Testing the newest versions...", flush=True)
    newest = checker.check("newest", [])
    if newest.install_error:
        raise CheckError(newest.install_error)

    updates = [
        f"{checker.pins.get(name, 'new')} -> {pin}"
        for name, pin in sorted(newest.versions.items())
        if pin != checker.pins.get(name)
    ]
    show(f"Updates: {len(updates)}", updates)
    show("New warnings about future changes:", sorted(newest.warnings - tested.warnings))
    if checker.full and not E2E.exists():
        print("\nNo end-to-end test here: LLM and RAG were only tested with stand-ins.")
    if newest.failures:
        show(f"BROKEN with the newest versions: {len(newest.failures)}", sorted(newest.failures))
        explain(checker, newest)
        return 1
    print("\nNothing breaks with the newest versions.")
    if save:
        accept(newest.versions)
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    parser.add_argument("--full", action="store_true", help="include LLM, RAG and the end-to-end test")
    parser.add_argument("--accept", action="store_true", help="--full, and save the versions if they pass")
    parser.add_argument("--python", default="3.13", help="Python version to test with (default: 3.13)")
    args = parser.parse_args()
    if args.accept and not E2E.exists():
        print(f"--accept needs the end-to-end test, which is not here: {E2E}", file=sys.stderr)
        return 2
    with tempfile.TemporaryDirectory(prefix="yamelias_updates_", ignore_cleanup_errors=True) as work:
        try:
            code = run(Checker(Path(work), args.python, args.full or args.accept), args.accept)
        except CheckError as error:
            print(f"\nThe check could not run:\n{error}", file=sys.stderr)
            code = 2
    print(f"\nLogs: {LOGS}")
    if Path(work).exists():
        print(f"Some temporary files could not be deleted, remove them by hand: {work}", file=sys.stderr)
    return code


if __name__ == "__main__":
    raise SystemExit(main())
