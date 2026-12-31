"""Tests for jobs on Colab: the hand-over by a person (T4.4) and the paid runtimes (T4.5).

No test talks to Google. The fake ``colab`` command runs the real scripts here, with ``/content`` in a temporary folder.
"""

from __future__ import annotations

import bz2
import gzip
import hashlib
import http.client
import io
import json
import lzma
import os
import re
import stat
import subprocess
import sys
import tarfile
import tempfile
import threading
import time
import tracemalloc
import unittest
import zipfile
from pathlib import Path
from typing import Any
from unittest import mock

import pandas as pd
import yaml
from click.testing import CliRunner

from yamelias.cli import web_state
from yamelias.cli.main import cli
from yamelias.cli.web_server import MonitorServer, resolve_serve_config
from yamelias.cli.web_state import MonitorState
from yamelias.cli.workflow_runner import plan_workflow_run, run_workflow
from yamelias.colab import handover, paid
from yamelias.colab.handover import (
    ColabFreeExecutor,
    build_bundle,
    import_colab_results,
    load_ticket,
    pack_colab_results,
    save_ticket,
    unpack_results,
)
from yamelias.colab.paid import ColabPaidExecutor, run_command
from yamelias.core.cache import unpack_files
from yamelias.core.errors import YameliasError
from yamelias.core.events import EventLog, read_event_log, summarize_run_events
from yamelias.core.executor import JobSpec
from yamelias.core.inventory import InventoryConfig

TOKEN = "correct-horse-battery-staple"
SECRET = "hf_" + "a1B2c3D4e5F6g7H8i9J0"
CLEAN_SETTINGS = {
    "config": {
        "filter_language": False,
        "remove_stopwords": False,
        "fix_contractions": False,
        "prepare_dataset": False,
        "generate_report": True,
    }
}
WORDS = {"a": "goal match team player win", "b": "vote law party senate tax"}


def run_notebook(notebook: dict[str, Any], base: Path) -> None:
    """Run the cells of a notebook here, as Colab does, but without installing libraries again."""
    cells = ["".join(c["source"]) for c in notebook["cells"] if c["cell_type"] == "code" and c["id"] != "install"]
    script = base / "notebook.py"
    script.write_text("\n\n".join(cells), encoding="utf-8")
    done = subprocess.run([sys.executable, str(script)], cwd=base, capture_output=True, text=True, encoding="utf-8")
    assert done.returncode == 0, done.stdout + done.stderr


def sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def results_files(attempt_id: str, job_id: str = "job", **change: Any) -> dict[str, bytes]:
    """Return the content of a small valid archive. ``change`` replaces fields of its manifest."""
    result = {"status": "ok", "outputs": {"report": "report.html"}, "metrics": {"n": 1}, "leaderboard_rows": [{"entry_id": "e"}]}
    files = {"report.html": b"<html></html>", "job_result.json": json.dumps(result).encode()}
    manifest = {"attempt_id": attempt_id, "job_id": job_id, "files": {n: sha(d) for n, d in files.items()}, **change}
    return {**files, "results_manifest.json": json.dumps(manifest).encode()}


def write_tar(path: Path, files: dict[str, bytes], *extra: tarfile.TarInfo) -> Path:
    with tarfile.open(path, "w:gz") as tar:
        for name, data in files.items():
            info = tarfile.TarInfo(name)
            info.size = len(data)
            tar.addfile(info, io.BytesIO(data))
        for info in extra:
            tar.addfile(info)
    return path


def special(name: str, kind: bytes, target: str = "") -> tarfile.TarInfo:
    info = tarfile.TarInfo(name)
    info.type, info.linkname = kind, target
    return info


def write_header_bomb(path: Path, kind: bytes, mib: int = 128, opener: Any = gzip.open) -> Path:
    """Write a small archive with one extended header that declares, and has, ``mib`` MiB of zeros."""
    info = special("x", kind)
    info.size = mib * 1024**2
    with opener(path, "wb") as fh:
        fh.write(info.tobuf(tarfile.USTAR_FORMAT))
        for _ in range(mib):
            fh.write(bytes(1024**2))
        fh.write(tarfile.TarInfo("a").tobuf() + bytes(1024))
    return path


class ColabCase(unittest.TestCase):
    def setUp(self) -> None:
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name).resolve()
        self.csv = self.root / "posts.csv"
        rows = [
            {"title": f"Post {i}", "content_text": f"{WORDS[label]} number {i}", "label": label}
            for i in range(16) for label in WORDS
        ]
        pd.DataFrame(rows).to_csv(self.csv, index=False)

    def write(self, name: str, content: dict[str, Any]) -> Path:
        path = self.root / name
        path.write_text(yaml.safe_dump(content, sort_keys=False), encoding="utf-8")
        return path

    def inventory(self, kind: str = "colab_free", **machine: Any) -> Path:
        return self.write("inventory.yml", {"machines": {"nb": {"kind": kind, **machine}}})

    def workflow(self, jobs: dict[str, Any], **extra: Any) -> Path:
        runtime = {"experiments_dir": str(self.root / "exp"), "n_jobs": 1, "device": "cpu"}
        return self.write("wf.yml", {"name": "demo", "runtime": runtime, "jobs": jobs, **extra})

    def clean_job(self, **extra: Any) -> dict[str, Any]:
        return {"step": "preprocessing", "inputs": {"files": [str(self.csv)]}, "with": CLEAN_SETTINGS, **extra}

    def spec(self, step: str = "preprocessing", **fields: Any) -> JobSpec:
        job_dir = self.root / "exp" / "demo" / "runs" / "run_a" / "jobs" / "job"
        job_dir.mkdir(parents=True, exist_ok=True)
        values = {
            "job_id": "job", "step": step, "run_id": "run_a", "job_dir": job_dir, "with_config": CLEAN_SETTINGS,
            "attempt_id": "a" * 32, "target_machine": "nb", "runs_on": "nb",
        }
        return JobSpec(**{**values, **fields})

    def log_of(self, job: JobSpec) -> EventLog:
        log = EventLog(Path(job.job_dir).parents[1] / "events.jsonl", run_id=job.run_id)
        log.emit("queued", job_id=job.job_id, attempt=job.attempt, step=job.step)
        return log

    def hand_over(self, **fields: Any) -> tuple[JobSpec, Path]:
        """Leave one job waiting for its results, and return it with the folder of its run."""
        job = self.spec(**fields)
        log = self.log_of(job)
        result = ColabFreeExecutor().submit(job, {"files": [str(self.csv)]}, event_log=log)
        self.assertEqual(result.status, "awaiting_handover")
        return job, log.path.parent

    def assert_error(self, code: str, call: Any, *args: Any, words: tuple[str, ...] = (), **kwargs: Any) -> YameliasError:
        with self.assertRaises(YameliasError) as ctx:
            call(*args, **kwargs)
        self.assertEqual(ctx.exception.code, code, str(ctx.exception))
        for word in words:
            self.assertIn(word, str(ctx.exception))
        return ctx.exception

    def cli_json(self, *args: Any, code: int = 0) -> dict[str, Any]:
        result = CliRunner().invoke(cli, [*map(str, args), "--json"])
        self.assertEqual(result.exit_code, code, result.output)
        return json.loads(result.stdout)

    @staticmethod
    def marks(run_dir: Path, name: str) -> list[dict[str, Any]]:
        return [{**e.data, "message": e.message} for e in read_event_log(run_dir / "events.jsonl") if e.status == name]


class BundleTests(ColabCase):
    def test_the_bundle_is_complete_and_names_nothing_of_this_computer(self) -> None:
        settings = {**CLEAN_SETTINGS, "__runtime__": {"experiments_dir": str(self.root)}, "hf_token": SECRET, "nested": [SECRET]}
        settings["url"] = "https://me:pw@example.com/x"
        settings["hf_token_env"] = "MY_TOKEN"
        job, run_dir = self.hand_over(with_config=settings)
        folder = Path(job.job_dir) / "colab_bundle"
        with tarfile.open(Path(job.job_dir) / "colab_bundle.tar.gz") as tar:
            packed = {member.name: tar.extractfile(member).read() for member in tar}
            self.assertEqual({(m.uname, m.gname) for m in tar.getmembers()}, {("", "")})
        self.assertEqual(packed, {f.relative_to(folder).as_posix(): f.read_bytes() for f in folder.rglob("*") if f.is_file()})
        manifest = json.loads(packed["bundle_manifest.json"])
        self.assertEqual(manifest["files"], {n: sha(d) for n, d in packed.items() if n in manifest["files"]})
        request = json.loads(packed["job_request.json"])
        [sent] = request["resolved_inputs"]["files"]
        self.assertEqual(manifest["inputs"][0]["path"], sent)
        self.assertEqual(manifest["inputs"][0]["sha256"], sha(self.csv.read_bytes()))
        self.assertEqual(packed[sent], self.csv.read_bytes())
        self.assertEqual((request["attempt_id"], request["job_id"], request["job_dir"]), (job.attempt_id, "job", "job"))
        self.assertEqual(request["with_config"]["hf_token_env"], "MY_TOKEN")
        for name, data in packed.items():
            for private in (SECRET, "me:pw", str(self.root), self.root.as_posix(), json.dumps(str(self.root))[1:-1]):
                self.assertNotIn(private.encode(), data, name)

    def test_the_notebook_is_valid(self) -> None:
        job, _ = self.hand_over(requires_gpu=True)
        notebook = json.loads((Path(job.job_dir) / "colab_bundle" / "run_job_colab.ipynb").read_text(encoding="utf-8"))
        self.assertEqual((notebook["nbformat"], notebook["nbformat_minor"]), (4, 5))
        ids = [cell["id"] for cell in notebook["cells"]]
        self.assertEqual(len(ids), len(set(ids)))
        for cell in notebook["cells"]:
            self.assertRegex(cell["id"], r"^[a-zA-Z0-9_-]{1,64}$")
            if cell["cell_type"] == "code":
                self.assertEqual((cell["outputs"], cell["execution_count"]), ([], None))
                compile("".join(cell["source"]), cell["id"], "exec")
        text = json.dumps(notebook)
        for word in ("sha256", "yamelias.cli.workflow_worker", "colab_results.tar.gz", "HF_TOKEN", job.attempt_id):
            self.assertIn(word, text)
        self.assertEqual(notebook["metadata"]["accelerator"], "GPU")

    def test_requirements_follow_the_extras(self) -> None:
        plain, llm = handover.bundle_requirements([]), handover.bundle_requirements(["llm"])
        self.assertTrue(any(line.startswith("pandas") for line in plain))
        self.assertFalse(any(line.startswith(("torch", "scikit-learn")) for line in plain))
        self.assertTrue(any(line.startswith("torch") for line in llm))
        self.assertIn("bitsandbytes>=0.44; sys_platform == 'linux'", llm)
        self.assertFalse(any("extra" in line for line in llm))
        self.assertTrue(any(re.fullmatch(r"scikit-learn==\d.*", line) for line in llm), "Models must load here afterwards.")

    def test_what_colab_cannot_run_is_refused(self) -> None:
        self.assert_error("YAM-CFG-016", build_bundle, self.spec("my_plugin_step"), {}, words=("plugin",))
        (self.root / "model").mkdir()
        job = self.spec("llm", with_config={"base_model": str(self.root / "model")})
        self.assert_error("YAM-CFG-016", build_bundle, job, {}, words=("base_model",))
        self.assert_error("YAM-RUN-013", build_bundle, self.spec(), {"files": [str(self.root / "gone.csv")]})

    def test_a_job_that_fails_there_brings_its_error(self) -> None:
        job, run_dir = self.hand_over()
        work = self.root / "work"
        with tarfile.open(Path(job.job_dir) / "colab_bundle.tar.gz") as tar:
            tar.extractall(work, filter="data")
        (work / "job").mkdir()
        (work / "job" / "stderr.log").write_text("CUDA out of memory", encoding="utf-8")
        archive = pack_colab_results(work, self.root / "colab_results.tar.gz")
        done = self.cli_json("colab", "import-results", run_dir, "--job", "job", "--results", archive, code=1)
        self.assertEqual(done["status"], "failed")
        self.assertIn("CUDA out of memory", done["error"]["cause"])
        info = summarize_run_events(run_dir)["jobs"]["job"]
        self.assertEqual((info["status"], info["error"]["code"]), ("failed", "YAM-RUN-000"))
        self.assertEqual((Path(job.job_dir) / "stderr.log").read_text(encoding="utf-8"), "CUDA out of memory")

    def test_cancelled_before_packing(self) -> None:
        cancel = threading.Event()
        cancel.set()
        job = self.spec()
        self.assertEqual(ColabFreeExecutor().submit(job, {}, cancel_event=cancel).status, "cancelled")
        self.assertEqual(list(Path(job.job_dir).iterdir()), [])


class HandoverWorkflowTests(ColabCase):
    def three_jobs(self, **runtime: Any) -> Path:
        train = {
            "step": "classification",
            "runs_on": "nb",
            "retries": 2,
            "inputs": {"data": {"from": "clean", "output": "corpus"}, "cleaned_with": {"from": "clean", "output": "settings"}},
            "with": {
                "test_size": 0.25,
                "balance_strategy": "none",
                "cv": {"method": "stratified_kfold", "parameters": {"n_splits": 2, "shuffle": True}},
                "search": {"method": "grid", "parameters": {"scoring": "f1_macro"}},
                "vectorizers": {"TfidfVectorizer": {"parameters": {"TfidfVectorizer__max_features": [50]}}},
                "models": {"lr": {"name": "LR", "class_name": "LogisticRegression", "parameters": {"clf__C": [1.0]}}},
            },
        }
        reports = [{"from": "clean", "output": "report"}, {"from": "train", "output": "report"}]
        final = {"step": "merge_reports", "inputs": {"reports": reports}}
        return self.workflow({"clean": self.clean_job(), "train": train, "final": final})

    def test_a_person_carries_one_job_to_colab_and_back(self) -> None:
        workflow, inventory = self.three_jobs(), self.inventory()
        first = self.cli_json("run", workflow, "-i", inventory, code=1)
        self.assertNotIn("error", first)
        self.assertEqual((first["status"], first["run_status"]), ("awaiting_handover", "awaiting_handover"))
        self.assertEqual({j: s["status"] for j, s in first["jobs"].items()}, {"clean": "ok", "train": "awaiting_handover", "final": "skipped"})
        run_dir = Path(first["run_dir"]).resolve()
        job_dir = run_dir / "jobs" / "train"
        [ready] = self.marks(run_dir, "handover_ready")
        self.assertEqual(ready["bundle_path"], str(job_dir / "colab_bundle.tar.gz"))
        self.assertEqual(ready["attempt_id"], first["jobs"]["train"]["attempt_id"])
        self.assertIn("import-results", ready["message"])
        status = self.cli_json("status", run_dir)
        self.assertEqual((status["run_status"], status["jobs"]["train"]["status"]), ("awaiting_handover", "awaiting_handover"))
        self.assertEqual((status["counts"]["queued"], status["counts"]["awaiting_handover"]), (0, 1))

        # Resuming too early keeps the bundle that the person may be running now.
        again = self.cli_json("run", workflow, "-i", inventory, "--resume", first["run_id"], code=1)
        self.assertEqual(again["jobs"]["train"]["attempt_id"], ready["attempt_id"])
        preview = self.cli_json("run", workflow, "-i", inventory, "--resume", first["run_id"], "--check")
        self.assertEqual({j["job_id"]: j["action"] for j in preview["jobs"]}["train"], "awaiting_handover")

        colab = self.root / "colab"
        colab.mkdir()
        (colab / "colab_bundle.tar.gz").write_bytes((job_dir / "colab_bundle.tar.gz").read_bytes())
        run_notebook(json.loads((job_dir / "colab_bundle" / ready["notebook"]).read_text(encoding="utf-8")), colab)
        with tarfile.open(colab / "colab_results.tar.gz") as tar:
            texts = b"".join(tar.extractfile(m).read() for m in tar if m.name.endswith((".json", ".yml")))
        self.assertNotIn(b"yamelias_" + ready["attempt_id"][:12].encode(), texts)

        done = self.cli_json("colab", "import-results", run_dir, "--job", "train", "--results", colab / "colab_results.tar.gz")
        self.assertEqual((done["status"], done["job_id"], done["run_id"]), ("ok", "train", first["run_id"]))
        self.assertEqual(Path(done["outputs"]["report"]).parent, job_dir)
        for path in [*done["outputs"]["models"].values(), done["outputs"]["results"], done["outputs"]["settings"]]:
            self.assertTrue(Path(path).is_file(), path)
        manifest = json.loads((job_dir / "job_manifest.json").read_text(encoding="utf-8"))
        self.assertEqual(manifest["outputs"], done["outputs"])
        self.assertEqual(manifest["artifacts"]["best_model"], sha(Path(done["outputs"]["best_model"]).read_bytes()))
        self.assertEqual(Path(manifest["cleaned_with"]), (run_dir / "jobs" / "clean" / "settings.yml"))

        preview = plan_workflow_run(workflow, inventory=inventory, resume_run_id=first["run_id"])
        self.assertEqual({j["job_id"]: j["action"] for j in preview["jobs"]}["train"], "cached")
        last = self.cli_json("run", workflow, "-i", inventory, "--resume", first["run_id"])
        self.assertEqual({j: s["status"] for j, s in last["jobs"].items()}, {"clean": "cached", "train": "cached", "final": "ok"})
        self.assertEqual(last["jobs"]["train"]["outputs"], done["outputs"])
        self.assertIn("train", Path(last["leaderboard"]).read_text(encoding="utf-8"))
        self.assertEqual(summarize_run_events(run_dir)["status"], "ok")
        self.assertEqual(self.cli_json("colab", "import-results", run_dir, "--job", "train", "--results", colab / "colab_results.tar.gz", code=1)["error"]["code"], "YAM-RUN-021")

    def test_a_cacheable_result_is_stored_for_other_runs(self) -> None:
        workflow, inventory = self.workflow({"job": self.clean_job(runs_on="nb")}), self.inventory()
        first = run_workflow(workflow, inventory=inventory)
        ticket = load_ticket(Path(first["run_dir"]) / "jobs" / "job")
        self.assertTrue(ticket.cache_key and ticket.use_cache)
        files = results_files(ticket.attempt_id)
        import_colab_results(first["run_dir"], "job", write_tar(self.root / "r.tar.gz", files))
        second = run_workflow(workflow, inventory=inventory)
        self.assertNotEqual(second["run_id"], first["run_id"])
        self.assertEqual((second["run_status"], second["jobs"]["job"]["status"]), ("ok", "cached"))

    def test_changed_settings_need_a_new_bundle(self) -> None:
        inventory = self.inventory()
        first = run_workflow(self.workflow({"job": self.clean_job(runs_on="nb")}), inventory=inventory)
        settings = {"config": {**CLEAN_SETTINGS["config"], "lowercase": False}}
        changed = self.workflow({"job": self.clean_job(runs_on="nb") | {"with": settings}})
        second = run_workflow(changed, inventory=inventory, resume_run_id=first["run_id"])
        self.assertNotEqual(second["jobs"]["job"]["attempt_id"], first["jobs"]["job"]["attempt_id"])
        old = write_tar(self.root / "old.tar.gz", results_files(first["jobs"]["job"]["attempt_id"]))
        self.assert_error("YAM-RUN-021", import_colab_results, first["run_dir"], "job", old, words=("another attempt",))

    def test_a_pending_job_can_move_to_another_machine(self) -> None:
        first = run_workflow(self.workflow({"job": self.clean_job(runs_on="nb")}), inventory=self.inventory())
        here = self.workflow({"job": self.clean_job(runs_on="local")})
        second = run_workflow(here, inventory=self.inventory(), resume_run_id=first["run_id"])
        self.assertEqual((second["run_status"], second["jobs"]["job"]["status"]), ("ok", "ok"))

    def test_nothing_is_saved_while_a_job_waits(self) -> None:
        save = {"corpus": {"from": "clean", "output": "corpus", "to": "disk"}}
        other = {"config": {**CLEAN_SETTINGS["config"], "lowercase": False}}
        jobs = {"clean": self.clean_job(), "job": self.clean_job(runs_on="nb") | {"with": other}}
        workflow = self.workflow(jobs, save=save, storage_roots={"disk": {"path": str(self.root / "disk")}})
        run = run_workflow(workflow, inventory=self.inventory())
        self.assertEqual((run["run_status"], run["saved"]), ("awaiting_handover", {}))
        self.assertFalse((self.root / "disk").exists())

    def test_private_data_needs_permission(self) -> None:
        job = self.clean_job(runs_on="nb")
        job["inputs"] = {"files": [{"path": str(self.csv), "private": True}]}
        self.assert_error("YAM-SEC-001", run_workflow, self.workflow({"job": job}), inventory=self.inventory())


class ImportSafetyTests(ColabCase):
    def setUp(self) -> None:
        super().setUp()
        self.job, self.run_dir = self.hand_over()
        self.job_dir = Path(self.job.job_dir)
        self.good = results_files(self.job.attempt_id)
        self.before = self.snapshot()

    def snapshot(self) -> dict[str, bytes]:
        return {p.relative_to(self.root).as_posix(): p.read_bytes() for p in self.root.rglob("*") if p.is_file() and p.name != "bad"}

    def assert_refused(self, code: str, archive: Path, *words: str) -> None:
        self.assert_error(code, import_colab_results, self.run_dir, "job", archive, words=words)
        self.assertEqual(self.snapshot(), self.before, "A refused archive changes nothing.")

    def test_unsafe_tar_entries(self) -> None:
        names = ("../evil.txt", "/evil.txt", "a/../../evil.txt", "C:/evil.txt", "a\\..\\evil.txt", "./x", "nul.txt", "REPORT.html")
        for name in (*names, "colab_handover.json", "colab_bundle/x", "job_request.json", ".colab_import_x/y"):
            with self.subTest(name=name):
                self.assert_refused("YAM-SEC-004", write_tar(self.root / "bad", {**self.good, name: b"x"}))
        entries = (
            special("link", tarfile.SYMTYPE, "../../secret"),
            special("hard", tarfile.LNKTYPE, "report.html"),
            special("pipe", tarfile.FIFOTYPE),
            special("dev", tarfile.CHRTYPE),
            special("../dir", tarfile.DIRTYPE),
        )
        for entry in entries:
            with self.subTest(entry=entry.name):
                self.assert_refused("YAM-SEC-004", write_tar(self.root / "bad", self.good, entry))

    def test_unsafe_zip_entries(self) -> None:
        for name in ("../evil.txt", "/evil.txt", "a\\..\\..\\evil.txt"):
            with self.subTest(name=name):
                with zipfile.ZipFile(self.root / "bad", "w") as pack:
                    for good, data in self.good.items():
                        pack.writestr(good, data)
                    info = zipfile.ZipInfo("x")
                    info.filename = info.orig_filename = name
                    pack.writestr(info, b"x")
                self.assert_refused("YAM-SEC-004", self.root / "bad")
        with zipfile.ZipFile(self.root / "bad", "w") as pack:
            link = zipfile.ZipInfo("link")
            link.external_attr = (stat.S_IFLNK | 0o777) << 16
            pack.writestr(link, "../../secret")
        self.assert_refused("YAM-SEC-004", self.root / "bad")

    def test_a_good_zip_is_accepted(self) -> None:
        with zipfile.ZipFile(self.root / "bad", "w", zipfile.ZIP_DEFLATED) as pack:
            for name, data in self.good.items():
                pack.writestr(name, data)
        self.assertEqual(import_colab_results(self.run_dir, "job", self.root / "bad").status, "ok")

    def test_oversized_archives(self) -> None:
        archive = write_tar(self.root / "bad", {"a": b"x" * 100, "b": b"x" * 100})
        for limits in ({"max_bytes": 150}, {"max_members": 1}):
            with self.subTest(limits=limits):
                self.assert_error("YAM-SEC-004", unpack_results, archive, self.root / f"out{len(limits)}{list(limits)[0]}", **limits)
        with mock.patch.object(handover, "MAX_RESULTS_BYTES", 10):
            self.assert_error("YAM-SEC-004", import_colab_results, self.run_dir, "job", archive, words=("too large",))

    def refused_cheaply(self, call: Any, *args: Any, **kwargs: Any) -> None:
        tracemalloc.start()
        try:
            self.assert_error("YAM-SEC-004", call, *args, **kwargs)
            peak = tracemalloc.get_traced_memory()[1]
        finally:
            tracemalloc.stop()
        self.assertLess(peak, 8 * 1024**2)

    def test_huge_tar_headers_are_refused_without_loading_them(self) -> None:
        kinds = {"pax": tarfile.XHDTYPE, "global": tarfile.XGLTYPE, "name": tarfile.GNUTYPE_LONGNAME, "link": tarfile.GNUTYPE_LONGLINK}
        for name, kind in kinds.items():
            with self.subTest(kind=name):
                archive = write_header_bomb(self.root / f"{name}.tar.gz", kind)
                self.assertLess(archive.stat().st_size, 1024**2)
                self.refused_cheaply(unpack_results, archive, self.root / f"out_{name}", max_bytes=1024**2)
                plain = write_header_bomb(self.root / f"{name}.tar", kind, mib=16, opener=open)
                self.refused_cheaply(unpack_files, plain, self.root / f"plain_{name}")

    def test_endless_tar_headers_are_refused(self) -> None:
        chain = special("x", tarfile.XHDTYPE).tobuf() * 5000
        (self.root / "chain.tar.gz").write_bytes(gzip.compress(chain))
        self.refused_cheaply(unpack_results, self.root / "chain.tar.gz", self.root / "out")

    def test_a_tar_that_expands_too_much_is_stopped(self) -> None:
        # Content that nobody extracts still has to be expanded to reach the next entry.
        entry = tarfile.TarInfo("big")
        entry.size = 64 * 1024**2
        archive = self.root / "big.tar.gz"
        with gzip.open(archive, "wb") as fh:
            fh.write(entry.tobuf() + bytes(entry.size) + bytes(1024))
        with archive.open("rb") as raw, gzip.GzipFile(fileobj=raw) as source:
            members = handover.untrusted_tar_members(source, max_bytes=1024**2, max_members=4)
            next(members)
            self.refused_cheaply(next, members)

    def test_every_entry_counts(self) -> None:
        folders = [special(f"d{number}", tarfile.DIRTYPE) for number in range(11)]
        archive = write_tar(self.root / "folders.tar.gz", {}, *folders)
        self.assertEqual(unpack_results(archive, self.root / "fits", max_members=11), {})
        self.assert_error("YAM-SEC-004", unpack_results, archive, self.root / "tar", max_members=10, words=("10 entries",))
        with zipfile.ZipFile(self.root / "folders.zip", "w") as pack:
            for folder in folders:
                pack.writestr(f"{folder.name}/", b"")
        self.assert_error("YAM-SEC-004", unpack_results, self.root / "folders.zip", self.root / "zip", max_members=10, words=("10 entries",))
        with tarfile.open(self.root / "files.tar", "w") as tar:
            for number in range(3):
                tar.addfile(tarfile.TarInfo(f"f{number}"))
        self.assertEqual(len(unpack_files(self.root / "files.tar", self.root / "three", max_members=3)), 3)
        self.assert_error("YAM-SEC-004", unpack_files, self.root / "files.tar", self.root / "two", max_members=2)

    def test_every_usual_compression_and_long_names_still_work(self) -> None:
        name = "n" * 101 + "ñ.txt"  # it does not fit in a plain header
        for form in (tarfile.PAX_FORMAT, tarfile.GNU_FORMAT):
            buffer = io.BytesIO()
            with tarfile.open(fileobj=buffer, mode="w", format=form) as tar:
                for path, data in ((name, b"x" * 3000), ("b.txt", b"y")):
                    info = tarfile.TarInfo(path)
                    info.size = len(data)
                    tar.addfile(info, io.BytesIO(data))
            for number, pack in enumerate((bytes, gzip.compress, bz2.compress, lzma.compress)):
                with self.subTest(form=form, number=number):
                    archive = self.root / "good"
                    archive.write_bytes(pack(buffer.getvalue()))
                    found = unpack_results(archive, self.root / f"out_{form}_{number}")
                    self.assertEqual({key: path.read_bytes() for key, path in found.items()}, {name: b"x" * 3000, "b.txt": b"y"})
                    if number:
                        archive.write_bytes(archive.read_bytes()[: archive.stat().st_size // 2])
                        self.assert_error("YAM-DAT-007", unpack_results, archive, self.root / f"cut_{form}_{number}")

    def test_zip_methods_that_expand_without_limit_are_refused(self) -> None:
        for method in (zipfile.ZIP_BZIP2, zipfile.ZIP_LZMA):
            with self.subTest(method=method):
                with zipfile.ZipFile(self.root / "bomb.zip", "w", method) as pack:
                    pack.writestr("a", bytes(32 * 1024**2))
                    pack.getinfo("a").file_size = 10  # a false size passes the limit on the total
                self.refused_cheaply(unpack_results, self.root / "bomb.zip", self.root / f"zip{method}", max_bytes=1024**2)

    def test_damaged_content(self) -> None:
        def with_result(**fields: Any) -> dict[str, bytes]:
            data = json.dumps({"status": "ok", "outputs": {}, **fields}).encode()
            hashes = {"report.html": sha(self.good["report.html"]), "job_result.json": sha(data)}
            return {**results_files(self.job.attempt_id, files=hashes), "job_result.json": data}

        no_manifest = {k: v for k, v in self.good.items() if k != "results_manifest.json"}
        cases = (
            ("YAM-DAT-007", {**self.good, "report.html": b"changed"}, "SHA-256"),
            ("YAM-DAT-007", {**self.good, "extra.txt": b"x"}, "not the ones"),
            ("YAM-DAT-007", no_manifest, "results_manifest.json"),
            ("YAM-DAT-007", with_result(status="great"), "status"),
            ("YAM-DAT-007", with_result(outputs={"report": "gone.html"}), "gone.html"),
            ("YAM-SEC-004", with_result(outputs={"report": str(self.csv)}), ""),
            ("YAM-SEC-004", with_result(outputs={"report": "../../../secret"}), ""),
            ("YAM-RUN-021", results_files("b" * 32), "another attempt"),
            ("YAM-RUN-021", results_files(self.job.attempt_id, job_id="other"), "another job"),
        )
        for code, files, word in cases:
            with self.subTest(code=code, word=word):
                self.assert_refused(code, write_tar(self.root / "bad", files), word)
        (self.root / "bad").write_bytes(b"not an archive")
        self.assert_refused("YAM-DAT-007", self.root / "bad")
        self.assert_refused("YAM-DAT-007", self.root / "missing.tar.gz")

    def test_only_a_waiting_job_of_a_run_accepts_results(self) -> None:
        archive = write_tar(self.root / "bad", self.good)
        self.assert_error("YAM-RUN-021", import_colab_results, self.run_dir, "other", archive)
        self.assert_error("YAM-DAT-007", import_colab_results, self.root, "job", archive)
        self.assert_error("YAM-CFG-015", import_colab_results, self.run_dir, "../job", archive)

    def test_two_imports_at_once_commit_only_once(self) -> None:
        archive = write_tar(self.root / "bad", self.good)
        barrier, outcomes = threading.Barrier(2), []
        check = handover.unpack_results

        def together(*args: Any, **kwargs: Any) -> Any:
            found = check(*args, **kwargs)
            barrier.wait(20)
            return found

        def work() -> None:
            try:
                outcomes.append(import_colab_results(self.run_dir, "job", archive).status)
            except YameliasError as exc:
                outcomes.append(exc.code)

        with mock.patch.object(handover, "unpack_results", together):
            threads = [threading.Thread(target=work) for _ in range(2)]
            for thread in threads:
                thread.start()
            for thread in threads:
                thread.join(30)
        self.assertEqual(sorted(outcomes), ["YAM-RUN-021", "ok"])
        finished = [e for e in read_event_log(self.run_dir / "events.jsonl") if e.event == "finished"]
        self.assertEqual(len(finished), 1)

    def test_a_failed_commit_can_be_tried_again(self) -> None:
        archive = write_tar(self.root / "bad", self.good)
        with mock.patch.object(handover, "commit_results", side_effect=OSError("disk full")), self.assertRaises(OSError):
            import_colab_results(self.run_dir, "job", archive)
        self.assertEqual(import_colab_results(self.run_dir, "job", archive).status, "ok")


class MonitorTests(ColabCase):
    def setUp(self) -> None:
        super().setUp()
        self.job, self.run_dir = self.hand_over()
        self.server = MonitorServer(resolve_serve_config(port=0, experiments_dir=str(self.root / "exp")), token=TOKEN)
        thread = threading.Thread(target=self.server.serve_forever, kwargs={"poll_interval": 0.02}, daemon=True)
        thread.start()
        self.addCleanup(lambda: (self.server.shutdown(), self.server.close(), thread.join(5)))
        self.path = "/api/runs/demo/run_a/jobs/job"
        self.origin = f"http://127.0.0.1:{self.server.server_port}"
        self.cookie = {"Cookie": f"{self.server.cookie_name}={self.server.session}"}
        self.archive = write_tar(self.root / "r.tar.gz", results_files(self.job.attempt_id)).read_bytes()

    def ask(self, method: str, path: str, body: bytes | None = None, headers: dict[str, str] | None = None) -> tuple[int, bytes, Any]:
        connection = http.client.HTTPConnection("127.0.0.1", self.server.server_port, timeout=20)
        try:
            connection.request(method, path, body=body, headers=headers if headers is not None else {"Authorization": f"Bearer {TOKEN}"})
            reply = connection.getresponse()
            return reply.status, reply.read(), reply.headers
        finally:
            connection.close()

    def upload(self, body: bytes | None = None, path: str | None = None, **headers: str) -> tuple[int, dict[str, Any]]:
        sent = {**self.cookie, "Origin": self.origin, "Content-Type": "application/octet-stream"}
        sent |= {name.replace("_", "-"): value for name, value in headers.items()}
        sent = {name: value for name, value in sent.items() if value}
        status, text, _ = self.ask("POST", path or f"{self.path}/colab-results", self.archive if body is None else body, sent)
        return status, json.loads(text)

    def detail(self) -> dict[str, Any]:
        return json.loads(self.ask("GET", "/api/runs/demo/run_a")[1])["run"]

    def test_download_and_upload(self) -> None:
        info = self.detail()["jobs"]["job"]
        self.assertEqual((info["status"], info["colab_bundle_available"]), ("awaiting_handover", True))
        self.assertEqual(self.detail()["reports"], [])
        status, bundle, headers = self.ask("GET", f"{self.path}/colab-bundle", headers=self.cookie)
        self.assertEqual((status, bundle), (200, (Path(self.job.job_dir) / "colab_bundle.tar.gz").read_bytes()))
        self.assertIn("attachment", headers["Content-Disposition"])
        self.assertEqual(headers["X-Content-Type-Options"], "nosniff")
        status, reply = self.upload()
        self.assertEqual((status, reply["job_status"]), (200, "ok"), reply)
        info = self.detail()["jobs"]["job"]
        self.assertEqual(info["status"], "ok")
        self.assertNotIn("colab_bundle_available", info)
        self.assertEqual(self.ask("GET", f"{self.path}/colab-bundle")[0], 404)
        self.assertEqual(self.upload()[0], 409)

    def test_guards(self) -> None:
        self.assertEqual(self.ask("GET", f"{self.path}/colab-bundle", headers={})[0], 401)
        cases = (
            (401, "YAM-SEC-002", {"Cookie": ""}),
            (403, "YAM-SEC-003", {"Origin": "https://evil.example"}),
            (403, "YAM-SEC-003", {"Origin": ""}),
            (403, "YAM-SEC-003", {"Content_Type": "text/plain"}),
            (403, "YAM-SEC-003", {"Content_Type": "multipart/form-data; boundary=x"}),
        )
        for status, code, headers in cases:
            with self.subTest(headers=headers):
                got, reply = self.upload(**headers)
                self.assertEqual((got, reply["error"]["code"]), (status, code))
        for path, status in (("..%2F..", 403), ("%2e%2e", 403), ("unknown", 409)):
            with self.subTest(path=path):
                self.assertEqual(self.upload(path=f"/api/runs/demo/run_a/jobs/{path}/colab-results")[0], status)
                self.assertIn(self.ask("GET", f"/api/runs/demo/run_a/jobs/{path}/colab-bundle")[0], (403, 404))
        with mock.patch("yamelias.cli.web_server.MAX_COLAB_UPLOAD_BYTES", 10):
            self.assertEqual(self.upload()[0], 413)
        self.assertIsNotNone(handover.pending_ticket(Path(self.job.job_dir)))

    def test_bad_archives(self) -> None:
        evil = write_tar(self.root / "e", {**results_files(self.job.attempt_id), "../evil.txt": b"x"}).read_bytes()
        old = write_tar(self.root / "o", results_files("b" * 32)).read_bytes()
        for body, status, code in ((evil, 400, "YAM-SEC-004"), (old, 409, "YAM-RUN-021"), (b"junk", 400, "YAM-DAT-007")):
            with self.subTest(code=code):
                got, reply = self.upload(body)
                self.assertEqual((got, reply["error"]["code"]), (status, code))
        self.assertEqual([p.name for p in Path(self.job.job_dir).iterdir() if p.name.startswith(".")], [])
        self.assertEqual(self.upload()[0], 200)

    def test_the_page_has_the_controls_and_no_inline_code(self) -> None:
        script = (Path(handover.__file__).parents[1] / "cli" / "web_assets" / "app.js").read_text(encoding="utf-8")
        for word in ("colab_bundle_available", "Download Colab bundle", "Upload Colab results", "/colab-bundle", "/colab-results"):
            self.assertIn(word, script)
        self.assertNotRegex(script, r"innerHTML|\bstyle:|\"style\"")


class FakeColab:
    """Stands for the ``colab`` command and one runtime. ``base`` is the ``/content`` of that runtime."""

    def __init__(self, base: Path, *, balance: str = "42.50", gpu: str = "Tesla T4", polls: int = 2) -> None:
        self.base, self.balance, self.gpu, self.polls = base, balance, gpu, polls
        self.calls: list[list[str]] = []
        self.alive = False
        self.crash = False
        self.hooks: dict[str, Any] = {}  # command -> called before it, and its answer replaces the real one

    def count(self, name: str) -> int:
        return sum(call[0] == name for call in self.calls)

    def __call__(self, command: list[str], *, timeout: float, cancel_event: threading.Event | None) -> subprocess.CompletedProcess[str]:
        name, *args = command[1:]
        self.calls.append([name, *args])
        if name in self.hooks and (reply := self.hooks[name]()) is not None:
            return reply
        out = getattr(self, f"_{name}")(args)
        return out if isinstance(out, subprocess.CompletedProcess) else subprocess.CompletedProcess(command, 0, out, "")

    def _usage(self, args: list[str]) -> str:
        return f"Current balance: {self.balance} compute units\nUsage rate: {'2.00' if self.alive else '0.00'}/hr\nActive assignments: 0"

    def _new(self, args: list[str]) -> str:
        self.base.mkdir()
        self.alive = True
        return "[colab] Session READY."

    def _stop(self, args: list[str]) -> Any:
        if not self.alive:
            return subprocess.CompletedProcess([], 1, "", f"[colab] Session '{args[1]}' not found.")
        self.alive = False
        return "[colab] Session terminated."

    def _remote(self, path: str) -> Path:
        assert path.startswith("content/"), path
        return self.base / path.removeprefix("content/")

    def _upload(self, args: list[str]) -> str:
        self._remote(args[3]).write_bytes(Path(args[2]).read_bytes())
        return "[colab] Uploaded"

    def _download(self, args: list[str]) -> str:
        Path(args[3]).write_bytes(self._remote(args[2]).read_bytes())
        return "[colab] Downloaded"

    def _exec(self, args: list[str]) -> Any:
        script = Path(args[args.index("-f") + 1]).read_text(encoding="utf-8")
        if "nvidia-smi" in script:
            return "noise\nYAMELIAS_JSON " + json.dumps({"gpu": self.gpu}) + "\n"
        if "Popen" in script:
            # The driver runs later, when the job has been polled often enough.
            out = self._python(script.replace('[sys.executable, "/content/yamelias_driver.py"]', '[sys.executable, "-c", "0"]') + "\nprocess.wait()")
            self._be_running(True)
            return out
        if self.polls <= 0 and not (self.base / "yamelias_status.json").exists():
            self._be_running(False)
            if not self.crash:
                self._run_driver()
        self.polls -= 1
        return self._python(script)

    def _be_running(self, running: bool) -> None:
        proc = self.base / "proc" / (self.base / "yamelias_pid").read_text()
        proc.mkdir(parents=True, exist_ok=True)
        (proc / "stat").write_text(f"1 (python) {'S' if running else 'Z'} 1")

    def _run_driver(self) -> None:
        job = self.base / "yamelias_job.py"
        job.write_text(job.read_text(encoding="utf-8").replace(handover._INSTALL, "").replace("/content", self.base.as_posix()), encoding="utf-8")
        self._python((self.base / "yamelias_driver.py").read_text(encoding="utf-8"))

    def _python(self, script: str) -> str:
        script = script.replace("/proc/", f"{self.base.as_posix()}/proc/").replace("/content", self.base.as_posix())
        done = subprocess.run([sys.executable, "-c", script], cwd=self.base, capture_output=True, text=True, encoding="utf-8")
        assert done.returncode == 0, done.stderr
        return done.stdout

    def add_checkpoint(self, attempt_id: str, step: int) -> None:
        folder = self.base / f"yamelias_{attempt_id[:12]}" / "job" / "adapter" / f"checkpoint-{step}"
        folder.mkdir(parents=True)
        path = folder / "state.json"
        path.write_text(str(step), encoding="utf-8")
        os.utime(path, (time.time() - 60, time.time() - 60))


class PaidTests(ColabCase):
    def setUp(self) -> None:
        super().setUp()
        self.colab = FakeColab(self.root / "vm")
        self.job = self.spec()
        self.log = self.log_of(self.job)
        self.run_dir = self.log.path.parent
        self.job_dir = Path(self.job.job_dir)

    def executor(self, accelerator: str | None = None, **options: Any) -> ColabPaidExecutor:
        machine = {"kind": "colab_paid", **({"colab_accelerator": accelerator} if accelerator else {})}
        inventory = InventoryConfig.model_validate({"machines": {"nb": machine}})
        values = {"platform": "linux", "runner_fn": self.colab, "poll_seconds": 0, "checkpoint_sync_seconds": 0, **options}
        return ColabPaidExecutor(inventory, **values)

    def submit(self, job: JobSpec | None = None, cancel: threading.Event | None = None, **options: Any) -> Any:
        return self.executor(**options).submit(job or self.job, {"files": [str(self.csv)]}, event_log=self.log, cancel_event=cancel)

    def assert_closed(self, *, stops: int = 1, success: bool = True) -> None:
        self.assertEqual(self.colab.count("stop"), stops)
        self.assertFalse(self.colab.alive)
        [event] = self.marks(self.run_dir, "colab_teardown")
        self.assertIs(event["success"], success)

    def last_event(self) -> Any:
        return read_event_log(self.log.path)[-1]

    # Before spending

    def test_windows_is_refused_before_any_command(self) -> None:
        self.assert_error("YAM-RUN-023", self.submit, platform="win32", words=("WSL", "colab_free"))
        self.assertEqual(self.colab.calls, [])

    def test_no_runtime_without_balance_or_sign_in(self) -> None:
        for balance in ("0.00", "-3.10", "unknown"):
            with self.subTest(balance=balance):
                self.colab.balance = balance
                self.assert_error("YAM-RUN-023", self.submit)
        self.colab.hooks["usage"] = lambda: subprocess.CompletedProcess([], 1, "", "not signed in")
        self.assert_error("YAM-RUN-023", self.submit, words=("not signed in", "colab usage"))
        self.assertEqual({call[0] for call in self.colab.calls}, {"usage"})
        self.assertEqual(self.marks(self.run_dir, "cost_warning"), [])

    def test_a_missing_command_and_an_unknown_gpu_are_explained(self) -> None:
        self.assert_error("YAM-RUN-023", self.submit, runner_fn=run_command, words=("google-colab-cli",), cli_bin="no-such-colab")
        self.assert_error("YAM-RUN-023", self.submit, accelerator="RTX", words=("RTX", "A100"))
        self.assertEqual(self.colab.calls, [])

    def test_a_job_that_cannot_be_packed_costs_nothing(self) -> None:
        self.assert_error("YAM-CFG-016", self.submit, self.spec("my_plugin_step"))
        self.assertEqual(self.colab.count("new"), 0)

    # The whole job

    def test_a_whole_job(self) -> None:
        polled = iter(range(100))
        self.colab.polls = 3

        def poll() -> None:
            step = next(polled) - 2  # after the GPU check and the start
            if step in (0, 1):
                self.colab.add_checkpoint(self.job.attempt_id, step + 1)

        self.colab.hooks["exec"] = poll
        synced = []
        original = paid.store_checkpoint

        def store(archive: Path, job_dir: Path, attempt_id: str) -> int:
            count = original(archive, job_dir, attempt_id)
            synced.append(sorted(p.relative_to(job_dir).as_posix() for p in (job_dir / "checkpoints").rglob("state.json")))
            return count

        with mock.patch.object(paid, "store_checkpoint", store):
            result = self.submit(accelerator="t4")
        self.assertEqual(result.status, "ok", result.error)
        for path in result.outputs.values():
            self.assertEqual(Path(path).parent, self.job_dir)
            self.assertTrue(Path(path).is_file())
        self.assertEqual(synced, [["checkpoints/adapter/checkpoint-1/state.json"], ["checkpoints/adapter/checkpoint-2/state.json"]])
        self.assertTrue((self.job_dir / "checkpoints" / "adapter" / "checkpoint-2" / "state.json").is_file())
        [warning] = self.marks(self.run_dir, "cost_warning")
        self.assertEqual((warning["accelerator"], warning["compute_units_left"]), ("T4", 42.5))
        [ready] = self.marks(self.run_dir, "runtime_ready")
        self.assertEqual((ready["gpu"], ready["usage_rate_per_hour"], ready["hours_left"]), ("Tesla T4", 2.0, 21.2))
        self.assert_closed()
        order = [e.status if e.event == "progress" else e.event for e in read_event_log(self.log.path)]
        wanted = ["queued", "cost_warning", "runtime_ready", "started", "checkpoint_synced", "checkpoint_synced", "colab_teardown", "finished"]
        self.assertEqual(order, wanted)
        self.assertEqual([call[0] for call in self.colab.calls[:3]], ["usage", "new", "exec"])
        session = f"yamelias-{self.job.attempt_id[:12]}"
        self.assertEqual(self.colab.calls[1], ["new", "-s", session, "--gpu", "T4"])
        self.assertEqual(self.colab.calls[-1], ["stop", "-s", session])

    def test_a_job_that_fails_there_is_a_failed_result(self) -> None:
        self.csv.write_text("wrong\n1\n", encoding="utf-8")
        self.colab.polls = 0
        result = self.submit()
        self.assertEqual(result.status, "failed")
        self.assertTrue(result.error["code"].startswith("YAM-"), result.error)
        self.assertEqual(self.last_event().event, "failed")
        self.assert_closed()

    # Whatever happens, the runtime is closed

    def test_the_wrong_gpu(self) -> None:
        for gpu in ("", "Tesla P100-PCIE-16GB"):
            with self.subTest(gpu=gpu):
                self.setUp()
                self.colab.gpu = gpu
                self.assert_error("YAM-RUN-023", self.submit, words=("T4",))
                self.assertEqual(self.colab.count("upload"), 0)
                self.assert_closed()

    def test_colab_gives_no_runtime(self) -> None:
        self.colab.hooks["new"] = lambda: subprocess.CompletedProcess([], 1, "", "503: no capacity")
        self.assert_error("YAM-RUN-023", self.submit, words=("no capacity",))
        self.assert_closed()

    def test_a_crash(self) -> None:
        self.colab.crash, self.colab.polls = True, 1
        self.colab.hooks["exec"] = lambda: None
        self.assert_error("YAM-RUN-000", self.submit, words=("without results",))
        self.assert_closed()

    def test_colab_stops_answering(self) -> None:
        self.colab.hooks["exec"] = lambda: (
            subprocess.CompletedProcess([], 1, "", "connection lost") if self.colab.count("exec") > 2 else None
        )
        self.assert_error("YAM-RUN-020", self.submit, words=("connection lost",))
        self.assert_closed()

    def test_lost_answers_are_tolerated(self) -> None:
        self.colab.polls = 1
        self.colab.hooks["exec"] = lambda: (
            subprocess.CompletedProcess([], 1, "", "blip") if self.colab.count("exec") in (3, 4) else None
        )
        self.assertEqual(self.submit().status, "ok")
        self.assert_closed()

    def test_a_timeout_keeps_the_last_checkpoint(self) -> None:
        self.colab.polls = 10**6
        self.colab.hooks["upload"] = lambda: self.colab.add_checkpoint(self.job.attempt_id, 7)
        result = self.submit(self.spec(timeout_seconds=3), checkpoint_sync_seconds=1000)
        self.assertEqual((result.status, result.error["code"]), ("failed", "YAM-RUN-012"))
        self.assertTrue((self.job_dir / "checkpoints" / "adapter" / "checkpoint-7" / "state.json").is_file())
        self.assert_closed()

    def test_cancelling(self) -> None:
        for command in ("new", "upload", "exec"):
            with self.subTest(command=command):
                self.setUp()
                cancel = threading.Event()
                self.colab.polls = 10**6
                self.colab.hooks[command] = cancel.set
                self.assertEqual(self.submit(cancel=cancel, poll_seconds=30).status, "cancelled")
                self.assertEqual(self.last_event().event, "cancelled")
                self.assert_closed()

    def test_cancelling_wakes_a_waiting_job(self) -> None:
        cancel = threading.Event()
        self.colab.polls = 10**6
        self.colab.hooks["exec"] = lambda: threading.Timer(0.5, cancel.set).start() if self.colab.count("exec") == 2 else None
        started = time.monotonic()
        self.assertEqual(self.submit(cancel=cancel, poll_seconds=60).status, "cancelled")
        self.assertLess(time.monotonic() - started, 20)
        self.assert_closed()

    def test_ctrl_c(self) -> None:
        def interrupt() -> None:
            raise KeyboardInterrupt

        for command in ("upload", "exec", "download"):
            with self.subTest(command=command):
                self.setUp()
                self.colab.polls = 0
                self.colab.hooks[command] = interrupt
                with self.assertRaises(KeyboardInterrupt):
                    self.submit(checkpoint_sync_seconds=1000)
                self.assert_closed()

    def test_ctrl_c_while_closing_does_not_leave_it_open(self) -> None:
        def interrupt_once() -> None:
            if self.colab.count("stop") == 1:
                raise KeyboardInterrupt

        self.colab.gpu = ""
        self.colab.hooks["stop"] = interrupt_once
        with self.assertRaises(KeyboardInterrupt):
            self.submit()
        self.assert_closed(stops=2)

    def test_a_runtime_that_does_not_close_is_reported(self) -> None:
        self.colab.gpu = ""
        self.colab.hooks["stop"] = lambda: subprocess.CompletedProcess([], 1, "", "network error")
        with mock.patch("sys.stderr", new_callable=io.StringIO) as shown:
            self.assert_error("YAM-RUN-023", self.submit)
        self.assertEqual(self.colab.count("stop"), 3)
        self.assertIn("colab sessions", shown.getvalue())
        [event] = self.marks(self.run_dir, "colab_teardown")
        self.assertEqual((event["success"], event["detail"]), (False, "network error"))

    def test_an_unfinished_creation_is_never_called_closed(self) -> None:
        def never_ends() -> None:
            raise subprocess.TimeoutExpired("colab", 1)

        self.colab.hooks["new"] = never_ends
        with mock.patch("sys.stderr", new_callable=io.StringIO):
            self.assert_error("YAM-RUN-023", self.submit)
        self.assertIs(self.marks(self.run_dir, "colab_teardown")[0]["success"], False)

    # Integrity

    def test_results_and_checkpoints_are_not_trusted(self) -> None:
        self.colab.polls = 0
        bad = write_tar(self.root / "bad", results_files("b" * 32)).read_bytes()
        self.colab.hooks["download"] = lambda: (self.colab.base / "colab_results.tar.gz").write_bytes(bad) and None
        self.assert_error("YAM-RUN-021", self.submit, checkpoint_sync_seconds=1000)
        self.assert_closed()
        self.assertFalse((self.job_dir / "report.html").exists())

        archive = self.root / "evil.tar"
        with tarfile.open(archive, "w") as tar:
            info = tarfile.TarInfo("../../evil.txt")
            tar.addfile(info, io.BytesIO(b""))
        (self.job_dir / "checkpoints").mkdir()
        (self.job_dir / "checkpoints" / "old").write_text("old", encoding="utf-8")
        self.assert_error("YAM-SEC-004", paid.store_checkpoint, archive, self.job_dir, "x")
        self.assertEqual([p.name for p in (self.job_dir / "checkpoints").iterdir()], ["old"])
        self.assertEqual([p.name for p in self.job_dir.iterdir() if p.name.startswith(".")], [])


class RunCommandTests(unittest.TestCase):
    """The real runner, with Python in the place of ``colab``."""

    def test_output_and_code(self) -> None:
        code = "import sys; print('out'); print('err', file=sys.stderr); print(repr(sys.stdin.read())); sys.exit(3)"
        done = run_command([sys.executable, "-c", code], timeout=30, cancel_event=None)
        self.assertEqual((done.returncode, done.stdout.split(), done.stderr.split()), (3, ["out", "''"], ["err"]))

    def test_timeout_and_cancel_stop_it(self) -> None:
        sleep = [sys.executable, "-c", "import time; time.sleep(60)"]
        started = time.monotonic()
        with self.assertRaises(subprocess.TimeoutExpired):
            run_command(sleep, timeout=0.5, cancel_event=None)
        cancel = threading.Event()
        threading.Timer(0.5, cancel.set).start()
        with self.assertRaises(paid._Cancelled):
            run_command(sleep, timeout=60, cancel_event=cancel)
        self.assertLess(time.monotonic() - started, 30)

    def test_ctrl_c_waits_only_for_what_must_finish(self) -> None:
        for cancel, finished in ((None, True), (threading.Event(), False)):
            with self.subTest(finished=finished), tempfile.TemporaryDirectory() as folder:
                mark = Path(folder) / "done"
                code = f"import time, pathlib; time.sleep(1); pathlib.Path({str(mark)!r}).touch()"
                real, hit = subprocess.Popen.communicate, []

                def communicate(process: Any, *args: Any, real: Any = real, hit: list[int] = hit, **kwargs: Any) -> Any:
                    if not hit:
                        hit.append(1)
                        raise KeyboardInterrupt
                    return real(process, *args, **kwargs)

                with mock.patch.object(subprocess.Popen, "communicate", communicate), self.assertRaises(KeyboardInterrupt):
                    run_command([sys.executable, "-c", code], timeout=30, cancel_event=cancel)
                self.assertEqual(mark.exists(), finished)


class WiringTests(ColabCase):
    def test_the_inventory_attaches_its_own_kinds(self) -> None:
        workflow = self.workflow({"job": self.clean_job(runs_on="nb")})
        for kind in ("colab_free", "colab_paid"):
            with self.subTest(kind=kind):
                plan = self.cli_json("run", workflow, "-i", self.inventory(kind), "--check")
                checked = self.cli_json("validate", workflow, "-i", self.inventory(kind))["machines"]["job"]
                for job in (plan["jobs"][0], checked):
                    self.assertEqual(job["machine_kind"], kind)
                    self.assertNotIn("no executor", str(job["warnings"]))

    def test_a_paid_job_in_a_workflow(self) -> None:
        colab = FakeColab(self.root / "vm", polls=0)
        inventory = self.inventory("colab_paid", colab_accelerator="A100")
        workflow = self.workflow({"job": self.clean_job(runs_on="nb"), "final": {"step": "merge_reports", "inputs": {"reports": [{"from": "job", "output": "report"}]}}})
        colab.gpu = "NVIDIA A100-SXM4-40GB"
        machines = InventoryConfig.model_validate(yaml.safe_load(inventory.read_text(encoding="utf-8")))
        executor = ColabPaidExecutor(machines, platform="linux", runner_fn=colab, poll_seconds=0)
        run = run_workflow(workflow, inventory=inventory, backends={"colab_paid": executor})
        self.assertEqual((run["run_status"], colab.calls[1][-1]), ("ok", "A100"))
        self.assertFalse(colab.alive)

    def serve_paid(self, colab: FakeColab) -> tuple[MonitorState, Path]:
        """Start a paid run as the web monitor does, with the fake ``colab``."""
        inventory = self.inventory("colab_paid")
        workflow = self.workflow({"job": self.clean_job(runs_on="nb", retries=1)})

        def backends(machines: InventoryConfig) -> dict[str, Any]:
            return {"colab_paid": ColabPaidExecutor(machines, platform="linux", runner_fn=colab, poll_seconds=0)}

        patch = mock.patch.object(web_state, "colab_backends", backends)
        patch.start()
        self.addCleanup(patch.stop)
        state = MonitorState(self.root / "exp", workflow, "demo", inventory_path=inventory)
        return state, self.root / "exp" / "demo" / "runs" / state.start_run()["run_id"]

    def assert_closed_after_stopping(self, colab: FakeColab, state: MonitorState, run_dir: Path, shown: str) -> None:
        self.assertEqual((colab.count("new"), colab.count("stop"), colab.alive), (1, 1, False))
        [event] = self.marks(run_dir, "colab_teardown")
        self.assertIs(event["success"], True)
        self.assertEqual(read_event_log(run_dir / "events.jsonl")[-1].event, "run_cancelled")
        self.assertFalse(state.is_active(run_dir))
        self.assertIn("paid Colab runtime", shown)

    def test_stopping_the_server_waits_for_a_runtime_that_is_being_created(self) -> None:
        colab, creating = FakeColab(self.root / "vm"), threading.Event()

        def slow() -> None:
            creating.set()
            time.sleep(1.5)

        colab.hooks["new"] = slow
        state, run_dir = self.serve_paid(colab)
        self.assertTrue(creating.wait(30))
        with mock.patch("sys.stderr", new_callable=io.StringIO) as shown:
            state.close(timeout=0.5)
        self.assert_closed_after_stopping(colab, state, run_dir, shown.getvalue())

    def test_ctrl_c_again_does_not_leave_a_slow_teardown(self) -> None:
        colab, running = FakeColab(self.root / "vm", polls=10**6), threading.Event()
        colab.hooks.update(upload=running.set, stop=lambda: time.sleep(1.5))
        state, run_dir = self.serve_paid(colab)
        self.assertTrue(running.wait(30))
        [run] = state._active.values()
        join, interrupted = run.thread.join, []

        def interrupt_once(timeout: float | None = None) -> None:
            if not interrupted:
                interrupted.append(1)
                raise KeyboardInterrupt
            join(timeout)

        with mock.patch.object(run.thread, "join", interrupt_once), mock.patch("sys.stderr", new_callable=io.StringIO) as shown:
            state.close(timeout=0.1)
        self.assert_closed_after_stopping(colab, state, run_dir, shown.getvalue())
        self.assertEqual(shown.getvalue().count("waiting"), 2)

    def test_a_refused_paid_job_fails_alone_and_does_not_spend(self) -> None:
        with mock.patch.object(paid.sys, "platform", "win32"):
            run = run_workflow(self.workflow({"job": self.clean_job(runs_on="nb")}), inventory=self.inventory("colab_paid"))
        self.assertEqual((run["run_status"], run["jobs"]["job"]["error"]["code"]), ("failed", "YAM-RUN-023"))

    def test_a_retry_keeps_paid_checkpoints(self) -> None:
        colab = FakeColab(self.root / "vm", polls=1)
        colab.crash = True
        attempts: list[str] = []

        def on_upload() -> None:
            attempts.append(colab.calls[-1][2].removeprefix("yamelias-"))
            colab.add_checkpoint(attempts[-1], 5)

        def no_second() -> Any:
            return subprocess.CompletedProcess([], 1, "", "no capacity") if colab.count("new") > 1 else None

        colab.hooks.update(upload=on_upload, new=no_second)
        executor = ColabPaidExecutor(platform="linux", runner_fn=colab, poll_seconds=0, checkpoint_sync_seconds=0)
        workflow = self.workflow({"job": self.clean_job(runs_on="nb", retries=1)})
        run = run_workflow(workflow, inventory=self.inventory("colab_paid"), backends={"colab_paid": executor})
        self.assertEqual((run["run_status"], colab.count("new")), ("failed", 2))
        self.assertTrue((Path(run["run_dir"]) / "jobs" / "job" / "checkpoints" / "adapter" / "checkpoint-5" / "state.json").is_file())

    def test_a_ticket_survives_a_round_trip(self) -> None:
        job, _ = self.hand_over()
        ticket = load_ticket(Path(job.job_dir))
        save_ticket(Path(job.job_dir), ticket)
        self.assertEqual(load_ticket(Path(job.job_dir)), ticket)


if __name__ == "__main__":
    unittest.main()
