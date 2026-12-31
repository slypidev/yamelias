"""Tests for the hub and its outbound workers: pairing, transfers, lost workers, privacy and path safety (T4.2, T4.3).

They use a real server and real workers. Only the capabilities of the workers are made up.
"""

from __future__ import annotations

import hashlib
import http.client
import importlib
import io
import json
import os
import pickle
import sys
import tarfile
import tempfile
import threading
import time
import tomllib
import unittest
from pathlib import Path
from typing import Any
from unittest import mock

import pandas as pd
import yaml
from click.testing import CliRunner

from yamelias.cli import hub as hub_module
from yamelias.cli import worker as worker_module
from yamelias.cli.main import cli
from yamelias.cli.web_server import MonitorServer, resolve_serve_config
from yamelias.cli.worker import HubClient, HubRequestError, OutboundWorker
from yamelias.cli.workflow_runner import run_workflow
from yamelias.core.cache import compute_semantic_cache_key, pack_files, sha256_path, unpack_files
from yamelias.core.errors import YameliasError
from yamelias.core.events import EventLog, read_event_log
from yamelias.core.executor import DispatchRouter, JobSpec
from yamelias.core.inventory import InventoryConfig

TOKEN = "correct-horse-battery-staple"
VERSIONS = {"scikit-learn": "1.7.2", "joblib": "1.5.2"}
HAS_ALL = {"gpu": False, "ram_gb": 8.0, "extras": ["all"], "library_versions": VERSIONS}

PLUGIN = '''
import os
import pickle
import time
from pathlib import Path

from pydantic import BaseModel

from yamelias.core.plugins import PluginSpec
from yamelias.core.registry import PortSpec, StepDescriptor, StepRunResult

SHARED = Path(os.environ.get("HUB_TEST_DIR", "."))


class Config(BaseModel):
    text: str = "hello"
    wait: bool = False


class Bomb:
    def __reduce__(self):
        return (Path.touch, (SHARED / "model_was_loaded",))


def run(ctx):
    if ctx.config.wait:
        (SHARED / "started").write_text(str(os.getpid()), encoding="utf-8")
        deadline = time.monotonic() + 60
        while time.monotonic() < deadline and not (SHARED / "gate").exists():
            time.sleep(0.02)
    given = ctx.inputs.get("data")
    text = ctx.config.text + ("|" + Path(given).read_text(encoding="utf-8") if given else "")
    if ctx.inputs.get("folder"):
        text += "|" + ",".join(sorted(p.name for p in Path(ctx.inputs["folder"]).rglob("*") if p.is_file()))
    (ctx.job_dir / "note.txt").write_text(text, encoding="utf-8")
    folder = ctx.job_dir / "folder"
    (folder / "sub").mkdir(parents=True)
    (folder / "README.md").write_text(text, encoding="utf-8")
    (folder / "sub" / "a.txt").write_text("a", encoding="utf-8")
    (folder / "model.joblib").write_bytes(pickle.dumps(Bomb()))
    return StepRunResult(
        outputs={"note": ctx.job_dir / "note.txt", "folder": folder},
        metrics={"size": len(text)},
        leaderboard_rows=[{"entry_id": "e", "model_id": "m", "primary_metric": "s", "primary_score": 0.5}],
    )


def noter():
    descriptor = StepDescriptor(
        name="noter",
        config_section="noter",
        config_model=Config,
        extras=(),
        inputs=(PortSpec("data", "file", required=False), PortSpec("folder", "model_dir", required=False)),
        outputs=(PortSpec("note", "file"), PortSpec("folder", "model_dir")),
        run_fn=run,
    )
    return PluginSpec(name="noter", kind="step", factory=lambda: descriptor, version="1.0.0")
'''


def tar_bytes(entries: dict[str, bytes], *, links: dict[str, str] | None = None) -> bytes:
    """Build an archive without any of the checks of ``pack_files``."""
    buffer = io.BytesIO()
    with tarfile.open(fileobj=buffer, mode="w") as tar:
        for name, content in entries.items():
            info = tarfile.TarInfo(name)
            info.size = len(content)
            tar.addfile(info, io.BytesIO(content))
        for name, target in (links or {}).items():
            info = tarfile.TarInfo(name)
            info.type, info.linkname = tarfile.SYMTYPE, target
            tar.addfile(info)
    return buffer.getvalue()


def result_bytes(files: dict[str, bytes], **result: Any) -> bytes:
    """Build the archive that a worker sends for a job that worked."""
    summary = {
        "status": "ok",
        "exit_code": 0,
        "duration_seconds": 0.1,
        "outputs": {name.partition(".")[0]: f"yam://job/{name}" for name in files},
        "documents": {},
        "artifacts": {name: hashlib.sha256(content).hexdigest() for name, content in files.items()},
        **result,
    }
    return tar_bytes({"result.json": json.dumps(summary).encode(), **{f"files/{name}": content for name, content in files.items()}})


class RawWorker:
    """A worker that does only what a test tells it to do."""

    def __init__(self, test: HubCase, worker_id: str, token: str, has: dict[str, Any] | None = None) -> None:
        self.test, self.worker_id, self.token = test, worker_id, token
        self.client = HubClient(test.server.url, token)
        self.has = HAS_ALL if has is None else has
        self.client.call("POST", "/api/worker/register", {"capabilities": self.has})

    def poll(self, blobs: tuple[str, ...] = ()) -> dict[str, Any] | None:
        return self.client.call("POST", "/api/worker/poll", {"capabilities": self.has, "blobs": list(blobs)})["job"]

    def wait_for_job(self) -> dict[str, Any]:
        return self.test.wait(self.poll, "a job")

    def beat(self, attempt_id: str, state: str = "running") -> dict[str, Any]:
        return self.client.call("POST", "/api/worker/heartbeat", {"attempt_id": attempt_id, "state": state, "arrived": []})

    def complete(self, attempt_id: str, archive: bytes) -> tuple[int, dict[str, Any]]:
        headers = {
            "Authorization": f"Bearer {self.token}",
            "Content-Type": "application/x-tar",
            "X-Yamelias-SHA256": hashlib.sha256(archive).hexdigest(),
        }
        return self.test.ask("POST", f"/api/worker/jobs/{attempt_id}/complete", archive, headers=headers)


class HubCase(unittest.TestCase):
    lease = 20.0

    def setUp(self) -> None:
        tmp = tempfile.TemporaryDirectory(ignore_cleanup_errors=True)
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name).resolve()
        self.experiments = self.root / "exp"
        self.shared = self.root / "shared"
        site = self.root / "site"
        info = site / "hubtest-1.0.0.dist-info"
        for folder in (self.experiments, self.shared, info):
            folder.mkdir(parents=True)
        (info / "METADATA").write_text("Metadata-Version: 2.1\nName: hubtest\nVersion: 1.0.0\n", encoding="utf-8")
        (info / "entry_points.txt").write_text("[yamelias.plugins]\nnoter = hubtest_steps:noter\n", encoding="utf-8")
        (site / "hubtest_steps.py").write_text(PLUGIN, encoding="utf-8")
        search = os.pathsep.join(filter(None, [str(site), os.environ.get("PYTHONPATH", "")]))
        for patch in (
            mock.patch.dict(os.environ, {"PYTHONPATH": search, "HUB_TEST_DIR": str(self.shared)}),
            mock.patch.object(sys, "path", [str(site), *sys.path]),
            mock.patch.object(sys, "dont_write_bytecode", True),
        ):
            patch.start()
            self.addCleanup(patch.stop)
        self.addCleanup(self.forget)
        self.forget()

    @staticmethod
    def forget() -> None:
        sys.modules.pop("hubtest_steps", None)
        importlib.invalidate_caches()

    def write(self, name: str, content: dict[str, Any]) -> Path:
        path = self.root / name
        path.write_text(yaml.safe_dump(content, sort_keys=False), encoding="utf-8")
        return path

    def workflow(self, jobs: dict[str, Any], **extra: Any) -> Path:
        runtime = {"experiments_dir": str(self.experiments), "device": "cpu", "n_jobs": 1}
        return self.write("wf.yml", {"name": "demo", "runtime": runtime, "plugins": {"enabled": ["noter"]}, "jobs": jobs, **extra})

    def serve(self, workflow: Path | None = None, machines: dict[str, Any] | None = None) -> MonitorServer:
        self.inventory = self.write("inventory.yml", {"machines": machines or {}})
        options = {} if workflow else {"experiments_dir": str(self.experiments)}
        config = resolve_serve_config(
            str(workflow) if workflow else None, port=0, inventory=str(self.inventory), lease_seconds=self.lease, **options
        )
        server = MonitorServer(config, token=TOKEN)
        thread = threading.Thread(target=server.serve_forever, kwargs={"poll_interval": 0.02}, daemon=True)
        thread.start()

        def stop() -> None:
            server.shutdown()
            server.close()
            thread.join(5)

        self.addCleanup(stop)
        self.server, self.hub = server, server.state.hub
        self.admin = HubClient(server.url, TOKEN)
        return server

    def ask(self, method: str, path: str, body: bytes | None = None, *, headers: dict[str, str]) -> tuple[int, dict[str, Any]]:
        connection = http.client.HTTPConnection("127.0.0.1", self.server.server_port, timeout=20)
        try:
            connection.request(method, path, body=body, headers=headers)
            response = connection.getresponse()
            return response.status, json.loads(response.read())
        finally:
            connection.close()

    def pair(self, worker_id: str, **options: Any) -> str:
        minted = self.admin.call("POST", "/api/workers/pair-token", {"worker_id": worker_id, **options})
        return worker_module.pair_worker(self.server.url, minted["pairing_token"], worker_id)["token"]

    def raw_worker(self, worker_id: str, has: dict[str, Any] | None = None, **options: Any) -> RawWorker:
        return RawWorker(self, worker_id, self.pair(worker_id, **options), has)

    def start_worker(self, worker_id: str, has: dict[str, Any] | None = None, **options: Any) -> OutboundWorker:
        worker = OutboundWorker(
            self.server.url,
            self.pair(worker_id, **options),
            state_dir=self.root / worker_id,
            poll_interval=0.05,
            capabilities=HAS_ALL if has is None else has,
        )
        worker.register()
        thread = threading.Thread(target=self._run_worker, args=(worker,), daemon=True)
        thread.start()

        def stop() -> None:
            worker.stop.set()
            thread.join(15)

        self.addCleanup(stop)
        worker.thread = thread
        worker.error = None
        return worker

    @staticmethod
    def _run_worker(worker: OutboundWorker) -> None:
        try:
            worker.run()
        except YameliasError as exc:
            worker.error = exc

    def run_here(self, path: Path, cancel: threading.Event | None = None, **options: Any) -> dict[str, Any]:
        return run_workflow(
            path, inventory=self.server.state.inventory(), backends={"worker": self.hub.executor}, cancel_event=cancel, **options
        )

    def run_aside(self, path: Path, **options: Any) -> tuple[threading.Thread, dict[str, Any]]:
        """Start a run in another thread. Its result is put in the returned dictionary."""
        box: dict[str, Any] = {}
        thread = threading.Thread(target=lambda: box.update(self.run_here(path, **options)), daemon=True)
        thread.start()
        self.addCleanup(thread.join, 30)
        return thread, box

    def wait(self, ready: Any, what: str, seconds: float = 30) -> Any:
        deadline = time.monotonic() + seconds
        while time.monotonic() < deadline:
            if found := ready():
                return found
            time.sleep(0.02)
        self.fail(f"Timed out waiting for {what}.")

    @staticmethod
    def events(run: dict[str, Any], job_id: str) -> list[tuple[str, dict[str, Any]]]:
        return [(e.event, e.data) for e in read_event_log(Path(run["run_dir"]) / "events.jsonl") if e.job_id == job_id]

    def assert_http(self, status: int, code: str, call: Any, *args: Any) -> None:
        with self.assertRaises(HubRequestError) as ctx:
            call(*args)
        self.assertEqual((ctx.exception.http_status, ctx.exception.code), (status, code), str(ctx.exception))


class PairingTests(HubCase):
    def test_a_pairing_token_works_once_and_no_token_is_saved(self) -> None:
        self.serve()
        minted = self.admin.call("POST", "/api/workers/pair-token", {"groups": ["gpu"], "allow_private": True})
        client = HubClient(self.server.url)
        body = {"pairing_token": minted["pairing_token"], "name": "My laptop"}
        paired = client.call("POST", "/api/worker/pair", body)
        self.assertEqual((paired["worker_id"], paired["name"]), ("My-laptop", "My laptop"))
        self.assertGreaterEqual(len(paired["token"]), 43)
        self.assert_http(401, "YAM-SEC-002", client.call, "POST", "/api/worker/pair", {**body, "name": "other"})
        self.assert_http(401, "YAM-SEC-002", client.call, "POST", "/api/worker/pair", {"pairing_token": "guess", "name": "x"})

        text = (self.experiments / ".hub" / "workers.json").read_text(encoding="utf-8")
        saved = json.loads(text)["workers"][0]
        self.assertEqual((saved["groups"], saved["allow_private"], saved["revoked"]), (["gpu"], True, False))
        self.assertEqual(saved["token_sha256"], hashlib.sha256(paired["token"].encode()).hexdigest())
        for secret in (paired["token"], minted["pairing_token"], TOKEN):
            self.assertNotIn(secret, text)

        # The same machine still works after a restart of the hub.
        again = hub_module.WorkerHub(self.experiments / ".hub")
        self.assertEqual(again.authenticate(paired["token"]), "My-laptop")

    def test_two_machines_cannot_share_one_token_even_at_the_same_time(self) -> None:
        self.serve()
        token = self.admin.call("POST", "/api/workers/pair-token", {})["pairing_token"]
        results: list[str] = []

        def redeem(name: str) -> None:
            try:
                results.append(worker_module.pair_worker(self.server.url, token, name)["worker_id"])
            except HubRequestError as exc:
                results.append(str(exc.http_status))

        threads = [threading.Thread(target=redeem, args=(f"pc{n}",)) for n in range(8)]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join()
        self.assertEqual(sorted(results)[:7], ["401"] * 7)
        self.assertEqual(len(self.hub.list_workers()), 1)

    def test_expired_and_invalid_pairings(self) -> None:
        self.serve(machines={"nb": {"kind": "colab_paid"}, "trusted": {"allow_private": True}})
        token = self.admin.call("POST", "/api/workers/pair-token", {"ttl_seconds": 1})["pairing_token"]
        later = time.monotonic() + 2
        with mock.patch.object(hub_module.time, "monotonic", return_value=later):
            with self.assertRaises(hub_module.HubError) as ctx:
                self.hub.pair(token, "late")
        self.assertEqual(ctx.exception.http_status, 401)
        for body in ({"worker_id": "../x"}, {"worker_id": "local"}, {"worker_id": "nb"}, {"groups": [1]}, {"ttl_seconds": 0}, {"token": "x"}):
            with self.subTest(body=body):
                self.assert_http(400, "YAM-CFG-012", self.admin.call, "POST", "/api/workers/pair-token", body)
        self.assertTrue(self.admin.call("POST", "/api/workers/pair-token", {"worker_id": "trusted"})["allow_private"])
        # A machine that chooses the name of a trusted one does not get its trust, and cannot take its place.
        free = self.admin.call("POST", "/api/workers/pair-token", {})["pairing_token"]
        worker_module.pair_worker(self.server.url, free, "trusted")
        self.assertFalse(self.hub.list_workers()[0]["allow_private"])
        self.assertFalse(DispatchRouter(self.server.state.inventory(), backends={"worker": self.hub.executor}).live_inventory().machines["trusted"].allow_private)
        self.assert_http(409, "YAM-CFG-012", self.pair, "Trusted")

    def test_each_token_opens_only_its_own_side(self) -> None:
        self.serve()
        worker = self.raw_worker("pc")
        for method, path in (
            ("GET", "/api/workers"),
            ("GET", "/api/overview"),
            ("POST", "/api/workers/pair-token"),
            ("POST", "/api/workers/pc/rename"),
            ("POST", "/api/workers/pc/revoke"),
            ("POST", "/api/workflows/run"),
        ):
            with self.subTest(path=path):
                self.assert_http(403, "YAM-SEC-002", worker.client.call, method, path)
                self.assert_http(401, "YAM-SEC-002", HubClient(self.server.url).call, method, path)
        for path in ("register", "poll", "heartbeat", "unknown", "jobs/x/complete"):
            with self.subTest(path=path):
                self.assert_http(401, "YAM-SEC-002", self.admin.call, "POST", f"/api/worker/{path}")
        self.assert_http(401, "YAM-SEC-002", self.admin.call, "GET", f"/api/worker/blobs/{'a' * 64}")
        self.assert_http(404, "YAM-CFG-012", worker.client.call, "POST", "/api/worker/plugins")
        self.assert_http(400, "YAM-CFG-012", worker.client.call, "POST", "/api/worker/poll", {"plugins": {"enabled": ["x"]}})
        self.assert_http(400, "YAM-CFG-012", worker.client.call, "POST", "/api/worker/register", {"capabilities": {"allow_private": True}})
        evil = {"Authorization": f"Bearer {worker.token}", "Content-Type": "application/json", "Origin": "https://evil.example"}
        self.assertEqual(self.ask("POST", "/api/worker/poll", b"{}", headers=evil)[0], 403)

    def test_list_rename_and_revoke_from_the_command_line(self) -> None:
        self.serve()

        def run(*args: str, code: int = 0) -> dict[str, Any]:
            result = CliRunner().invoke(cli, ["worker", *args, "--hub", self.server.url, "--json"], env={"YAMELIAS_HUB_TOKEN": TOKEN})
            self.assertEqual(result.exit_code, code, result.output)
            return json.loads(result.stdout)

        minted = run("pair-token", "--worker-id", "pc", "--group", "gpu")
        self.assertEqual((minted["worker_id"], minted["groups"], minted["allow_private"]), ("pc", ["gpu"], False))
        token = run("pair", "--pairing-token", minted["pairing_token"], "--name", "Desktop")["token"]
        self.assertEqual(run("pair", "--pairing-token", minted["pairing_token"], "--name", "x", code=1)["error"]["code"], "YAM-SEC-002")
        self.assertFalse(run("list")["workers"][0]["online"])
        worker = RawWorker(self, "pc", token)
        listed = run("list")["workers"][0]
        self.assertEqual((listed["worker_id"], listed["name"], listed["online"], listed["active_job"]), ("pc", "Desktop", True, None))
        self.assertEqual(listed["capabilities"]["library_versions"], VERSIONS)
        self.assertNotIn("token_sha256", listed)

        self.assertEqual(run("rename", "pc", "Big PC")["worker"]["name"], "Big PC")
        self.assertIsNone(worker.poll(), "A new name does not disconnect the worker.")
        self.assertEqual(run("rename", "ghost", "x", code=1)["error"]["code"], "YAM-DAT-007")
        self.assertTrue(run("revoke", "pc")["worker"]["revoked"])
        self.assert_http(401, "YAM-SEC-002", worker.poll)
        self.assert_http(401, "YAM-SEC-002", worker.beat, "a" * 32)
        self.assertEqual(worker.complete("a" * 32, b"x")[0], 401)
        self.assertEqual((run("list")["workers"][0]["name"], run("list")["workers"][0]["online"]), ("Big PC", False))
        # A revoked machine can be paired again, and its old token stays useless.
        self.pair("pc")
        self.assert_http(401, "YAM-SEC-002", worker.poll)

    def test_start_command(self) -> None:
        self.serve()
        token = self.pair("pc")
        args = ["worker", "start", "--hub", self.server.url, "--state-dir", str(self.root / "state"), "--json"]
        with mock.patch.object(worker_module, "detect_capabilities", return_value=HAS_ALL):
            check = CliRunner().invoke(cli, [*args, "--check"], env={"YAMELIAS_WORKER_TOKEN": token})
            self.assertEqual(check.exit_code, 0, check.output)
            info = json.loads(check.stdout)
            self.assertEqual((info["status"], info["mode"], info["worker_id"]), ("ok", "check", "pc"))
            self.assertNotIn(token, check.output)
            with mock.patch.object(OutboundWorker, "run", side_effect=KeyboardInterrupt):
                started = CliRunner().invoke(cli, [*args, "--token", token])
            self.assertEqual((started.exit_code, json.loads(started.stdout)["mode"]), (0, "worker"), started.output)
            for extra, code in ((["--token", "wrong"], "YAM-SEC-002"), (["--token", token, "--hub", "ftp://x"], "YAM-CFG-012"),
                                (["--token", token, "--hub", "http://127.0.0.1:1"], "YAM-RUN-022")):
                failed = CliRunner().invoke(cli, [*args, *extra])
                self.assertEqual((failed.exit_code, json.loads(failed.stdout)["error"]["code"]), (1, code), failed.output)

    def test_detected_capabilities_fit_the_inventory_and_the_extras(self) -> None:
        found = worker_module.detect_capabilities()
        InventoryConfig.model_validate({"machines": {"pc": {"capabilities": found}}})
        self.assertEqual(found["library_versions"].get("scikit-learn"), importlib.metadata.version("scikit-learn"))
        root = Path(__file__).resolve().parents[2]
        extras = tomllib.loads((root / "pyproject.toml").read_text(encoding="utf-8"))["project"]["optional-dependencies"]
        for extra, packages in worker_module.EXTRA_PACKAGES.items():
            declared = " ".join(extras[extra]).lower()
            for package in packages:
                self.assertIn(package.lower(), declared, extra)

    def test_a_damaged_state_file_is_not_overwritten(self) -> None:
        state = self.root / "state"
        state.mkdir()
        (state / "workers.json").write_text('{"workers": [{"worker_id": "pc"}]}', encoding="utf-8")
        with self.assertRaises(YameliasError) as ctx:
            hub_module.WorkerHub(state)
        self.assertEqual(ctx.exception.code, "YAM-DAT-007")


class LiveWorkerTests(HubCase):
    MACHINES = {"worker-a": {"groups": ["cpu"]}, "worker-b": {"groups": ["big"]}}

    def chain(self, **second: Any) -> Path:
        inputs = {"data": {"from": "one", "output": "note"}, "folder": {"from": "one", "output": "folder"}}
        return self.workflow(
            {
                "one": {"step": "noter", "runs_on": "cpu", "with": {"text": "first"}},
                "two": {"step": "noter", "runs_on": "big", "inputs": inputs, "with": {"text": "second"}, **second},
            }
        )

    def test_two_workers_share_a_workflow_and_files_travel_once(self) -> None:
        self.serve(machines=self.MACHINES)
        a, b = self.start_worker("worker-a"), self.start_worker("worker-b")
        path = self.chain()
        with mock.patch.object(HubClient, "download", autospec=True, side_effect=HubClient.download) as download:
            run = self.run_here(path)
            self.assertEqual(run["run_status"], "ok", run)
            self.assertEqual([run["jobs"][j]["target_machine"] for j in ("one", "two")], ["worker-a", "worker-b"])
            self.assertEqual((a.jobs_done, b.jobs_done, download.call_count), (1, 1, 2))

            one, two = (Path(run["run_dir"]) / "jobs" / name for name in ("one", "two"))
            self.assertEqual((two / "note.txt").read_text(encoding="utf-8"), "second|first|README.md,a.txt,model.joblib")
            self.assertEqual(run["jobs"]["one"]["outputs"], {"note": str(one / "note.txt"), "folder": str(one / "folder")})
            manifest = json.loads((one / "job_manifest.json").read_text(encoding="utf-8"))
            self.assertEqual(manifest["outputs"]["note"], str(one / "note.txt"))
            self.assertEqual(manifest["artifacts"]["note"], sha256_path(one / "note.txt"))
            self.assertEqual(manifest["machine"], "worker-a")

            for output in ("note", "folder"):
                moved = [(e, d) for e, d in self.events(run, "two") if d.get("output") == output]
                expected = {"from_job": "one", "output": output, "machine": "worker-b", "sha256": sha256_path(Path(run["jobs"]["one"]["outputs"][output]))}
                self.assertEqual([e for e, _ in moved], ["arrived_local", "transferring", "arrived"])
                self.assertEqual([d for _, d in moved[1:]], [expected] * 2)
            names = [e for e, _ in self.events(run, "two")]
            self.assertEqual(names[-2:], ["started", "finished"])
            self.assertLess(max(i for i, e in enumerate(names) if e == "arrived"), names.index("started"))

            again = self.run_here(path, use_cache=False)
            self.assertEqual((again["run_status"], download.call_count), ("ok", 2), "Nothing was downloaded again.")
        hits = [d for e, d in self.events(again, "two") if e == "cache_hit"]
        self.assertEqual({(d["from_job"], d["machine"], d["output"]) for d in hits}, {("one", "worker-b", "note"), ("one", "worker-b", "folder")})
        self.assertNotIn("transferring", [e for e, _ in self.events(again, "two")])

        cached = self.run_here(path)
        self.assertEqual({job["status"] for job in cached["jobs"].values()}, {"cached"})
        resumed = self.run_here(path, resume_run_id=run["run_id"])
        self.assertEqual({job["status"] for job in resumed["jobs"].values()}, {"cached"})
        self.assertFalse((self.shared / "model_was_loaded").exists(), "The hub must never load a model.")
        with (one / "folder" / "model.joblib").open("rb") as fh:
            pickle.load(fh)
        self.assertTrue((self.shared / "model_was_loaded").exists(), "The trap works.")
        self.assertEqual(list((self.experiments / ".hub" / "tmp").iterdir()), [])
        self.assertEqual(list(a.work_dir.iterdir()), [])

    def test_a_damaged_blob_is_downloaded_again(self) -> None:
        self.serve(machines=self.MACHINES)
        self.start_worker("worker-a")
        b = self.start_worker("worker-b")
        run = self.run_here(self.chain())
        sha256 = sha256_path(Path(run["run_dir"]) / "jobs" / "one" / "note.txt")
        blob = b.blobs.root / sha256
        blob.unlink()
        blob.write_text("damaged", encoding="utf-8")
        again = self.run_here(self.chain(), use_cache=False)
        self.assertEqual(again["run_status"], "ok", again)
        moved = [e for e, d in self.events(again, "two") if d.get("output") == "note"]
        self.assertEqual(moved, ["arrived_local", "cache_hit", "transferring", "arrived"])
        self.assertTrue((Path(again["run_dir"]) / "jobs" / "two" / "note.txt").read_text(encoding="utf-8").startswith("second|first"))

    def test_a_built_in_step_gives_the_same_files_as_here(self) -> None:
        csv = self.root / "posts.csv"
        pd.DataFrame({"title": ["One", "Two"], "content_text": ["First note.", "Second note."], "label": ["a", "b"]}).to_csv(csv, index=False)
        cleaning = {"filter_language": False, "remove_stopwords": False, "fix_contractions": False, "prepare_dataset": False}
        self.serve(machines={"worker-a": {}})
        self.start_worker("worker-a")
        by_input = {"inputs": {"files": [str(csv)]}, "with": {"config": cleaning}}
        by_setting = {"with": {"datasets": [{"file": str(csv), "config": cleaning}]}}
        for name, job in (("input", by_input), ("setting", by_setting)):
            with self.subTest(name=name):
                runs = [
                    self.run_here(self.workflow({"clean": {"step": "preprocessing", "runs_on": where, **job}}), use_cache=False)
                    for where in ("local", "worker-a")
                ]
                self.assertEqual([run["run_status"] for run in runs], ["ok", "ok"], runs)
                here, there = (Path(run["run_dir"]) / "jobs" / "clean" for run in runs)
                pd.testing.assert_frame_equal(pd.read_parquet(here / "corpus.parquet"), pd.read_parquet(there / "corpus.parquet"))
                self.assertEqual((here / "settings.yml").read_bytes(), (there / "settings.yml").read_bytes())
                self.assertIn(str(csv), yaml.safe_load((there / "settings.yml").read_text(encoding="utf-8"))["preprocessing"]["datasets"][0]["file"])
                manifest = json.loads((there / "job_manifest.json").read_text(encoding="utf-8"))
                self.assertEqual(manifest["artifacts"]["settings"], sha256_path(there / "settings.yml"))

    def test_the_monitor_sends_its_runs_to_the_workers(self) -> None:
        server = self.serve(self.workflow({"one": {"step": "noter", "runs_on": "pool"}}))
        self.start_worker("extra", groups=["pool"])  # it is not in the inventory: its pairing token gave the group
        headers = {"Authorization": f"Bearer {TOKEN}", "Content-Type": "application/json"}
        self.assertEqual(self.ask("POST", "/api/workflows/run", b"{}", headers=headers)[0], 202)
        run_id = server.state.overview()["workflows"][0]["runs"][0]["run_id"]
        self.wait(lambda: not server.state.is_active(server.state.run_dir("demo", run_id)), "the run")
        run = server.state.run_detail("demo", run_id)
        self.assertEqual(run["status"], "ok")
        self.assertIn("extra", (server.state.run_dir("demo", run_id) / "events.jsonl").read_text(encoding="utf-8"))

    def test_a_failed_job_brings_its_error_and_logs(self) -> None:
        self.serve(machines={"worker-a": {}})
        self.start_worker("worker-a")
        run = self.run_here(self.workflow({"clean": {"step": "preprocessing", "runs_on": "worker-a", "inputs": {"files": [str(self.shared / "x.csv")]}}}))
        self.assertEqual(run["jobs"]["clean"]["error"]["code"], "YAM-RUN-013", "The input does not exist here.")
        (self.shared / "x.csv").write_text("a\n1\n", encoding="utf-8")
        run = self.run_here(self.workflow({"clean": {"step": "preprocessing", "runs_on": "worker-a", "inputs": {"files": [str(self.shared / "x.csv")]}}}))
        error = run["jobs"]["clean"]["error"]
        self.assertEqual((run["run_status"], error["code"][:4]), ("failed", "YAM-"))
        self.assertTrue((Path(run["run_dir"]) / "jobs" / "clean" / "stderr.log").is_file())


class GuardTests(HubCase):
    def private_job(self, runs_on: str) -> Path:
        secret = self.root / "secret.txt"
        secret.write_text("secret", encoding="utf-8")
        return self.workflow(
            {
                "one": {"step": "noter", "inputs": {"data": {"path": str(secret), "private": True}}},
                "two": {"step": "noter", "runs_on": runs_on, "inputs": {"data": {"from": "one", "output": "note"}}},
            }
        )

    def test_private_data_only_reaches_trusted_workers(self) -> None:
        group = {"groups": ["pcs"], "allow_private": True}
        self.serve(machines={"open": group, "safe": group})
        # The inventory trusts both, but the pairing of the first one does not.
        untrusted, trusted = self.start_worker("open", allow_private=False), self.start_worker("safe")
        with self.assertRaises(YameliasError) as ctx:
            self.run_here(self.private_job("open"))
        self.assertEqual(ctx.exception.code, "YAM-SEC-001")
        run = self.run_here(self.private_job("pcs"))
        self.assertEqual((run["run_status"], run["jobs"]["two"]["target_machine"]), ("ok", "safe"), run)
        self.assertEqual((untrusted.jobs_done, trusted.jobs_done, untrusted.blobs.names()), (0, 1, []))

    def submit(self, worker_id: str, **spec: Any) -> Any:
        folder = self.root / "job"
        folder.mkdir(exist_ok=True)
        log = EventLog(self.root / "events.jsonl", run_id="r")
        job = JobSpec(job_id="j", step="noter", run_id="r", job_dir=folder, target_machine=worker_id, **spec)
        return self.hub.executor.submit(job, {}, event_log=log)

    def test_the_hub_checks_again_when_a_worker_asks(self) -> None:
        self.serve()
        worker = self.raw_worker("pc", {**HAS_ALL, "extras": ["rag"]})
        for spec, code, word in (
            ({"private": True}, "YAM-SEC-001", "allow_private"),
            ({"required_extras": ("llm",)}, "YAM-CFG-016", "llm"),
            ({"required_versions": {"scikit-learn": "1.6.1"}}, "YAM-CFG-016", "1.6"),
            ({"requires_gpu": True}, "YAM-CFG-016", "GPU"),
        ):
            with self.subTest(spec=spec):
                box: list[Any] = []
                thread = threading.Thread(target=lambda spec=spec, box=box: box.append(self.submit("pc", **spec)))
                thread.start()
                while thread.is_alive():
                    self.assertIsNone(worker.poll())
                    thread.join(0.02)
                self.assertEqual((box[0].status, box[0].error["code"]), ("failed", code))
                self.assertIn(word, box[0].error["cause"])

    def test_incompatible_workers_are_skipped(self) -> None:
        self.serve(machines={name: {"groups": ["pcs"]} for name in ("no-extra", "old", "good")})
        self.raw_worker("no-extra", {**HAS_ALL, "extras": ["rag"]})
        self.raw_worker("old", {**HAS_ALL, "library_versions": {"scikit-learn": "1.6.1"}})
        self.raw_worker("good", {**HAS_ALL, "gpu": True})
        router = DispatchRouter(self.server.state.inventory(), backends={"worker": self.hub.executor})
        needs = {"required_extras": ("classification",), "required_versions": {"scikit-learn": "1.7.0"}}
        chosen = router.assign("pcs", **needs)
        self.assertEqual((chosen.target_machine, chosen.candidate_machines), ("good", ("good",)))
        self.assertEqual(router.assign("pcs", requires_gpu=True).target_machine, "good")
        for name, word in (("no-extra", "classification"), ("old", "1.6")):
            with self.subTest(name=name), self.assertRaises(YameliasError) as ctx:
                router.assign(name, **needs)
            self.assertEqual(ctx.exception.code, "YAM-CFG-016")
            self.assertIn(word, ctx.exception.cause)

    def group_job(self, name: str, *, wait: bool = False) -> Path:
        path = self.workflow({"one": {"step": "noter", "runs_on": "pcs", "with": {"text": name, "wait": wait}}})
        return path.rename(self.root / f"{name}.yml")

    def test_a_group_uses_the_free_worker_while_another_is_busy(self) -> None:
        self.serve(machines={name: {"groups": ["pcs"]} for name in ("a1", "b1")})
        self.start_worker("a1")
        self.start_worker("b1")
        first, first_box = self.run_aside(self.group_job("first", wait=True))
        self.wait((self.shared / "started").exists, "the first job")
        status = self.hub.machine_status("a1")
        self.assertEqual((status.active_jobs, status.queued_jobs, status.is_free), (1, 0, False))
        self.assertTrue(self.hub.machine_status("b1").is_free)

        second, second_box = self.run_aside(self.group_job("second"))
        second.join(30)
        self.assertEqual((second_box["run_status"], second_box["jobs"]["one"]["target_machine"]), ("ok", "b1"), second_box)
        self.assertTrue(first.is_alive(), "The first job still holds a1.")
        (self.shared / "gate").touch()
        first.join(30)
        self.assertEqual((first_box["run_status"], first_box["jobs"]["one"]["target_machine"]), ("ok", "a1"), first_box)
        self.assertTrue(self.hub.machine_status("a1").is_free)

    def test_runs_that_start_together_use_different_workers(self) -> None:
        self.serve(machines={name: {"groups": ["pcs"]} for name in ("a1", "b1")})
        workers = [self.raw_worker(name) for name in ("a1", "b1")]
        chosen, wait_for_machine = threading.Barrier(2), self.hub.wait_for_machine

        def together(*args: Any) -> None:
            chosen.wait(20)  # both have chosen, and none has queued its job
            wait_for_machine(*args)

        with mock.patch.object(self.hub, "wait_for_machine", together):
            for name in ("first", "second"):
                self.run_aside(self.group_job(name))
            jobs = [worker.wait_for_job() for worker in workers]
        self.assertEqual(sorted(job["with_config"]["text"] for job in jobs), ["first", "second"])
        self.assertEqual([self.hub.machine_status(name).load for name in ("a1", "b1")], [1, 1], "A queued job counts once.")
        self.hub.executor.cancel_all()

    def test_a_job_that_is_not_sent_does_not_keep_its_place(self) -> None:
        self.serve(machines={"pc": {"groups": ["pcs"]}})
        self.pair("pc")
        self.hub.wait_seconds = 0.2
        run = self.run_here(self.group_job("lost"))
        self.assertEqual(run["jobs"]["one"]["error"]["code"], "YAM-RUN-020")
        self.assertTrue(self.hub.machine_status("pc").is_free)

    def test_a_busy_worker_is_not_a_reason_to_pay(self) -> None:
        machines = {"pc": {"groups": ["pcs"]}, "paid": {"kind": "colab_paid", "groups": ["pcs"]}}
        self.serve(machines={**machines, "local": {"groups": ["mine"]}})
        self.raw_worker("pc")
        self.run_aside(self.group_job("first"))
        self.wait(lambda: not self.hub.machine_status("pc").is_free, "the first job")
        router = DispatchRouter(self.server.state.inventory(), backends={"worker": self.hub.executor, "colab_paid": mock.Mock(spec=["submit"])})
        self.assertEqual(router.assign("pcs").target_machine, "pc")
        self.hub.executor.cancel_all()

    def test_cache_keys_describe_the_machine_that_runs_the_job(self) -> None:
        self.serve(machines={"pc": {}, "gpu": {}, "unknown": {}})
        self.raw_worker("pc", {**HAS_ALL, "library_versions": {"scikit-learn": "1.6.1", "joblib": "1.5"}})
        self.raw_worker("gpu", {**HAS_ALL, "gpu": True})
        router = DispatchRouter(self.server.state.inventory(), backends={"worker": self.hub.executor})
        self.assertIsNone(router.environment("local", "auto"))
        self.assertFalse(router.environment("unknown", "auto").known)

        def key(name: str) -> str:
            env = router.environment(name, "auto")
            self.assertTrue(env.known)
            return compute_semantic_cache_key(
                step_name="classification", step_version="1", with_config={}, input_digests={}, random_state=1,
                device_class=env.device_class, device_sensitive=True, library_versions=env.library_versions,
            )

        self.assertNotEqual(key("pc"), key("gpu"))
        same = {"device_class": "cuda", "library_versions": {"scikit-learn": "1.7.9", "joblib": "1.5.0"}}
        self.assertEqual(
            key("gpu"),
            compute_semantic_cache_key(
                step_name="classification", step_version="1", with_config={}, input_digests={}, random_state=1, device_sensitive=True, **same
            ),
        )

    def test_local_model_folders_are_not_sent(self) -> None:
        self.serve()
        self.raw_worker("pc")
        folder = self.root / "job"
        folder.mkdir()
        for step, config in (("llm", {"base_model": str(self.shared)}), ("rag", {"embedding": {"model_name": str(self.shared)}})):
            job = JobSpec(job_id="j", step=step, run_id="r", job_dir=folder, target_machine="pc", with_config=config)
            with self.subTest(step=step), self.assertRaises(YameliasError) as ctx:
                self.hub.executor.submit(job, {})
            self.assertEqual(ctx.exception.code, "YAM-CFG-016")

    def test_a_worker_only_gets_the_files_of_its_own_job(self) -> None:
        self.serve(machines={"pc": {}, "other": {}})
        note = self.root / "note.txt"
        note.write_text("mine", encoding="utf-8")
        worker, other = self.raw_worker("pc"), self.raw_worker("other")
        self.run_aside(self.workflow({"one": {"step": "noter", "runs_on": "pc", "inputs": {"data": str(note)}}}))
        job = worker.wait_for_job()
        self.assertNotIn(str(self.root).replace("\\", "\\\\"), json.dumps(job["inputs"]) + json.dumps(job["resolved_inputs"]))
        sha256 = job["inputs"][0]["sha256"]
        self.assertEqual(worker.client.download(sha256, self.root / "got"), sha256)
        for client, name in ((other.client, sha256), (worker.client, "f" * 64), (worker.client, "..%2f..%2fsecret")):
            self.assert_http(404, "YAM-DAT-007", client.download, name, self.root / "no")
        self.assertFalse((self.root / "no").exists())
        self.hub.executor.cancel_all()


class LostWorkerTests(HubCase):
    lease = 1.0

    def pool(self, **job: Any) -> Path:
        return self.workflow({"one": {"step": "noter", "runs_on": "pcs", "retries": 1, "with": {"text": "good"}, **job}})

    def test_a_late_result_cannot_replace_the_new_one(self) -> None:
        self.serve(machines={name: {"groups": ["pcs"]} for name in ("zombie", "healthy")})
        zombie = self.raw_worker("zombie")
        thread, box = self.run_aside(self.pool())
        lost = zombie.wait_for_job()["attempt_id"]
        self.assertFalse(zombie.beat(lost)["cancel"])
        healthy = self.start_worker("healthy")
        thread.join(30)  # the zombie says nothing more
        self.assertEqual((box["run_status"], box["jobs"]["one"]["target_machine"], healthy.jobs_done), ("ok", "healthy", 1), box)

        run_dir = Path(box["run_dir"])
        before = {p: p.read_bytes() for p in self.experiments.rglob("*") if p.is_file() and ".hub" not in p.parts}
        self.assertTrue(zombie.beat(lost)["cancel"])
        status, reply = zombie.complete(lost, result_bytes({"note.txt": b"stale"}))
        self.assertEqual((status, reply["error"]["code"]), (409, "YAM-RUN-021"))
        after = {p: p.read_bytes() for p in self.experiments.rglob("*") if p.is_file() and ".hub" not in p.parts}
        self.assertEqual(before, after)
        self.assertEqual((run_dir / "jobs" / "one" / "note.txt").read_text(encoding="utf-8"), "good")

        events = self.events(box, "one")
        failed = next(d for e, d in events if e == "failed")
        self.assertEqual((failed["reason"], failed["attempt_id"], failed["machine"]), ("worker_lost", lost, "zombie"))
        attempts = [d["attempt_id"] for e, d in events if e == "queued"]
        self.assertEqual((attempts[0], len(set(attempts))), (lost, 2))
        errors = [e.error["code"] for e in read_event_log(run_dir / "events.jsonl") if e.error]
        self.assertEqual(errors, ["YAM-RUN-020"])

    def test_a_late_result_is_refused_while_the_new_attempt_runs(self) -> None:
        self.serve(machines={"pc": {"groups": ["pcs"]}})
        worker = self.raw_worker("pc")
        thread, box = self.run_aside(self.pool())
        old = worker.wait_for_job()["attempt_id"]
        worker.beat(old)
        time.sleep(self.lease + 0.3)
        new = worker.wait_for_job()["attempt_id"]
        self.assertNotEqual(old, new)
        self.assertEqual(worker.complete(old, result_bytes({"note.txt": b"stale"}))[0], 409)
        self.assertEqual(worker.complete(new, result_bytes({"note.txt": b"fresh"}))[0], 200)
        self.assertEqual(worker.complete(new, result_bytes({"note.txt": b"twice"}))[0], 409)
        thread.join(30)
        self.assertEqual(box["run_status"], "ok", box)
        self.assertEqual(Path(box["jobs"]["one"]["outputs"]["note"]).read_text(encoding="utf-8"), "fresh")

    def test_a_lost_lease_without_retries_fails_the_job(self) -> None:
        self.serve(machines={"pc": {"groups": ["pcs"]}})
        worker = self.raw_worker("pc")
        thread, box = self.run_aside(self.pool(retries=0))
        worker.beat(worker.wait_for_job()["attempt_id"])
        thread.join(30)
        self.assertEqual((box["run_status"], box["jobs"]["one"]["error"]["code"]), ("failed", "YAM-RUN-020"))

    def test_heartbeats_keep_a_slow_job_alive(self) -> None:
        self.serve(machines={"pc": {"groups": ["pcs"]}})
        self.start_worker("pc")
        thread, box = self.run_aside(self.pool(retries=0, **{"with": {"wait": True}}))
        self.wait((self.shared / "started").exists, "the job")
        time.sleep(self.lease * 2)
        self.assertTrue(thread.is_alive())
        self.assertEqual(self.hub.list_workers()[0]["active_job"]["job_id"], "one")
        (self.shared / "gate").touch()
        thread.join(30)
        self.assertEqual(box["run_status"], "ok", box)

    def test_an_answer_lost_on_the_way_is_sent_again(self) -> None:
        self.serve(machines={"pc": {"groups": ["pcs"]}})
        worker = self.raw_worker("pc")
        self.run_aside(self.pool(retries=0))
        first = worker.wait_for_job()
        self.assertEqual(worker.poll(), first)
        worker.beat(first["attempt_id"])
        self.assertIsNone(worker.poll(), "A worker that asks again after starting has lost its job.")
        self.assertTrue(worker.beat(first["attempt_id"])["cancel"])

    def test_missing_workers_are_explained(self) -> None:
        self.serve(machines={"pc": {"groups": ["pcs"]}})
        run = self.run_here(self.pool(retries=0))
        self.assertEqual(run["jobs"]["one"]["error"]["code"], "YAM-RUN-019", "Nobody paired it.")
        self.pair("pc")
        self.hub.wait_seconds = 0.2
        run = self.run_here(self.pool(retries=0))
        self.assertEqual(run["jobs"]["one"]["error"]["code"], "YAM-RUN-020", "It never connected.")

    def test_revoking_a_worker_moves_its_job(self) -> None:
        self.lease = 20.0
        self.serve(machines={name: {"groups": ["pcs"]} for name in ("bad", "good")})
        bad = self.raw_worker("bad")
        thread, box = self.run_aside(self.pool())
        attempt_id = bad.wait_for_job()["attempt_id"]
        bad.beat(attempt_id)
        self.start_worker("good")
        self.admin.call("POST", "/api/workers/bad/revoke")
        self.assert_http(401, "YAM-SEC-002", bad.beat, attempt_id)
        self.assertEqual(bad.complete(attempt_id, result_bytes({"note.txt": b"stale"}))[0], 401)
        thread.join(15)
        self.assertEqual((box["run_status"], box["jobs"]["one"]["target_machine"]), ("ok", "good"), box)


class CancelAndSafetyTests(HubCase):
    lease = 3.0

    @staticmethod
    def alive(pid: int) -> bool:
        if sys.platform == "win32":
            import ctypes

            kernel32 = ctypes.windll.kernel32
            handle = kernel32.OpenProcess(0x1000, False, pid)
            if not handle:
                return False
            try:
                code = ctypes.c_ulong()
                return bool(kernel32.GetExitCodeProcess(handle, ctypes.byref(code))) and code.value == 259
            finally:
                kernel32.CloseHandle(handle)
        try:
            os.kill(pid, 0)
        except ProcessLookupError:
            return False
        except PermissionError:
            return True
        stat_path = Path(f"/proc/{pid}/stat")
        if stat_path.exists():
            try:
                state = stat_path.read_text(encoding="utf-8").rpartition(")")[2].split()[0]
                return state != "Z"
            except (OSError, IndexError):
                return False
        return True

    def test_cancelling_a_run_stops_the_process_of_the_worker(self) -> None:
        self.serve(machines={"pc": {}})
        worker = self.start_worker("pc")
        cancel = threading.Event()
        thread, box = self.run_aside(self.workflow({"one": {"step": "noter", "runs_on": "pc", "with": {"wait": True}}}), cancel=cancel)
        started = self.shared / "started"
        self.wait(lambda: started.exists() and started.read_text(encoding="utf-8"), "the job")
        pid = int(started.read_text(encoding="utf-8"))
        self.assertTrue(self.alive(pid))
        cancel.set()
        thread.join(15)
        self.assertEqual((box["run_status"], box["jobs"]["one"]["status"]), ("cancelled", "cancelled"))
        self.wait(lambda: not self.alive(pid), "the process to stop", seconds=15)
        self.wait(lambda: list(worker.work_dir.iterdir()) == [], "the worker to clean up")
        self.assertEqual(worker.jobs_done, 0)
        (self.shared / "gate").touch()
        self.assertEqual(self.run_here(self.workflow({"one": {"step": "noter", "runs_on": "pc"}}))["run_status"], "ok")

    def test_a_revoked_worker_stops_its_process_and_itself(self) -> None:
        self.serve(machines={"pc": {}})
        worker = self.start_worker("pc")
        self.run_aside(self.workflow({"one": {"step": "noter", "runs_on": "pc", "with": {"wait": True}}}))
        started = self.shared / "started"
        self.wait(lambda: started.exists() and started.read_text(encoding="utf-8"), "the job")
        self.hub.revoke("pc")
        self.wait(lambda: not self.alive(int(started.read_text(encoding="utf-8"))), "the process to stop")
        worker.thread.join(10)
        self.assertEqual((worker.thread.is_alive(), worker.error.code), (False, "YAM-SEC-002"))

    def attack(self, worker: RawWorker, archive: bytes) -> tuple[int, dict[str, Any], dict[str, Any]]:
        thread, box = self.run_aside(self.workflow({"one": {"step": "noter", "runs_on": "pc"}}), use_cache=False)
        status, reply = worker.complete(worker.wait_for_job()["attempt_id"], archive)
        thread.join(15)
        return status, reply, box

    def test_unsafe_results_are_refused(self) -> None:
        self.serve(machines={"pc": {}})
        worker = self.raw_worker("pc")
        good = {"note.txt": b"x"}
        bad_names = ("../evil.txt", "a/../../evil.txt", "/evil.txt", "C:/evil.txt", "..\\evil.txt", "a//b", "evil.txt.", "NUL", "a:stream")
        cases: list[tuple[str, bytes, str]] = [(f"name {name}", result_bytes({**good, name: b"evil"}), "YAM-SEC-004") for name in bad_names]
        summary = result_bytes(good)
        with tarfile.open(fileobj=io.BytesIO(summary)) as tar:
            plain = {m.name: tar.extractfile(m).read() for m in tar}
        cases += [
            ("link", tar_bytes(plain, links={"files/link": "../../../.."}), "YAM-SEC-004"),
            ("same name twice", tar_bytes({**plain, "files/NOTE.txt": b"y"}), "YAM-SEC-004"),
            ("output outside", result_bytes(good, outputs={"note": str(self.inventory)}), "YAM-SEC-004"),
            ("output with dots", result_bytes(good, outputs={"note": "yam://job/../../secret"}), "YAM-SEC-004"),
            ("unknown input", result_bytes(good, documents={"a.json": ["yam://input/7"]}), "YAM-SEC-004"),
            ("document outside", result_bytes(good, documents={"../a.json": {}}), "YAM-DAT-007"),
            ("wrong hash", result_bytes(good, artifacts={"note.txt": "0" * 64}), "YAM-DAT-007"),
            ("hidden file", tar_bytes({**plain, "files/extra.txt": b"y"}), "YAM-DAT-007"),
            ("not a tar", b"not a tar" * 200, "YAM-DAT-007"),
        ]
        for name, archive, code in cases:
            with self.subTest(name=name):
                status, reply, run = self.attack(worker, archive)
                self.assertEqual((status, reply["error"]["code"]), (400, code), reply)
                self.assertEqual((run["run_status"], run["jobs"]["one"]["error"]["code"]), ("failed", code))
                self.assertEqual(list((Path(run["run_dir"]) / "jobs" / "one").iterdir()), [], "Nothing was stored.")
        self.assertEqual([p for p in self.root.rglob("*") if "evil" in p.name], [])
        self.assertEqual(self.attack(worker, summary)[0], 200)

    def test_a_damaged_upload_can_be_sent_again(self) -> None:
        self.serve(machines={"pc": {}})
        worker = self.raw_worker("pc")
        thread, box = self.run_aside(self.workflow({"one": {"step": "noter", "runs_on": "pc"}}))
        attempt_id, archive = worker.wait_for_job()["attempt_id"], result_bytes({"note.txt": b"x"})
        headers = {"Authorization": f"Bearer {worker.token}", "X-Yamelias-SHA256": "0" * 64}
        status, reply = self.ask("POST", f"/api/worker/jobs/{attempt_id}/complete", archive, headers=headers)
        self.assertEqual((status, reply["error"]["code"]), (400, "YAM-DAT-007"))
        self.assertEqual(worker.complete(attempt_id, archive)[0], 200)
        thread.join(15)
        self.assertEqual(box["run_status"], "ok")

    def test_the_worker_refuses_unsafe_downloads(self) -> None:
        self.serve(machines={"pc": {}})
        worker = OutboundWorker(self.server.url, self.pair("pc"), state_dir=self.root / "pc", capabilities=HAS_ALL)
        archive = tar_bytes({"../evil.txt": b"evil"})

        def send(client: Any, sha256: str, target: Path) -> str:
            target.write_bytes(archive)
            return hashlib.sha256(archive).hexdigest()

        with mock.patch.object(HubClient, "download", autospec=True, side_effect=send):
            for kind, code in (("dir", "YAM-SEC-004"), ("file", "YAM-DAT-007")):
                with self.subTest(kind=kind), self.assertRaises(YameliasError) as ctx:
                    worker.blobs.fetch(worker.client, "a" * 64, kind)
                self.assertEqual(ctx.exception.code, code)
        self.assertEqual((worker.blobs.names(), list(worker.blobs.root.iterdir())), ([], []))
        self.assertEqual(list(self.root.rglob("evil.txt")), [])

    def test_folders_have_one_hash_and_one_archive_on_every_system(self) -> None:
        folder = self.root / "model"
        (folder / "a").mkdir(parents=True)
        for name in ("b.txt", "README.md", "a/x.txt", "a.txt"):
            (folder / name).write_text(name, encoding="utf-8")
        expected = hashlib.sha256()
        for name in ("README.md", "a.txt", "a/x.txt", "b.txt"):
            expected.update(f"{name}\0{hashlib.sha256(name.encode()).hexdigest()}\n".encode())
        self.assertEqual(sha256_path(folder), expected.hexdigest())
        files = {p.relative_to(folder).as_posix(): p for p in folder.rglob("*") if p.is_file()}
        first = pack_files(self.root / "1.tar", files)
        (folder / "b.txt").touch()
        self.assertEqual(first.read_bytes(), pack_files(self.root / "2.tar", dict(reversed(files.items()))).read_bytes())
        unpack_files(first, self.root / "out")
        self.assertEqual(sha256_path(self.root / "out"), expected.hexdigest())


if __name__ == "__main__":
    unittest.main()
