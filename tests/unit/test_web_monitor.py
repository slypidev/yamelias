"""Tests for the web monitor (`yamelias serve`): access, path safety, the DAG, live runs and actions (T3.1)."""

from __future__ import annotations

import http.client
import importlib
import json
import os
import re
import subprocess
import sys
import tempfile
import textwrap
import threading
import time
import unittest
from importlib.resources import files
from pathlib import Path
from typing import Any
from unittest import mock
from urllib.parse import quote

import yaml
from click.testing import CliRunner

from yamelias.cli import web_state
from yamelias.cli.main import cli
from yamelias.cli.web_server import REPORT_CSP, MonitorServer, resolve_serve_config
from yamelias.core.errors import ConfigError, StepExecutionError
from yamelias.core.events import EventLog, summarize_run_events

TOKEN = "correct-horse-battery-staple"
EVIL = "https://evil.example"

PLUGIN = '''
import os
import time
from pathlib import Path

from pydantic import BaseModel

from yamelias.core.plugins import PluginSpec
from yamelias.core.registry import PortSpec, StepDescriptor, StepRunResult


class Config(BaseModel):
    seconds: float = 0
    fail: bool = False


def run(ctx):
    print("hello from " + ctx.job_id, flush=True)
    wait_for = os.environ.get("WEB_TEST_GATE")
    deadline = time.monotonic() + ctx.config.seconds
    while time.monotonic() < deadline and not (wait_for and Path(wait_for).exists()):
        time.sleep(0.02)
    if ctx.config.fail:
        raise ValueError("bad column")
    (ctx.job_dir / "report.html").write_text("<html><body>report</body></html>", encoding="utf-8")
    (ctx.job_dir / "table.csv").write_text("a\\n1\\n", encoding="utf-8")
    row = {"entry_id": "e", "model_id": "m", "primary_metric": "score", "primary_score": 0.5}
    return StepRunResult(
        outputs={"report": ctx.job_dir / "report.html", "table": ctx.job_dir / "table.csv"}, leaderboard_rows=[row]
    )


def waiter():
    descriptor = StepDescriptor(
        name="waiter",
        config_section="waiter",
        config_model=Config,
        extras=(),
        inputs=(PortSpec("data", "file", required=False),),
        outputs=(PortSpec("report", "html_report"), PortSpec("table", "table")),
        run_fn=run,
    )
    return PluginSpec(name="waiter", kind="step", factory=lambda: descriptor, version="1.0.0")
'''


class Reply:
    def __init__(self, response: http.client.HTTPResponse) -> None:
        self.status = response.status
        self.headers = response.headers
        self.text = response.read().decode("utf-8")

    @property
    def json(self) -> dict[str, Any]:
        return json.loads(self.text)


def link_folder(link: Path, target: Path) -> None:
    """Link a folder. Windows allows junctions to everybody, and symbolic links only to some."""
    if os.name == "nt":
        subprocess.run(["cmd", "/c", "mklink", "/J", str(link), str(target)], check=True, capture_output=True)
    else:
        link.symlink_to(target, target_is_directory=True)


class MonitorCase(unittest.TestCase):
    def setUp(self) -> None:
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name).resolve()
        self.experiments = self.root / "exp"
        self.experiments.mkdir()

    def serve(self, workflow: Path | None = None, **options: Any) -> MonitorServer:
        if workflow is None:
            options.setdefault("experiments_dir", str(self.experiments))
        config = resolve_serve_config(str(workflow) if workflow else None, port=0, **options)
        server = MonitorServer(config, token=TOKEN)
        thread = threading.Thread(target=server.serve_forever, kwargs={"poll_interval": 0.02}, daemon=True)
        thread.start()

        def stop() -> None:
            server.shutdown()
            server.close()
            thread.join(5)

        self.addCleanup(stop)
        self.server = server
        return server

    def ask(
        self, method: str, path: str, body: Any = None, *, auth: bool = True, headers: dict[str, str] | None = None
    ) -> Reply:
        sent = {"Authorization": f"Bearer {TOKEN}"} if auth else {}
        if method == "POST":
            sent["Content-Type"] = "application/json"
            body = json.dumps(body or {}) if not isinstance(body, str) else body
        connection = http.client.HTTPConnection("127.0.0.1", self.server.server_port, timeout=20)
        try:
            connection.request(method, path, body=body, headers={**sent, **(headers or {})})
            return Reply(connection.getresponse())
        finally:
            connection.close()

    def get(self, path: str, status: int = 200) -> dict[str, Any]:
        reply = self.ask("GET", path)
        self.assertEqual(reply.status, status, reply.text)
        return reply.json

    def post(self, path: str, body: Any = None, status: int = 202) -> dict[str, Any]:
        reply = self.ask("POST", path, body)
        self.assertEqual(reply.status, status, reply.text)
        return reply.json

    def write(self, name: str, content: dict[str, Any]) -> Path:
        path = self.root / name
        path.write_text(yaml.safe_dump(content, sort_keys=False), encoding="utf-8")
        return path

    def recorded_run(self, workflow: str = "demo", run_id: str = "run_a", *, finished: bool = True) -> tuple[Path, EventLog]:
        """Write a run as the runner does, without running anything."""
        run_dir = self.experiments / workflow / "runs" / run_id
        run_dir.mkdir(parents=True)
        log = EventLog(run_dir / "events.jsonl", run_id=run_id)
        log.emit("run_started", data={"workflow": workflow})
        log.emit("started", job_id="clean", step="preprocessing", attempt=1)
        log.emit("finished", job_id="clean", step="preprocessing", data={"outputs": {}, "duration_seconds": 1.5})
        arrival = {"from_job": "clean", "output": "corpus", "sha256": "ab" * 32}
        log.emit("arrived_local", job_id="bench/train", step="classification", data=arrival)
        log.emit("started", job_id="bench/train", step="classification", attempt=1)
        if finished:
            error = StepExecutionError("YAM-RUN-000", "It broke.", origin="bench/train", hint="Fix it.").to_dict()
            log.emit("failed", job_id="bench/train", step="classification", error=error)
            log.emit("run_failed", status="failed")
        job = run_dir / "jobs" / "bench" / "train"
        job.mkdir(parents=True)
        (job / "stdout.log").write_bytes(b"training\n")
        (job / "stderr.log").write_bytes(b"warning: slow\n")
        (job / "report.html").write_text("<html><script>1</script></html>", encoding="utf-8")
        (job / "notes.txt").write_text("private notes", encoding="utf-8")
        (run_dir / "leaderboard.csv").write_text("job_id,primary_score\nbench/train,0.9\n", encoding="utf-8")
        manifest = {
            "schema_version": "1.0",
            "status": "failed",
            "execution_order": ["clean", "bench/train", "last"],
            "jobs": {
                "clean": {"status": "ok", "step": "preprocessing", "tainted": True},
                "bench/train": {"status": "failed", "step": "classification"},
                "last": {"status": "skipped", "step": "merge_reports", "reason": "upstream failed"},
            },
            "composite_groups": {"bench": ["bench/train"]},
        }
        (run_dir / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
        return run_dir, log


class AccessTests(MonitorCase):
    def setUp(self) -> None:
        super().setUp()
        self.recorded_run()
        self.serve()
        self.origin = f"http://127.0.0.1:{self.server.server_port}"

    def assert_refused(self, reply: Reply, status: int, code: str = "YAM-SEC-003") -> None:
        self.assertEqual(reply.status, status, reply.text)
        self.assertEqual(reply.json["status"], "error")
        self.assertEqual(reply.json["error"]["code"], code)

    def test_other_hosts_need_allow_lan(self) -> None:
        for host in ("0.0.0.0", "::", "192.168.1.5", "example.com", ""):
            with self.subTest(host=host), self.assertRaises(ConfigError) as ctx:
                resolve_serve_config(host=host)
            self.assertEqual(ctx.exception.code, "YAM-SEC-001")
        for host in ("127.0.0.1", "::1", "localhost"):
            resolve_serve_config(host=host)
        resolve_serve_config(host="0.0.0.0", allow_lan=True)

    def test_weak_tokens_are_refused(self) -> None:
        for token, options in (("", {}), ("  ", {}), ("short", {"host": "0.0.0.0", "allow_lan": True})):
            with self.subTest(token=token), self.assertRaises(ConfigError) as ctx:
                resolve_serve_config(token=token, **options)
            self.assertEqual(ctx.exception.code, "YAM-SEC-001")

    def test_data_needs_a_login(self) -> None:
        paths = (
            "/api/overview",
            "/api/workflow",
            "/api/unknown",
            "/api/runs/demo/run_a",
            "/api/runs/demo/run_a/stream",
            "/api/runs/demo/run_a/jobs/clean/logs",
            "/reports/demo/run_a/jobs/bench/train/report.html",
            "/reports/",
        )
        for path in paths:
            for headers in ({}, {"Authorization": "Bearer wrong"}, {"Authorization": "Bearer "}, {"Authorization": TOKEN}):
                with self.subTest(path=path, headers=headers):
                    self.assert_refused(self.ask("GET", path, auth=False, headers=headers), 401, "YAM-SEC-002")
        for path in ("/api/workflows/run", "/api/runs/demo/run_a/cancel", "/api/runs/demo/run_a/resume"):
            with self.subTest(path=path):
                self.assert_refused(self.ask("POST", path, auth=False), 401, "YAM-SEC-002")

    def test_the_page_shows_nothing_before_login(self) -> None:
        reply = self.ask("GET", "/", auth=False)
        self.assertEqual(reply.status, 200)
        for secret in (TOKEN, self.server.session, "demo", "run_a", str(self.root)):
            self.assertNotIn(secret, reply.text)
        self.assertNotIn("Set-Cookie", reply.headers)
        self.assertIn("frame-ancestors 'none'", reply.headers["Content-Security-Policy"])

    def test_the_link_signs_in_and_hides_the_token(self) -> None:
        reply = self.ask("GET", f"/?token={TOKEN}", auth=False)
        self.assertEqual(reply.status, 302)
        self.assertEqual(reply.headers["Location"], "/")
        self.assertEqual(reply.headers["Referrer-Policy"], "no-referrer")
        cookie = reply.headers["Set-Cookie"]
        for flag in ("HttpOnly", "SameSite=Strict", "Path=/"):
            self.assertIn(flag, cookie)
        self.assertNotIn(TOKEN, cookie)
        session = {"Cookie": cookie.partition(";")[0]}
        self.assertEqual(self.ask("GET", "/api/overview", auth=False, headers=session).status, 200)

        for wrong in ("wrong", "", "%ff", "%C3%B1"):
            with self.subTest(wrong=wrong):
                reply = self.ask("GET", f"/?token={wrong}", auth=False)
                self.assertEqual(reply.status, 401)
                self.assertNotIn("Set-Cookie", reply.headers)

    def test_login_form(self) -> None:
        for body in ({"token": "wrong"}, {}, {"token": "\ud800"}):
            with self.subTest(body=body):
                self.assert_refused(self.ask("POST", "/api/auth/login", body, auth=False), 401, "YAM-SEC-002")
        reply = self.ask("POST", "/api/auth/login", {"token": TOKEN}, auth=False, headers={"Origin": self.origin})
        self.assertEqual(reply.status, 200)
        self.assertIn("HttpOnly; SameSite=Strict; Path=/", reply.headers["Set-Cookie"])

    def test_other_sites_are_refused(self) -> None:
        port = self.server.server_port
        for origin in (EVIL, "null", f"http://127.0.0.1:{port + 1}", f"https://127.0.0.1:{port}", f"http://evil.example:{port}"):
            for method, path in (("GET", "/"), ("GET", "/api/overview"), ("POST", "/api/auth/login"), ("OPTIONS", "/api/overview")):
                with self.subTest(origin=origin, path=path):
                    reply = self.ask(method, path, headers={"Origin": origin})
                    self.assert_refused(reply, 403)
                    self.assertNotIn("Access-Control-Allow-Origin", reply.headers)
        for origin in (self.origin, f"http://localhost:{port}"):
            reply = self.ask("GET", "/api/overview", headers={"Origin": origin})
            self.assertEqual(reply.status, 200)
            self.assertNotIn("Access-Control-Allow-Origin", reply.headers)

    def test_a_domain_that_points_here_is_refused(self) -> None:
        port = self.server.server_port
        for host in (f"evil.example:{port}", "127.0.0.1", f"127.0.0.1:{port + 1}", f"user@127.0.0.1:{port}", "[bad"):
            with self.subTest(host=host):
                self.assert_refused(self.ask("GET", "/api/overview", headers={"Host": host}), 403)

    def test_host_names_on_a_network(self) -> None:
        server = self.serve(host="0.0.0.0", allow_lan=True)
        port = server.server_port
        self.assertTrue(server.accepts_host(f"192.168.1.9:{port}"))
        self.assertFalse(server.accepts_host(f"evil.example:{port}"))
        self.assertTrue(server.accepts_origin(f"http://192.168.1.9:{port}", f"192.168.1.9:{port}"))
        self.assertFalse(server.accepts_origin(f"http://192.168.1.66:{port}", f"192.168.1.9:{port}"))

    def test_actions_cannot_be_forged_by_a_form(self) -> None:
        cookie = f"{self.server.cookie_name}={self.server.session}"
        for kind in ("application/x-www-form-urlencoded", "text/plain", "multipart/form-data; boundary=x", ""):
            with self.subTest(kind=kind):
                headers = {"Cookie": cookie, "Content-Type": kind, "Origin": self.origin}
                self.assert_refused(self.ask("POST", "/api/runs/demo/run_a/resume", "a=1", auth=False, headers=headers), 403)
        for headers in ({}, {"Referer": f"{EVIL}/page"}):
            with self.subTest(headers=headers):
                reply = self.ask("POST", "/api/runs/demo/run_a/cancel", auth=False, headers={"Cookie": cookie, **headers})
                self.assert_refused(reply, 403)
        reply = self.ask(
            "POST", "/api/runs/demo/run_a/cancel", auth=False, headers={"Cookie": cookie, "Referer": f"{self.origin}/"}
        )
        self.assertEqual(reply.status, 409, "It passes every guard, but nothing is running.")

    def test_only_known_fields_and_methods_are_accepted(self) -> None:
        self.post("/api/runs/demo/run_a/resume", {"workflow_path": "C:/evil.yml"}, status=400)
        self.post("/api/workflows/run", {"use_cache": "yes"}, status=400)
        self.post("/api/workflows/run", {"plugins": ["evil"]}, status=400)
        self.post("/api/workflows/run", "[1]", status=400)
        self.post("/api/workflows/run", "{", status=400)
        self.post("/api/workflows/run", json.dumps({"x": "a" * 70_000}), status=413)
        for method in ("PUT", "DELETE", "PATCH"):
            self.assertEqual(self.ask(method, "/api/workflow").status, 405)

    def test_paths_cannot_leave_the_run(self) -> None:
        outside = self.root / "outside"
        (outside / "runs" / "run_x").mkdir(parents=True)
        for folder in (outside, outside / "runs" / "run_x"):
            (folder / "secret.html").write_text("SECRET", encoding="utf-8")
            (folder / "stdout.log").write_text("SECRET", encoding="utf-8")
            (folder / "events.jsonl").write_text("", encoding="utf-8")
        run_dir = self.experiments / "demo" / "runs" / "run_a"
        link_folder(run_dir / "jobs" / "link", outside)
        link_folder(self.experiments / "demo" / "runs" / "linked", outside)
        link_folder(self.experiments / "linked", outside)
        drive = quote(str(outside / "secret.html"), safe="")
        paths = (
            "/reports/demo/run_a/../../../../outside/secret.html",
            "/reports/demo/run_a/%2e%2e/%2e%2e/%2e%2e/%2e%2e/outside/secret.html",
            "/reports/demo/run_a/..%2f..%2f..%2f..%2foutside%2fsecret.html",
            "/reports/demo/run_a/..%5c..%5c..%5c..%5coutside%5csecret.html",
            f"/reports/demo/run_a/{drive}",
            f"/reports/demo/run_a//{drive}",
            "/reports/demo/run_a/jobs/link/secret.html",
            "/reports/demo/linked/secret.html",
            "/reports/linked/run_x/secret.html",
            "/reports/%2e%2e/outside/secret.html",
            "/reports/demo/%2e%2e/secret.html",
            "/reports/demo/run_a/jobs/bench/train/report.html%00.html",
            "/api/runs/demo/linked",
            "/api/runs/linked/run_x",
            "/api/runs/%2e%2e/outside",
            "/api/runs/demo/run_a/jobs/link/logs",
            "/api/runs/demo/run_a/jobs/%2e%2e/logs",
            "/api/runs/demo/run_a/jobs/..%2f..%2f..%2f..%2foutside/logs",
            "/api/runs/demo/run_a/jobs/bench%2F..%2Flink/logs",
        )
        for path in paths:
            with self.subTest(path=path):
                reply = self.ask("GET", path)
                self.assertIn(reply.status, {403, 404}, reply.text)
                self.assertNotIn("SECRET", reply.text)
        self.assertEqual([w["name"] for w in self.get("/api/overview")["workflows"]], ["demo"])
        run = self.get("/api/runs/demo/run_a")["run"]
        self.assertEqual([r["path"] for r in run["reports"]], ["jobs/bench/train/report.html"])

    def test_reports_are_isolated(self) -> None:
        reply = self.ask("GET", "/reports/demo/run_a/jobs/bench/train/report.html")
        self.assertEqual((reply.status, reply.text), (200, "<html><script>1</script></html>"))
        self.assertEqual(reply.headers["Content-Security-Policy"], REPORT_CSP)
        self.assertTrue(REPORT_CSP.startswith("sandbox allow-scripts; default-src 'none';"))
        self.assertNotIn("allow-same-origin", REPORT_CSP)
        self.assertEqual(reply.headers["X-Content-Type-Options"], "nosniff")
        self.assertEqual(reply.headers["Referrer-Policy"], "no-referrer")
        for other in ("jobs/bench/train/notes.txt", "events.jsonl", "manifest.json", "missing.html"):
            self.assertEqual(self.ask("GET", f"/reports/demo/run_a/{other}").status, 404)

    def test_page_files(self) -> None:
        assets = files("yamelias.cli.web_assets")
        page, script = (assets.joinpath(name).read_text(encoding="utf-8") for name in ("index.html", "app.js"))
        frames = re.findall(r"<iframe[^>]*>", page + script)
        self.assertTrue(frames)
        for frame in frames:
            self.assertIn('sandbox="allow-scripts"', frame)
        self.assertNotIn("allow-same-origin", page + script)
        self.assertNotIn("innerHTML", script, "Names and errors come from files: write them as text.")
        self.assertNotRegex(page, r"<script(?![^>]*src=)|style=|\son\w+=", "The page policy blocks inline code.")
        for name, kind in (("app.css", "text/css"), ("app.js", "text/javascript")):
            reply = self.ask("GET", f"/assets/{name}", auth=False)
            self.assertEqual(reply.status, 200)
            self.assertTrue(reply.headers["Content-Type"].startswith(kind))
        self.assertEqual(self.ask("GET", "/assets/__init__.py").status, 404)


class ObservabilityTests(MonitorCase):
    def test_workflow_graph(self) -> None:
        (self.root / "a.csv").write_text("content_text,label\nx,y\n", encoding="utf-8")
        self.write(
            "train.yml",
            {
                "inputs": {"data": "dataset"},
                "outputs": {"report": {"from": "merge", "output": "report"}},
                "jobs": {
                    "train": {"step": "classification", "inputs": {"data": {"from": "workflow", "input": "data"}}},
                    "merge": {"step": "merge_reports", "inputs": {"reports": [{"from": "train", "output": "report"}]}},
                },
            },
        )
        corpus = {"from": "clean", "output": "corpus"}
        path = self.write(
            "root.yml",
            {
                "name": "demo",
                "runtime": {"experiments_dir": str(self.experiments)},
                "storage_roots": {"disk": {"path": str(self.root / "saved")}},
                "jobs": {
                    "clean": {"step": "preprocessing", "inputs": {"files": [{"path": str(self.root / "a.csv"), "private": True}]}},
                    "bench": {"workflow": "train.yml", "inputs": {"data": corpus}},
                    "clouds": {"step": "wordclouds", "inputs": {"data": "b.csv"}, "needs": ["bench"]},
                },
                "save": {"corpus": {**corpus, "to": "disk"}},
            },
        )
        self.serve(path)
        graph = self.get("/api/workflow")["workflow"]
        nodes = {node["job_id"]: node for node in graph["nodes"]}
        self.assertEqual(set(nodes), {"clean", "bench/train", "bench/merge", "clouds"})
        self.assertEqual(nodes["bench/train"]["composite_parent"], "bench")
        self.assertIsNone(nodes["clean"]["composite_parent"])
        self.assertEqual([nodes[j]["private"] for j in ("clean", "bench/train")], [True, False])
        self.assertEqual({j for j, node in nodes.items() if node["tainted"]}, {"clean", "bench/train", "bench/merge"})
        edge = {"from_job": "clean", "output": "corpus", "to_job": "bench/train", "input": "data"}
        self.assertIn(edge, graph["edges"])
        self.assertEqual({(e["from_job"], e["to_job"]) for e in graph["needs"]}, {("bench/train", "clouds"), ("bench/merge", "clouds")})
        self.assertEqual(graph["composite_groups"], {"bench": ["bench/train", "bench/merge"]})
        self.assertEqual(graph["composite_outputs"], {"bench": {"report": {"from": "bench/merge", "output": "report"}}})
        self.assertEqual(graph["save_targets"], {"corpus": {"from_job": "clean", "output": "corpus", "to": "disk"}})
        overview = self.get("/api/overview")
        self.assertEqual((overview["configured_workflow"]["name"], overview["workflows"]), ("demo", []))
        stamp_before = overview["configured_workflow"]["stamp"]
        self.assertIsNotNone(stamp_before)

        updated = yaml.safe_load(path.read_text(encoding="utf-8"))
        updated["jobs"]["extra"] = {"step": "wordclouds", "inputs": {"data": {"from": "clean", "output": "corpus"}}}
        path.write_text(yaml.safe_dump(updated, sort_keys=False), encoding="utf-8")
        stamp_after = self.get("/api/overview")["configured_workflow"]["stamp"]
        self.assertNotEqual(stamp_before, stamp_after)
        self.assertIn("extra", [n["job_id"] for n in self.get("/api/workflow")["workflow"]["nodes"]])

        path.write_text("jobs: {}\n", encoding="utf-8")
        self.assertTrue(self.get("/api/workflow", status=422)["error"]["code"].startswith("YAM-CFG"))

    def test_graph_of_a_run_without_its_templates(self) -> None:
        self.recorded_run()
        self.serve()
        self.get("/api/workflow", status=404)
        self.get("/api/workflow?workflow=demo", status=400)
        graph = self.get("/api/workflow?workflow=demo&run_id=run_a")["workflow"]
        self.assertEqual(graph["source"], "events")
        self.assertEqual([node["job_id"] for node in graph["nodes"]], ["clean", "bench/train", "last"])
        self.assertEqual(graph["nodes"][1]["composite_parent"], "bench")
        self.assertEqual([(e["from_job"], e["to_job"]) for e in graph["edges"]], [("clean", "bench/train")])

    def test_graph_of_a_run_uses_the_current_yaml_only_if_it_has_the_same_jobs(self) -> None:
        self.recorded_run()
        jobs = {name: {"step": "wordclouds", "inputs": {"data": "b.csv"}} for name in ("clean", "last")}
        runtime = {"experiments_dir": str(self.experiments)}
        self.write("inner.yml", {"jobs": {"train": jobs["clean"], "extra": jobs["last"]}})
        path = self.write("root.yml", {"name": "demo", "runtime": runtime, "jobs": {**jobs, "bench": {"workflow": "inner.yml"}}})
        self.serve(path)
        graph = self.get("/api/workflow?workflow=demo&run_id=run_a")["workflow"]
        self.assertEqual(graph["source"], "workflow")
        self.assertIn("bench/extra", [node["job_id"] for node in graph["nodes"]])
        self.write("root.yml", {"name": "demo", "runtime": runtime, "jobs": jobs})
        self.assertEqual(self.get("/api/workflow?workflow=demo&run_id=run_a")["workflow"]["source"], "events")

    def test_run_summary(self) -> None:
        self.recorded_run()
        self.serve()
        run = self.get("/api/runs/demo/run_a")["run"]
        self.assertEqual({j: r["status"] for j, r in run["jobs"].items()}, {"clean": "ok", "bench/train": "failed", "last": "skipped"})
        self.assertEqual(run["status"], "failed")
        self.assertFalse(run["active"])
        transfer = run["transfers"][0]
        self.assertEqual((transfer["to_job"], transfer["sha256"], transfer["tainted"]), ("bench/train", "ab" * 32, True))
        error = run["errors"][0]
        self.assertEqual((error["code"], error["origin"], error["hint"]), ("YAM-RUN-000", "bench/train", "Fix it."))
        self.assertEqual(run["leaderboard"]["rows"], [{"job_id": "bench/train", "primary_score": "0.9"}])
        self.assertEqual([(r["path"], r["job_id"]) for r in run["reports"]], [("jobs/bench/train/report.html", "bench/train")])
        self.assertFalse(run["reports"][0]["merged"])
        # A merged report always appears first, even when its path sorts after other jobs.
        merged_dir = self.experiments / "demo" / "runs" / "run_a" / "jobs" / "z_final"
        merged_dir.mkdir(parents=True, exist_ok=True)
        (merged_dir / "merged_report_2026.html").write_text("<html>merged</html>", encoding="utf-8")
        run2 = self.get("/api/runs/demo/run_a")["run"]
        self.assertEqual([r["path"] for r in run2["reports"]], ["jobs/z_final/merged_report_2026.html", "jobs/bench/train/report.html"])
        self.assertEqual([r["merged"] for r in run2["reports"]], [True, False])
        self.assertEqual(run["manifest"]["schema_version"], "1.0")

    def test_overview_lists_the_newest_first_and_survives_a_broken_run(self) -> None:
        self.recorded_run(run_id="run_a")
        self.recorded_run(run_id="run_b", finished=False)
        broken, _ = self.recorded_run(run_id="run_c")
        (broken / "events.jsonl").write_text("{broken\n", encoding="utf-8")
        (self.experiments / "run_2026-01-01").mkdir()
        self.serve()
        workflow = self.get("/api/overview")["workflows"][0]
        self.assertEqual([(r["run_id"], r["status"]) for r in workflow["runs"]], [("run_b", "running"), ("run_a", "failed"), ("run_c", "unreadable")])
        self.assertEqual(self.get("/api/runs/demo/run_c", status=422)["error"]["code"], "YAM-DAT-007")

    def test_logs_of_nested_jobs(self) -> None:
        run_dir, _ = self.recorded_run()
        self.serve()
        for job in ("bench%2Ftrain", "bench/train"):
            logs = self.get(f"/api/runs/demo/run_a/jobs/{job}/logs")
            self.assertEqual((logs["stdout"]["text"], logs["stderr"]["text"]), ("training\n", "warning: slow\n"))
        self.assertEqual(self.get("/api/runs/demo/run_a/jobs/clean/logs")["stdout"]["text"], "")
        self.get("/api/runs/demo/run_a/jobs/nothing/logs", status=404)
        (run_dir / "jobs/bench/train/stdout.log").write_bytes(b"x" * 100_000 + b"the end")
        tail = self.get("/api/runs/demo/run_a/jobs/bench%2Ftrain/logs")["stdout"]
        self.assertTrue(tail["truncated"])
        self.assertEqual((len(tail["text"]), tail["text"][-7:]), (web_state.MAX_LOG_BYTES, "the end"))

    def open_stream(self, run: str) -> http.client.HTTPResponse:
        connection = http.client.HTTPConnection("127.0.0.1", self.server.server_port, timeout=20)
        self.addCleanup(connection.close)
        connection.request("GET", f"/api/runs/{run}/stream", headers={"Authorization": f"Bearer {TOKEN}"})
        response = connection.getresponse()
        self.assertEqual(response.status, 200)
        self.assertTrue(response.headers["Content-Type"].startswith("text/event-stream"))
        self.addCleanup(response.close)
        return response

    @staticmethod
    def next_event(response: http.client.HTTPResponse) -> tuple[str, dict[str, Any]] | None:
        name = None
        while line := response.readline().decode("utf-8"):
            if line.startswith("event: "):
                name = line[7:].strip()
            elif line.startswith("data: "):
                return str(name), json.loads(line[6:])
        return None

    def test_stream_sends_a_snapshot_and_then_new_events(self) -> None:
        run_dir, log = self.recorded_run(finished=False)
        self.serve()
        self.server.heartbeat = 0.01
        stream = self.open_stream("demo/run_a")
        name, snapshot = self.next_event(stream)
        self.assertEqual((name, snapshot["jobs"]["bench/train"]["status"]), ("snapshot", "running"))
        with (run_dir / "events.jsonl").open("a", encoding="utf-8") as fh:
            fh.write('{"event": "progress", ')
            fh.flush()
            time.sleep(0.4)  # half a line must wait for the rest
            fh.write('"run_id": "run_a", "message": "half"}\n')
        self.assertEqual(self.next_event(stream)[1]["message"], "half")
        log.emit("finished", job_id="bench/train", step="classification")
        log.emit("run_finished", status="ok")
        self.assertEqual([self.next_event(stream)[1]["event"] for _ in range(2)], ["finished", "run_finished"])
        self.assertEqual(self.next_event(stream)[0], "end")
        self.assertIsNone(self.next_event(stream))

    def test_closing_the_server_ends_open_streams(self) -> None:
        self.recorded_run(finished=False)
        self.serve()
        stream = self.open_stream("demo/run_a")
        self.next_event(stream)
        self.server.closing.set()
        self.assertIsNone(self.next_event(stream))


class ActionTests(MonitorCase):
    """Real runs, with a step from a plugin that only these tests can see."""

    def setUp(self) -> None:
        super().setUp()
        site = self.root / "site"
        info = site / "webtest-1.0.0.dist-info"
        info.mkdir(parents=True)
        (info / "METADATA").write_text("Metadata-Version: 2.1\nName: webtest\nVersion: 1.0.0\n", encoding="utf-8")
        (info / "entry_points.txt").write_text("[yamelias.plugins]\nwaiter = webtest_steps:waiter\n", encoding="utf-8")
        (site / "webtest_steps.py").write_text(textwrap.dedent(PLUGIN), encoding="utf-8")
        self.gate = self.root / "gate"
        search = os.pathsep.join(filter(None, [str(site), os.environ.get("PYTHONPATH", "")]))
        for patch in (
            mock.patch.dict(os.environ, {"PYTHONPATH": search, "WEB_TEST_GATE": str(self.gate)}),
            mock.patch.object(sys, "path", [str(site), *sys.path]),
            mock.patch.object(sys, "dont_write_bytecode", True),
        ):
            patch.start()
            self.addCleanup(patch.stop)
        self.addCleanup(self.forget)
        self.forget()

    @staticmethod
    def forget() -> None:
        sys.modules.pop("webtest_steps", None)
        importlib.invalidate_caches()

    def workflow(self, name: str = "demo", **settings: Any) -> Path:
        return self.write(
            "root.yml",
            {
                "name": name,
                "runtime": {"experiments_dir": str(self.experiments), "device": "cpu", "n_jobs": 1},
                "plugins": {"enabled": ["waiter"]},
                "jobs": {"wait": {"step": "waiter", "with": settings}},
            },
        )

    def wait_for(self, run_id: str, done: Any, seconds: float = 30) -> dict[str, Any]:
        deadline = time.monotonic() + seconds
        while time.monotonic() < deadline:
            run = self.get(f"/api/runs/demo/{run_id}")["run"]
            if done(run):
                return run
            time.sleep(0.05)
        self.fail(f"Timed out. Last state: {run['status']} {run['jobs']} {run['errors']}")

    def finished(self, run_id: str) -> dict[str, Any]:
        return self.wait_for(run_id, lambda run: not run["active"])

    def started(self, run_id: str) -> dict[str, Any]:
        return self.wait_for(run_id, lambda run: run["jobs"].get("wait", {}).get("status") == "running")

    def test_run_from_the_web_and_watch_it_finish(self) -> None:
        self.serve(self.workflow())
        run_id = self.post("/api/workflows/run")["run_id"]
        connection = http.client.HTTPConnection("127.0.0.1", self.server.server_port, timeout=30)
        self.addCleanup(connection.close)
        connection.request("GET", f"/api/runs/demo/{run_id}/stream", headers={"Authorization": f"Bearer {TOKEN}"})
        text = connection.getresponse().read().decode("utf-8")  # the server ends the stream when the run does
        self.assertIn("event: snapshot", text)
        self.assertIn('"event":"run_finished"', text.replace(": ", ":").replace(", ", ","))
        self.assertIn("event: end", text)
        run = self.finished(run_id)
        self.assertEqual((run["status"], run["jobs"]["wait"]["status"]), ("ok", "ok"))
        self.assertEqual(run["leaderboard"]["rows"][0]["job_id"], "wait")
        self.assertEqual([r["job_id"] for r in run["reports"]], ["wait"])
        self.assertIn("hello from wait", self.get(f"/api/runs/demo/{run_id}/jobs/wait/logs")["stdout"]["text"])
        self.assertEqual(self.get("/api/overview")["workflows"][0]["latest_run_id"], run_id)

        again = self.finished(self.post("/api/workflows/run", {"use_cache": True})["run_id"])
        self.assertEqual(again["jobs"]["wait"]["status"], "cached")
        fresh = self.finished(self.post("/api/workflows/run", {"use_cache": False})["run_id"])
        self.assertEqual(fresh["jobs"]["wait"]["status"], "ok")

    def test_parallel_runs_in_one_server_do_not_collide(self) -> None:
        from concurrent.futures import ThreadPoolExecutor

        self.serve(self.workflow())

        def _launch(payload: dict[str, Any]) -> str:
            reply = self.ask("POST", "/api/workflows/run", body=payload)
            self.assertEqual(reply.status, 202, reply.text)
            return str(reply.json["run_id"])

        # Both empty-cache default runs (sharing .cache/jobs/<key>/) and uncached runs must succeed concurrently.
        for payload in ({}, {"use_cache": False}):
            with self.subTest(payload=payload):
                with ThreadPoolExecutor(max_workers=4) as pool:
                    run_ids = list(pool.map(_launch, [payload] * 4))
                self.assertEqual(len(set(run_ids)), 4)
                for run_id in run_ids:
                    run = self.finished(run_id)
                    self.assertEqual(run["status"], "ok", run["errors"])
                    self.assertIn(run["jobs"]["wait"]["status"], {"ok", "cached"})
                latest = json.loads((self.experiments / "demo" / "latest.json").read_text(encoding="utf-8"))
                self.assertIn(latest["run_id"], run_ids)
        cache_jobs = self.experiments / ".cache" / "jobs"
        self.assertEqual([p.name for p in cache_jobs.iterdir() if p.name.startswith(".")], [])

    def test_report_csp_covers_report_and_pyldavis_scripts(self) -> None:
        import re
        from urllib.parse import urlsplit

        from yamelias.cli.web_server import REPORT_CSP

        directives = dict(part.strip().split(" ", 1) for part in REPORT_CSP.split(";") if " " in part.strip())
        allowed_scripts = directives["script-src"].split()

        def is_allowed(url: str) -> bool:
            parsed = urlsplit(url)
            origin = f"{parsed.scheme}://{parsed.netloc}"
            return url in allowed_scripts or origin in allowed_scripts

        templates_dir = Path(__file__).resolve().parents[2] / "src" / "yamelias" / "report" / "templates"
        urls: set[str] = {"https://d3js.org/d3.v5.js"}
        for tpl in templates_dir.glob("*.j2"):
            urls.update(re.findall(r'<script[^>]+src=["\'](https://[^"\']+)["\']', tpl.read_text(encoding="utf-8")))
        try:
            import pyLDAvis.urls as pyldavis_urls

            for attr in ("D3_URL", "LDAVIS_URL"):
                val = getattr(pyldavis_urls, attr, None)
                if isinstance(val, str) and val.startswith("https://"):
                    urls.add(val)
        except ImportError:
            pass
        for url in sorted(urls):
            with self.subTest(url=url):
                self.assertTrue(is_allowed(url), f"{url} is blocked by REPORT_CSP script-src: {allowed_scripts}")

    def test_cancel_then_resume_only_once(self) -> None:
        path = self.workflow(seconds=60)
        self.serve(path)
        run_id = self.post("/api/workflows/run")["run_id"]
        self.started(run_id)
        self.assertEqual(self.get("/api/overview")["active_runs"], [{"workflow": "demo", "run_id": run_id}])
        self.post(f"/api/runs/demo/{run_id}/cancel", status=200)
        run = self.finished(run_id)
        self.assertEqual((run["status"], run["jobs"]["wait"]["status"]), ("cancelled", "cancelled"))
        self.post(f"/api/runs/demo/{run_id}/cancel", status=409)

        self.post(f"/api/runs/demo/{run_id}/resume")
        self.post(f"/api/runs/demo/{run_id}/resume", status=409)
        self.post(f"/api/runs/demo/{run_id}/resume", {"force": True}, status=409)
        self.gate.touch()
        self.assertEqual(self.finished(run_id)["status"], "ok")

    def test_resume_without_a_workflow_uses_the_copy_in_the_run(self) -> None:
        self.serve(self.workflow(fail=True))
        run_id = self.post("/api/workflows/run")["run_id"]
        self.assertEqual(self.finished(run_id)["status"], "failed")
        self.serve()
        self.assertEqual(self.get(f"/api/workflow?workflow=demo&run_id={run_id}")["workflow"]["source"], "run")
        self.post("/api/workflows/run", status=409)
        self.post(f"/api/runs/demo/{run_id}/resume")
        run = self.finished(run_id)
        self.assertEqual(run["status"], "failed")
        self.assertIn("bad column", run["errors"][-1]["cause"])
        events = (self.experiments / "demo" / "runs" / run_id / "events.jsonl").read_text(encoding="utf-8")
        self.assertEqual(events.count('"run_started"'), 2)

    def test_resume_is_refused_when_it_could_damage_a_run(self) -> None:
        self.recorded_run(finished=False)
        self.recorded_run(workflow="other")
        self.serve(self.workflow())
        reply = self.post("/api/runs/demo/run_a/resume", status=409)
        self.assertEqual(reply["error"]["code"], "YAM-RUN-018", "Another process may be running it.")
        reply = self.post("/api/runs/other/run_a/resume", status=409)
        self.assertEqual(reply["error"]["code"], "YAM-CFG-012", "The workflow of the server has another name.")
        self.post("/api/runs/demo/run_a/resume", {"force": True})
        self.finished("run_a")

    def test_a_run_that_cannot_start_does_not_look_alive(self) -> None:
        self.serve(self.workflow())
        with mock.patch.object(web_state, "run_workflow", side_effect=SystemExit("plugin quit")):
            run = self.finished(self.post("/api/workflows/run")["run_id"])
        self.assertEqual(run["status"], "failed")
        self.assertIn("plugin quit", run["errors"][0]["cause"])

    def test_closing_the_server_cancels_its_runs(self) -> None:
        server = self.serve(self.workflow(seconds=60))
        run_id = self.post("/api/workflows/run")["run_id"]
        self.started(run_id)
        server.state.close()
        self.post("/api/workflows/run", status=503)
        self.assertEqual(summarize_run_events(self.experiments / "demo" / "runs" / run_id)["status"], "cancelled")


class ServeCommandTests(MonitorCase):
    def cli(self, *args: str, code: int = 0) -> dict[str, Any]:
        result = CliRunner().invoke(cli, ["serve", *args, "--json"])
        self.assertEqual(result.exit_code, code, result.output)
        return json.loads(result.stdout)

    def workflow(self) -> Path:
        jobs = {"clouds": {"step": "wordclouds", "inputs": {"data": "b.csv"}}}
        return self.write("root.yml", {"name": "demo", "runtime": {"experiments_dir": str(self.experiments)}, "jobs": jobs})

    def test_check(self) -> None:
        result = self.cli(str(self.workflow()), "--check", "--token", TOKEN)
        self.assertEqual((result["status"], result["mode"], result["workflow"]), ("ok", "check", "demo"))
        self.assertEqual((result["host"], result["port"], result["loopback_only"]), ("127.0.0.1", 8765, True))
        self.assertEqual(result["experiments_dir"], str(self.experiments))
        self.assertNotIn(TOKEN, json.dumps(result))

    def test_check_reports_errors(self) -> None:
        workflow = str(self.workflow())
        cases = (
            (["--host", "0.0.0.0"], "YAM-SEC-001"),
            ([workflow, "--host", "0.0.0.0"], "YAM-SEC-001"),
            ([workflow, "--experiments-dir", str(self.root)], "YAM-CFG-012"),
            (["--experiments-dir", str(self.root / "missing")], "YAM-CFG-006"),
            ([str(self.root / "missing.yml")], "YAM-CFG-004"),
            (["--port", "99999"], "YAM-CFG-012"),
        )
        for args, code in cases:
            with self.subTest(args=args):
                result = self.cli(*args, "--check", code=1)
                self.assertEqual((result["status"], result["error"]["code"]), ("error", code))

    def test_serve_prints_its_address_and_stops_cleanly(self) -> None:
        with mock.patch.object(MonitorServer, "serve_forever", side_effect=KeyboardInterrupt):
            result = self.cli("--experiments-dir", str(self.experiments), "--port", "0", "--no-browser")
        self.assertRegex(result["url"], r"^http://127\.0\.0\.1:\d+$")
        token = result["login_url"].partition("/?token=")[2]
        self.assertGreaterEqual(len(token), 43)

    def test_a_busy_port_is_explained(self) -> None:
        self.serve()
        port = str(self.server.server_port)
        result = self.cli("--experiments-dir", str(self.experiments), "--port", port, "--no-browser", code=1)
        self.assertIn("Could not open the port", result["error"]["cause"])


if __name__ == "__main__":
    unittest.main()
