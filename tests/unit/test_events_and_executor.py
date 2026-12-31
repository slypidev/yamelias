"""Tests for events.jsonl, LocalProcessExecutor, and `yamelias status --json` (T1.1)."""

from __future__ import annotations

import json
import sys
import tempfile
import threading
import time
import unittest
from pathlib import Path

from click.testing import CliRunner

from yamelias.cli.main import cli
from yamelias.core.errors import DataError
from yamelias.core.events import EventLog, summarize_run_events
from yamelias.core.executor import JobSpec, LocalProcessExecutor


def _write_worker_script(path: Path, body: str) -> list[str]:
    path.write_text(body, encoding="utf-8")
    return [sys.executable, str(path)]


class TestEventsAndExecutor(unittest.TestCase):
    def test_event_log_roundtrip_thread_safety_and_summary(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            wf_dir = Path(tmp) / "fake_news"
            run_dir = wf_dir / "runs" / "run_001"
            run_dir.mkdir(parents=True)
            log = EventLog(run_dir / "events.jsonl", run_id="run_001")

            log.emit("run_started", data={"workflow": "fake_news"})
            log.emit("queued", job_id="clean", step="preprocessing")
            log.emit("started", job_id="clean", step="preprocessing", attempt=1)
            log.emit("finished", job_id="clean", step="preprocessing", attempt=1, data={"outputs": {"corpus": "c.parquet"}})
            log.emit("queued", job_id="train", step="classification")
            log.emit("transferring", job_id="train", data={"from_job": "clean", "output": "corpus", "sha256": "abc"})
            log.emit("arrived_local", job_id="train", data={"from_job": "clean", "output": "corpus", "sha256": "abc"})
            log.emit("cached", job_id="train", step="classification", data={"cache_key": "k123"})

            # Concurrent progress appends must not corrupt JSONL
            errors: list[Exception] = []

            def _worker(idx: int) -> None:
                try:
                    log.emit("progress", job_id="clean", data={"pct": idx})
                except Exception as exc:
                    errors.append(exc)

            threads = [threading.Thread(target=_worker, args=(i,)) for i in range(10)]
            for t in threads:
                t.start()
            for t in threads:
                t.join()
            self.assertEqual(errors, [])

            log.emit("run_finished", status="ok")
            events = log.read_all()
            self.assertEqual(len(events), 19)

            summary = summarize_run_events(run_dir)
            self.assertEqual(summary["run_id"], "run_001")
            self.assertEqual(summary["workflow"], "fake_news")
            self.assertEqual(summary["status"], "ok")
            self.assertEqual(summary["counts"]["total"], 2)
            self.assertEqual(summary["counts"]["ok"], 1)
            self.assertEqual(summary["counts"]["cached"], 1)
            self.assertEqual(summary["jobs"]["clean"]["outputs"], {"corpus": "c.parquet"})
            self.assertEqual(summary["jobs"]["train"]["cache_key"], "k123")
            self.assertEqual(len(summary["transfers"]), 1)
            self.assertEqual(summary["transfers"][0]["status"], "arrived_local")

            # latest.json pointer resolution from workflow root
            (wf_dir / "latest.json").write_text(
                json.dumps({"run_id": "run_001", "run_dir": str(run_dir)}), encoding="utf-8"
            )
            via_latest = summarize_run_events(wf_dir)
            self.assertEqual(via_latest["run_id"], "run_001")

            # Invalid event type rejected
            with self.assertRaises(ValueError):
                log.emit("made_up_event")

            # Corrupt JSONL raises YAM-DAT-007
            (run_dir / "events.jsonl").write_text("{bad json\n", encoding="utf-8")
            with self.assertRaises(DataError) as ctx:
                summarize_run_events(run_dir)
            self.assertEqual(ctx.exception.code, "YAM-DAT-007")

    def test_local_process_executor_success_structured_failure_and_hard_crash(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            log = EventLog(root / "events.jsonl", run_id="run_exec")
            executor = LocalProcessExecutor()

            ok_worker = _write_worker_script(
                root / "ok_worker.py",
                """
import json, sys
from pathlib import Path
req = json.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))
out_file = Path(req["job_dir"]) / "artifact.txt"
out_file.write_text(f"hi {req['resolved_inputs']['msg']}", encoding="utf-8")
Path(sys.argv[2]).write_text(json.dumps({
    "status": "ok",
    "outputs": {"text": str(out_file)},
    "metrics": {"score": 0.95},
}), encoding="utf-8")
print("worker stdout line")
""",
            )
            job_ok = JobSpec(
                job_id="greet",
                step="custom",
                run_id="run_exec",
                job_dir=root / "jobs" / "greet",
                with_config={"flag": True},
                entrypoint=ok_worker,
            )
            res = executor.submit(job_ok, {"msg": "world"}, event_log=log)
            self.assertEqual(res.status, "ok")
            self.assertEqual(res.exit_code, 0)
            self.assertEqual(res.metrics["score"], 0.95)
            self.assertEqual(Path(res.outputs["text"]).read_text(encoding="utf-8"), "hi world")
            self.assertIn("worker stdout line", res.stdout_log.read_text(encoding="utf-8"))

            # Structured YAM-* error reported in job_result.json
            err_worker = _write_worker_script(
                root / "err_worker.py",
                """
import json, sys
from pathlib import Path
Path(sys.argv[2]).write_text(json.dumps({
    "status": "failed",
    "error": {"code": "YAM-DAT-003", "category": "data", "origin": "col", "cause": "missing col", "hint": "add col"},
}), encoding="utf-8")
sys.exit(1)
""",
            )
            res_err = executor.submit(
                JobSpec(
                    job_id="bad_data",
                    step="custom",
                    run_id="run_exec",
                    job_dir=root / "jobs" / "bad_data",
                    with_config={},
                    entrypoint=err_worker,
                ),
                {},
                event_log=log,
            )
            self.assertEqual(res_err.status, "failed")
            self.assertEqual(res_err.error["code"], "YAM-DAT-003")

            # Uncaught crash (no job_result.json written)
            crash_worker = _write_worker_script(
                root / "crash_worker.py",
                "import sys; sys.stderr.write('boom crash\\n'); sys.exit(3)\n",
            )
            res_crash = executor.submit(
                JobSpec(
                    job_id="crasher",
                    step="custom",
                    run_id="run_exec",
                    job_dir=root / "jobs" / "crasher",
                    with_config={},
                    entrypoint=crash_worker,
                ),
                {},
                event_log=log,
            )
            self.assertEqual(res_crash.status, "failed")
            self.assertEqual(res_crash.exit_code, 3)
            self.assertEqual(res_crash.error["code"], "YAM-RUN-000")
            self.assertIn("boom crash", res_crash.error["cause"])

            summary = summarize_run_events(root)
            self.assertEqual(summary["counts"]["ok"], 1)
            self.assertEqual(summary["counts"]["failed"], 2)
            self.assertEqual(len(summary["errors"]), 2)

    def test_local_process_executor_cancel_and_timeout(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            log = EventLog(root / "events.jsonl", run_id="run_ctrl")
            executor = LocalProcessExecutor()
            sleep_worker = _write_worker_script(root / "sleep_worker.py", "import time; time.sleep(30)\n")

            # Cancel via threading.Event
            cancel_ev = threading.Event()
            timer = threading.Timer(0.25, cancel_ev.set)
            timer.start()
            t0 = time.perf_counter()
            res_cancel = executor.submit(
                JobSpec(
                    job_id="cancel_me",
                    step="custom",
                    run_id="run_ctrl",
                    job_dir=root / "jobs" / "cancel_me",
                    with_config={},
                    entrypoint=sleep_worker,
                ),
                {},
                event_log=log,
                cancel_event=cancel_ev,
            )
            timer.cancel()
            self.assertEqual(res_cancel.status, "cancelled")
            self.assertLess(time.perf_counter() - t0, 5.0)

            # Timeout enforcement
            t1 = time.perf_counter()
            res_timeout = executor.submit(
                JobSpec(
                    job_id="timeout_me",
                    step="custom",
                    run_id="run_ctrl",
                    job_dir=root / "jobs" / "timeout_me",
                    with_config={},
                    timeout_seconds=0.3,
                    entrypoint=sleep_worker,
                ),
                {},
                event_log=log,
            )
            self.assertEqual(res_timeout.status, "failed")
            self.assertEqual(res_timeout.error["code"], "YAM-RUN-012")
            self.assertLess(time.perf_counter() - t1, 5.0)

    def test_status_cli_json_and_errors(self) -> None:
        runner = CliRunner()
        with tempfile.TemporaryDirectory() as tmp:
            run_dir = Path(tmp) / "run_cli"
            run_dir.mkdir()
            log = EventLog(run_dir / "events.jsonl", run_id="run_cli")
            log.emit("run_started", data={"workflow": "demo"})
            log.emit("started", job_id="prep", step="preprocessing", attempt=1)
            log.emit("finished", job_id="prep", step="preprocessing", attempt=1)
            log.emit("run_finished", status="ok")

            res_json = runner.invoke(cli, ["status", str(run_dir), "--json"])
            self.assertEqual(res_json.exit_code, 0, res_json.output)
            payload = json.loads(res_json.stdout)
            self.assertEqual(payload["status"], "ok")
            self.assertEqual(payload["run_id"], "run_cli")
            self.assertEqual(payload["run_status"], "ok")
            self.assertEqual(payload["counts"]["ok"], 1)

            res_text = runner.invoke(cli, ["status", str(run_dir)])
            self.assertEqual(res_text.exit_code, 0, res_text.output)
            self.assertIn("run_cli", res_text.output)
            self.assertIn("prep", res_text.output)

            # Missing target -> YAM-DAT-007 JSON
            res_missing = runner.invoke(cli, ["status", str(Path(tmp) / "nope"), "--json"])
            self.assertEqual(res_missing.exit_code, 1)
            self.assertEqual(json.loads(res_missing.stdout)["error"]["code"], "YAM-DAT-007")

            # Missing argument -> YAM-CFG-012 JSON
            res_usage = runner.invoke(cli, ["status", "--json"])
            self.assertEqual(res_usage.exit_code, 1)
            self.assertEqual(json.loads(res_usage.stdout)["error"]["code"], "YAM-CFG-012")

    def test_event_log_preserves_unicode_line_separators_and_handles_corrupt_utf8(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            run_dir = Path(tmp) / "run_sep"
            run_dir.mkdir()
            log = EventLog(run_dir / "events.jsonl", run_id="run_sep")
            log.emit("run_started")
            log.emit(
                "failed",
                job_id="j1",
                step="custom",
                attempt=1,
                error={"code": "YAM-RUN-000", "cause": "a\u2028b\u2029c\u0085d"},
            )
            summary = summarize_run_events(run_dir)
            self.assertEqual(summary["jobs"]["j1"]["error"]["cause"], "a\u2028b\u2029c\u0085d")

            # Retry clears stale error / finished_at; cached clears stale error
            log.emit("started", job_id="j1", step="custom", attempt=2)
            s_retry = summarize_run_events(run_dir)
            self.assertIsNone(s_retry["jobs"]["j1"]["finished_at"])
            self.assertIsNone(s_retry["jobs"]["j1"]["error"])

            # Invalid UTF-8 raises YAM-DAT-007
            (run_dir / "events.jsonl").write_bytes(b"\xff\xfe\x00")
            with self.assertRaises(DataError) as ctx:
                summarize_run_events(run_dir)
            self.assertEqual(ctx.exception.code, "YAM-DAT-007")

    def test_executor_handles_spawn_errors_bad_result_payloads_and_cancel_during_start(self) -> None:
        from unittest.mock import patch

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            log = EventLog(root / "events.jsonl", run_id="run_hard")
            executor = LocalProcessExecutor()

            # Missing executable -> structured failed JobResult + terminal event (no FileNotFoundError)
            res_missing = executor.submit(
                JobSpec(
                    job_id="missing_bin",
                    step="custom",
                    run_id="run_hard",
                    job_dir=root / "jobs" / "missing_bin",
                    entrypoint=["nonexistent_yamelias_binary_xyz_12345"],
                ),
                {},
                event_log=log,
            )
            self.assertEqual(res_missing.status, "failed")
            self.assertEqual(res_missing.error["code"], "YAM-RUN-000")

            # Corrupt UTF-8 job_result.json -> structured failure (no UnicodeDecodeError)
            bad_utf8 = _write_worker_script(
                root / "bad_utf8.py",
                "import sys; from pathlib import Path; Path(sys.argv[2]).write_bytes(b'\\xff\\xfe')\n",
            )
            res_utf8 = executor.submit(
                JobSpec(job_id="bad_utf8", step="custom", run_id="run_hard", job_dir=root / "jobs" / "bad_utf8", entrypoint=bad_utf8),
                {},
                event_log=log,
            )
            self.assertEqual(res_utf8.status, "failed")
            self.assertEqual(res_utf8.error["code"], "YAM-RUN-000")

            # Wrongly typed outputs/metrics/manifest_path -> structured failure (no ValueError/TypeError)
            bad_types = _write_worker_script(
                root / "bad_types.py",
                'import json, sys; from pathlib import Path; Path(sys.argv[2]).write_text(json.dumps({"status":"ok","outputs":["a"],"metrics":3,"manifest_path":3}))\n',
            )
            res_types = executor.submit(
                JobSpec(job_id="bad_types", step="custom", run_id="run_hard", job_dir=root / "jobs" / "bad_types", entrypoint=bad_types),
                {},
                event_log=log,
            )
            self.assertEqual(res_types.status, "failed")
            self.assertEqual(res_types.error["code"], "YAM-RUN-000")

            # Pre-set cancel_event does not spawn a process
            marker = root / "should_not_exist.txt"
            touch_worker = _write_worker_script(
                root / "touch.py",
                f"from pathlib import Path; Path({str(marker)!r}).write_text('ran')\n",
            )
            pre_cancel = threading.Event()
            pre_cancel.set()
            res_pre = executor.submit(
                JobSpec(job_id="pre_cancel", step="custom", run_id="run_hard", job_dir=root / "jobs" / "pre_cancel", entrypoint=touch_worker),
                {},
                event_log=log,
                cancel_event=pre_cancel,
            )
            self.assertEqual(res_pre.status, "cancelled")
            self.assertFalse(marker.exists())

            # cancel_all() during Popen startup window cancels the starting job
            sleep_worker = _write_worker_script(root / "sleep2.py", "import time; time.sleep(10)\n")
            orig_popen = __import__("subprocess").Popen
            in_popen = threading.Event()
            release_popen = threading.Event()

            def delayed_popen(*args, **kwargs):
                in_popen.set()
                release_popen.wait(timeout=3.0)
                return orig_popen(*args, **kwargs)

            results: list = []
            with patch("yamelias.core.executor.subprocess.Popen", side_effect=delayed_popen):
                t = threading.Thread(
                    target=lambda: results.append(
                        executor.submit(
                            JobSpec(
                                job_id="starting_job",
                                step="custom",
                                run_id="run_hard",
                                job_dir=root / "jobs" / "starting_job",
                                timeout_seconds=5.0,
                                entrypoint=sleep_worker,
                            ),
                            {},
                            event_log=log,
                        )
                    )
                )
                t.start()
                self.assertTrue(in_popen.wait(timeout=3.0))
                cancelled_count = executor.cancel_all()
                self.assertEqual(cancelled_count, 1)
                release_popen.set()
                t.join(timeout=5.0)
            self.assertEqual(len(results), 1)
            self.assertEqual(results[0].status, "cancelled")

            # Exception during _emit("started") must stop child process and clean _active
            spawned_procs: list = []

            def recording_popen(*args, **kwargs):
                p = orig_popen(*args, **kwargs)
                if args and "sleep2.py" in " ".join(map(str, args[0])):
                    spawned_procs.append(p)
                return p

            with (
                patch("yamelias.core.executor.subprocess.Popen", side_effect=recording_popen),
                patch.object(log, "emit", side_effect=PermissionError("disk full")),
            ):
                with self.assertRaises(PermissionError):
                    executor.submit(
                        JobSpec(
                            job_id="emit_boom",
                            step="custom",
                            run_id="run_hard",
                            job_dir=root / "jobs" / "emit_boom",
                            entrypoint=sleep_worker,
                        ),
                        {},
                        event_log=log,
                    )
            self.assertEqual(len(spawned_procs), 1)
            self.assertIsNotNone(spawned_procs[0].poll())
            self.assertEqual(executor.cancel_all(), 0)

            summary = summarize_run_events(root)
            for jid in ("missing_bin", "bad_utf8", "bad_types"):
                self.assertEqual(summary["jobs"][jid]["status"], "failed")
            for jid in ("pre_cancel", "starting_job"):
                self.assertEqual(summary["jobs"][jid]["status"], "cancelled")


if __name__ == "__main__":
    unittest.main()
