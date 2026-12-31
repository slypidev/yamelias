"""What the web monitor can see and do: runs on disk, the workflow DAG, and the runs it started itself."""

from __future__ import annotations

import csv
import json
import os
import re
import sys
import threading
import time
import uuid
from collections.abc import Callable, Iterator
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, BinaryIO

from yamelias.cli.hub import DEFAULT_LEASE_SECONDS, WorkerHub
from yamelias.cli.workflow_runner import (
    _load_resume_state,
    _load_runnable_workflow,
    colab_backends,
    load_workflow_for_inventory,
    run_workflow,
)
from yamelias.colab.handover import (
    BUNDLE_ARCHIVE,
    BUNDLE_DIR,
    MAX_RESULTS_BYTES,
    check_importable,
    import_colab_results,
    pending_ticket,
    show_handovers,
)
from yamelias.core.cache import runs_root, safe_job_relpath
from yamelias.core.errors import DataError, StepExecutionError, YameliasError
from yamelias.core.events import EventLog, summarize_run_events
from yamelias.core.executor import Executor, LocalProcessExecutor
from yamelias.core.inventory import InventoryConfig, load_inventory
from yamelias.core.workflow import ValidatedWorkflow, load_and_validate_workflow
from yamelias.core.workflow_editor import (
    build_editor_catalog,
    load_editor_document,
    save_editor_workflow,
    save_layout,
    validate_editor_payload,
)

MAX_LOG_BYTES = 64 * 1024
# How long a run may take to write its last events once its paid runtime is closed.
_LAST_EVENTS_SECONDS = 10.0
MAX_ROWS = 500
MAX_RUNS = 200
MAX_COLAB_UPLOAD_BYTES = MAX_RESULTS_BYTES
REPORT_SUFFIXES = (".html", ".htm")
_SAFE_NAME = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]*")
_UNSAFE_CHARS = frozenset('/\\:\x00')
_FINAL_EVENTS = frozenset({"run_finished", "run_failed", "run_cancelled"})
_MANIFEST_FIELDS = ("schema_version", "status", "plugins", "execution_order", "composite_groups", "composite_outputs", "saved", "artifacts")


class WebError(YameliasError):
    """A request the monitor refuses, with the HTTP status to answer."""

    stage = "serve"

    def __init__(self, http_status: int, code: str, cause: str, *, origin: str | None = None, hint: str | None = None) -> None:
        super().__init__(code, cause, origin=origin, hint=hint)
        self.http_status = http_status


def _not_found(what: str) -> WebError:
    return WebError(404, "YAM-DAT-007", f"{what} was not found.")


def _norm_path(path: Path) -> Path:
    """Resolve ``path`` and strip Windows extended-length ``\\\\?\\`` prefixes that can appear under concurrent mkdir."""
    text = str(path.resolve())
    if os.name == "nt" and text.startswith("\\\\?\\") and not text.startswith("\\\\?\\UNC\\"):
        return Path(text[4:])
    return Path(text)


def resolve_inside(root: Path, *parts: str) -> Path:
    """Join untrusted path segments to ``root``. Links are followed first, so none can lead outside."""
    refused = WebError(403, "YAM-SEC-004", "The requested path is outside the folder it belongs to.")
    if not parts or any(part.strip() in {"", ".", ".."} or _UNSAFE_CHARS & set(part) for part in parts):
        raise refused
    try:
        base = _norm_path(root)
        target = _norm_path(base.joinpath(*parts))
    except (OSError, ValueError) as exc:
        raise refused from exc
    if target == base or not target.is_relative_to(base):
        raise refused
    return target


def _read_json(path: Path) -> dict[str, Any]:
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    return data if isinstance(data, dict) else {}


def _summarize(run_dir: Path) -> dict[str, Any]:
    """Summarize a run. Its last line may still be half written, so a failed read is tried again."""
    for _ in range(3):
        try:
            return summarize_run_events(run_dir)
        except DataError:
            time.sleep(0.05)
    return summarize_run_events(run_dir)


def _tail(path: Path) -> dict[str, Any]:
    """Return the end of a log, which may be huge or still growing."""
    if not path.is_file():
        return {"text": "", "size": 0, "truncated": False}
    with path.open("rb") as fh:
        size = fh.seek(0, os.SEEK_END)
        start = max(0, size - MAX_LOG_BYTES)
        fh.seek(start)
        text = fh.read(MAX_LOG_BYTES).decode("utf-8", errors="replace")
    return {"text": text, "size": size, "truncated": start > 0}


def _tainted_jobs(wf: ValidatedWorkflow) -> set[str]:
    """Return the jobs that read private data, directly or through the output of another job."""
    tainted = {jid for jid, job in wf.jobs.items() if job.private}
    for jid in wf.execution_order:
        if any(edge["to"] == jid and edge["from"] in tainted for edge in wf.edges):
            tainted.add(jid)
    return tainted


def _composite_parent(job_id: str, groups: dict[str, Any]) -> str | None:
    """Return the innermost `workflow:` job that contains ``job_id``."""
    return max((cid for cid, inside in groups.items() if job_id in inside), key=len, default=None)


def workflow_graph(wf: ValidatedWorkflow) -> dict[str, Any]:
    """Describe a validated workflow as nodes and edges."""
    tainted = _tainted_jobs(wf)
    data = {(edge["from"], edge["to"]) for edge in wf.edges}
    return {
        "name": wf.name,
        "nodes": [
            {
                "job_id": jid,
                "step": wf.jobs[jid].step,
                "template_id": wf.jobs[jid].template_id,
                "composite_parent": _composite_parent(jid, wf.composite_groups),
                "runs_on": wf.jobs[jid].runs_on,
                "private": wf.jobs[jid].private,
                "tainted": jid in tainted,
                "redact_samples": wf.jobs[jid].redact_samples,
            }
            for jid in wf.execution_order
        ],
        "edges": [
            {"from_job": e["from"], "output": e["output"], "to_job": e["to"], "input": e["input"]} for e in wf.edges
        ],
        "needs": [
            {"from_job": up, "to_job": jid}
            for jid in wf.execution_order
            for up in wf.dependencies[jid]
            if (up, jid) not in data
        ],
        "composite_groups": wf.composite_groups,
        "composite_outputs": wf.composite_outputs,
        "matrix_groups": wf.matrix_groups,
        "save_targets": {
            name: {"from_job": rule.from_job, "output": rule.output, "to": rule.to} for name, rule in wf.save_rules.items()
        },
        "plugins": wf.active_plugins,
        "is_template": bool(wf.config.inputs),
    }


def _recorded_graph(name: str, run_dir: Path) -> dict[str, Any]:
    """Rebuild what is known of a DAG from the files of a run, when its YAML can no longer be validated."""
    summary = _summarize(run_dir)
    manifest = _read_json(resolve_inside(run_dir, "manifest.json"))
    recorded = {**(manifest.get("jobs") or {}), **summary["jobs"]}
    groups = manifest.get("composite_groups") or {}
    order = [jid for jid in manifest.get("execution_order") or [] if jid in recorded]
    return {
        "name": name,
        "nodes": [
            {
                "job_id": jid,
                "step": recorded[jid].get("step"),
                "template_id": jid,
                "composite_parent": _composite_parent(jid, groups),
                "runs_on": None,
                "private": None,
                "tainted": (manifest.get("jobs") or {}).get(jid, {}).get("tainted"),
                "redact_samples": None,
            }
            for jid in dict.fromkeys([*order, *recorded])
        ],
        "edges": [
            {"from_job": t["from_job"], "output": t["output"], "to_job": t["to_job"], "input": None}
            for t in summary["transfers"]
            if t["from_job"] in recorded
        ],
        "needs": [],
        "composite_groups": groups,
        "composite_outputs": manifest.get("composite_outputs") or {},
        "matrix_groups": {},
        "save_targets": {},
        "plugins": manifest.get("plugins") or {},
        "is_template": False,
    }


@dataclass
class ManagedRun:
    """A run that this server started, so it can cancel it."""

    workflow: str
    run_id: str
    run_dir: Path
    workflow_path: Path
    use_cache: bool = True
    inventory: InventoryConfig | None = None
    cancel_event: threading.Event = field(default_factory=threading.Event)
    executor: LocalProcessExecutor = field(default_factory=LocalProcessExecutor)
    thread: threading.Thread | None = None
    colab: dict[str, Executor] = field(init=False)

    def __post_init__(self) -> None:
        self.colab = colab_backends(self.inventory) if self.inventory else {}

    def has_paid_runtime(self) -> bool:
        """Tell whether this run may have a Colab runtime that is spending compute units."""
        paid = self.colab.get("colab_paid")
        return paid is not None and paid.has_paid_runtime()  # type: ignore[attr-defined]

    def wait(self, deadline: float) -> None:
        """Wait for a cancelled run until ``deadline``, or for as long as it needs to close its paid runtime.

        The commands that create and close a runtime have their own time limits, so this ends too.
        """
        told = False
        while self.thread is not None and self.thread.is_alive():
            try:
                paid = self.has_paid_runtime()
                if paid and not told:
                    told = True
                    print(
                        f"Run '{self.run_id}': waiting for its paid Colab runtime to close before exiting, so that it stops spending "
                        "compute units. This can take some minutes. Do not kill this process.",
                        file=sys.stderr,
                        flush=True,
                    )
                if paid:
                    deadline = max(deadline, time.monotonic() + _LAST_EVENTS_SECONDS)
                elif time.monotonic() >= deadline:
                    return
                self.thread.join(min(0.2, max(0.0, deadline - time.monotonic())))
            except KeyboardInterrupt:
                if not self.has_paid_runtime():
                    raise
                told = False  # leaving now would keep spending, so say again why it waits


class MonitorState:
    """Reads the runs under one experiments folder and controls those started here."""

    def __init__(
        self,
        experiments_dir: Path,
        workflow_path: Path | None = None,
        workflow_name: str | None = None,
        *,
        inventory_path: Path | None = None,
        lease_seconds: float = DEFAULT_LEASE_SECONDS,
    ) -> None:
        self.experiments_dir = _norm_path(experiments_dir)
        self.inventory_path = inventory_path
        # The name starts with a dot, so nothing in this folder can be read as a run or a report.
        self.hub = WorkerHub(self.experiments_dir / ".hub", lease_seconds=lease_seconds)
        self.workflow_path = _norm_path(workflow_path) if workflow_path else None
        self.workflow_name = workflow_name
        self._lock = threading.Lock()
        self._active: dict[Path, ManagedRun] = {}
        self._closed = False
        self._summaries: dict[Path, tuple[tuple[int, int], dict[str, Any]]] = {}

    def inventory(self) -> InventoryConfig | None:
        """Read the inventory again, so that its changes work without a restart, and add the paired workers."""
        return self.hub.extend_inventory(load_inventory(self.inventory_path)) if self.inventory_path else None

    # Finding runs

    def run_dir(self, workflow: str, run_id: str) -> Path:
        """Return the folder of a run, checking that both names stay inside the experiments folder."""
        for name in (workflow, run_id):
            if not _SAFE_NAME.fullmatch(name) or ".." in name:
                raise WebError(403, "YAM-SEC-004", "Workflow and run names cannot contain paths.")
        path = resolve_inside(resolve_inside(self.experiments_dir, workflow, "runs"), run_id)
        if not resolve_inside(path, "events.jsonl").is_file():
            raise _not_found(f"Run '{run_id}' of workflow '{workflow}'")
        return path

    def _brief(self, run_dir: Path) -> dict[str, Any]:
        """Return the summary of one run for the list. Unchanged runs are not read again."""
        events = resolve_inside(run_dir, "events.jsonl")
        stat = events.stat()
        stamp = (stat.st_mtime_ns, stat.st_size)
        cached = self._summaries.get(run_dir)
        if cached is None or cached[0] != stamp:
            brief: dict[str, Any] = {"run_id": run_dir.name, "updated": stat.st_mtime}
            try:
                summary = _summarize(run_dir)
                brief |= {key: summary[key] for key in ("status", "started_at", "finished_at", "counts")}
            except YameliasError as exc:
                brief |= {"status": "unreadable", "started_at": None, "finished_at": None, "counts": {}, "error": exc.to_dict()}
            cached = (stamp, brief)
            self._summaries[run_dir] = cached
        return {**cached[1], "active": self.is_active(run_dir)}

    def _workflow_runs(self, name: str) -> dict[str, Any] | None:
        """List the runs of one workflow folder, newest first. Return None when it is not a workflow."""
        try:
            runs = resolve_inside(self.experiments_dir, name, "runs")
            folders = list(runs.iterdir()) if runs.is_dir() else []
        except (OSError, WebError):
            return None
        found = []
        for folder in folders:
            try:
                found.append(self._brief(self.run_dir(name, folder.name)))
            except (OSError, WebError):  # not a run, a link that leads outside, or deleted just now
                continue
        if not found:
            return None
        found.sort(key=lambda run: (run["started_at"] or "", run["updated"]), reverse=True)
        latest = None
        try:
            latest = _read_json(resolve_inside(self.experiments_dir, name, "latest.json")).get("run_id")
        except WebError:
            pass
        return {"name": name, "latest_run_id": latest, "total_runs": len(found), "runs": found[:MAX_RUNS]}

    def overview(self) -> dict[str, Any]:
        """List the configured workflow and every run found on disk."""
        names = []
        if self.experiments_dir.is_dir():
            names = sorted(d.name for d in self.experiments_dir.iterdir() if d.is_dir() and _SAFE_NAME.fullmatch(d.name))
        with self._lock:
            active = [{"workflow": run.workflow, "run_id": run.run_id} for run in self._active.values()]
        configured = None
        if self.workflow_path:
            stamp = None
            try:
                st = self.workflow_path.stat()
                stamp = f"{st.st_mtime_ns}:{st.st_size}"
            except OSError:
                stamp = None
            configured = {"name": self.workflow_name, "path": str(self.workflow_path), "stamp": stamp}
        return {
            "experiments_dir": str(self.experiments_dir),
            "configured_workflow": configured,
            "workflows": [found for name in names if (found := self._workflow_runs(name))],
            "active_runs": active,
        }

    # Reading one run

    def graph(self, workflow: str | None = None, run_id: str | None = None) -> dict[str, Any]:
        """Return the DAG of the configured workflow, or the one a run used."""
        if workflow is None or run_id is None:
            if self.workflow_path is None:
                raise WebError(
                    404, "YAM-CFG-004", "No workflow YAML was given to this server.", hint="Start it with `yamelias serve <workflow.yml>`."
                )
            wf = load_workflow_for_inventory(self.workflow_path, self.inventory())
            self.workflow_name = wf.name
            return {**workflow_graph(wf), "source": "workflow", "notice": None}
        run_dir = self.run_dir(workflow, run_id)
        try:
            return {**workflow_graph(self._run_snapshot(run_dir)), "source": "run", "notice": None}
        except YameliasError:
            # The copy inside the run cannot find templates given by a relative path.
            pass
        current = self._configured_graph_for(workflow, run_dir)
        if current is not None:
            notice = "Drawn from the current YAML, which may have changed since this run."
            return {**current, "source": "workflow", "notice": notice}
        notice = "Rebuilt from the recorded events: the copy of the workflow inside this run cannot be validated on its own."
        return {**_recorded_graph(workflow, run_dir), "source": "events", "notice": notice}

    def _configured_graph_for(self, workflow: str, run_dir: Path) -> dict[str, Any] | None:
        """Return the DAG of the configured workflow if it still has every job of this run."""
        if self.workflow_path is None:
            return None
        try:
            wf = load_workflow_for_inventory(self.workflow_path, self.inventory())
        except YameliasError:
            return None
        same = wf.name == workflow and set(_summarize(run_dir)["jobs"]) <= set(wf.jobs)
        return workflow_graph(wf) if same else None

    @staticmethod
    def _run_snapshot(run_dir: Path) -> ValidatedWorkflow:
        return load_and_validate_workflow(resolve_inside(run_dir, "workflow.resolved.yml"))

    # Editing the configured workflow, and no other file

    def _editor_path(self) -> Path:
        """Return the workflow given to the command, if it is still the same file."""
        if self.workflow_path is None:
            raise WebError(
                404,
                "YAM-DAT-007",
                "No workflow YAML was given to this server.",
                hint="Start 'yamelias serve <workflow.yml>' with a workflow file to use the editor API.",
            )
        if _norm_path(self.workflow_path) != self.workflow_path:
            raise WebError(403, "YAM-SEC-004", "The workflow file is now a link to another place.", hint="Restart the server with the real file.")
        if not self.workflow_path.is_file():
            raise _not_found("The workflow file")
        return self.workflow_path

    def editor_catalog(self) -> dict[str, Any]:
        """List the steps that can be added, with those of the plugins that the workflow already allows."""
        path = self._editor_path()
        try:
            steps = load_workflow_for_inventory(path, self.inventory()).steps
        except YameliasError:
            steps = {}  # the built-in steps are enough to fix the workflow
        return build_editor_catalog({name: spec for name, spec in steps.items() if spec.run_fn is not None})

    def editor_document(self) -> dict[str, Any]:
        return load_editor_document(self._editor_path(), inventory=self.inventory())

    @staticmethod
    def _one_source(given: dict[str, Any]) -> None:
        if ("graph" in given) == ("yaml_text" in given):
            raise WebError(400, "YAM-CFG-012", "Send either `graph` or `yaml_text`, and not both.")

    def editor_validate(self, **given: Any) -> dict[str, Any]:
        """Check a change without writing anything."""
        path = self._editor_path()
        self._one_source(given)
        return validate_editor_payload(path, **given, inventory=self.inventory())

    def editor_save(self, **given: Any) -> dict[str, Any]:
        """Write the workflow, unless its file changed after the browser read it."""
        path = self._editor_path()
        self._one_source(given)
        if "base_revision" not in given:
            raise WebError(400, "YAM-CFG-012", "Send the `base_revision` of the workflow that was edited.")
        return save_editor_workflow(path, **given, inventory=self.inventory())

    def editor_layout(self, **given: Any) -> dict[str, Any]:
        """Write where the boxes are, without touching the YAML."""
        path = self._editor_path()
        if "layout" not in given:
            raise WebError(400, "YAM-CFG-012", "Send the `layout`.")
        return {"layout": save_layout(path, given["layout"]).model_dump()}

    def run_detail(self, workflow: str, run_id: str) -> dict[str, Any]:
        """Return everything the inspector shows about one run, except its logs."""
        run_dir = self.run_dir(workflow, run_id)
        active = self.is_active(run_dir)
        summary = show_handovers(_summarize(run_dir))
        manifest = _read_json(resolve_inside(run_dir, "manifest.json"))
        states = manifest.get("jobs") or {}
        if summary["status"] not in {"running", "pending"}:
            # Skipped jobs have no events: only the manifest knows about them.
            for jid, state in states.items():
                if state.get("status") == "skipped" and jid not in summary["jobs"]:
                    summary["jobs"][jid] = {"job_id": jid, **state}
                    summary["counts"]["skipped"] = summary["counts"].get("skipped", 0) + 1
        for transfer in summary["transfers"]:
            transfer["tainted"] = states.get(transfer["from_job"], {}).get("tainted")
        return {
            **summary,
            "workflow": workflow,
            "run_id": run_dir.name,
            "active": active,
            "manifest": {key: manifest[key] for key in _MANIFEST_FIELDS if key in manifest},
            "leaderboard": self._leaderboard(run_dir),
            "reports": self._reports(run_dir, summary["jobs"]),
        }

    @staticmethod
    def _leaderboard(run_dir: Path) -> dict[str, Any]:
        path = resolve_inside(run_dir, "leaderboard.csv")
        if not path.is_file():
            return {"columns": [], "rows": [], "truncated": False}
        with path.open(encoding="utf-8", newline="") as fh:
            reader = csv.DictReader(fh)
            rows = [row for _, row in zip(range(MAX_ROWS + 1), reader)]
            return {"columns": list(reader.fieldnames or []), "rows": rows[:MAX_ROWS], "truncated": len(rows) > MAX_ROWS}

    @staticmethod
    def _reports(run_dir: Path, jobs: dict[str, Any]) -> list[dict[str, Any]]:
        """List the HTML reports inside a run, placing merged reports first."""
        folders = {("jobs", *safe_job_relpath(jid).parts): jid for jid in jobs}
        found = []
        for folder, inside, files in os.walk(run_dir):
            if BUNDLE_DIR in inside:  # it only has copies of the inputs of a job
                inside.remove(BUNDLE_DIR)
            for name in files:
                parts = (Path(folder) / name).relative_to(run_dir).parts
                if not name.lower().endswith(REPORT_SUFFIXES):
                    continue
                try:
                    size = resolve_inside(run_dir, *parts).stat().st_size
                except (OSError, WebError):
                    continue
                owner = next((jid for key, jid in folders.items() if parts[: len(key)] == key), None)
                owner_step = (jobs.get(owner) or {}).get("step") if owner else None
                merged = owner_step == "merge_reports" or name.lower().startswith("merged_report")
                found.append({"path": "/".join(parts), "job_id": owner, "size": size, "merged": merged})
        return sorted(found, key=lambda report: (0 if report["merged"] else 1, report["path"]))[:MAX_ROWS]

    def report_path(self, workflow: str, run_id: str, parts: list[str]) -> Path:
        """Return one HTML report inside a run."""
        path = resolve_inside(self.run_dir(workflow, run_id), *parts)
        if path.suffix.lower() not in REPORT_SUFFIXES or not path.is_file():
            raise _not_found("That report")
        return path

    def _job_dir(self, workflow: str, run_id: str, job_id: str) -> tuple[Path, Path]:
        """Return the folders of a run and of one of its jobs. The second one may not exist."""
        run_dir = self.run_dir(workflow, run_id)
        try:
            relative = safe_job_relpath(job_id)
        except YameliasError as exc:
            raise WebError(403, "YAM-SEC-004", "That job id is not a safe path.") from exc
        return run_dir, resolve_inside(run_dir, "jobs", *relative.parts)

    def colab_bundle(self, workflow: str, run_id: str, job_id: str) -> Path:
        """Return the bundle of a job that waits for a person to run it on Colab."""
        _, job_dir = self._job_dir(workflow, run_id, job_id)
        if pending_ticket(job_dir) is None:
            raise _not_found(f"A Colab bundle of job '{job_id}'")
        return resolve_inside(job_dir, BUNDLE_ARCHIVE)

    def check_colab_results(self, workflow: str, run_id: str, job_id: str) -> None:
        """Refuse results that nobody waits for, before receiving them."""
        run_dir, _ = self._job_dir(workflow, run_id, job_id)
        try:
            check_importable(run_dir, job_id)
        except StepExecutionError as exc:
            raise WebError(409, exc.code, exc.cause, origin=exc.origin, hint=exc.hint) from exc

    def import_colab_results(self, workflow: str, run_id: str, job_id: str, stream: BinaryIO, length: int) -> dict[str, Any]:
        """Receive the results that a person brought from Colab, check them and finish the job."""
        run_dir, job_dir = self._job_dir(workflow, run_id, job_id)
        archive = job_dir / f".colab_upload_{uuid.uuid4().hex[:12]}"
        try:
            with archive.open("xb") as fh:
                while length > 0:
                    chunk = stream.read(min(length, 1024 * 1024))
                    if not chunk:
                        raise ConnectionError("The browser disconnected before the end of its upload.")
                    fh.write(chunk)
                    length -= len(chunk)
            done = import_colab_results(run_dir, job_id, archive)
        except StepExecutionError as exc:
            raise WebError(409, exc.code, exc.cause, origin=exc.origin, hint=exc.hint) from exc
        except DataError as exc:
            raise WebError(400, exc.code, exc.cause, origin=exc.origin, hint=exc.hint) from exc
        finally:
            archive.unlink(missing_ok=True)
        return {"job_id": job_id, "job_status": done.status, "error": done.error}

    def job_logs(self, workflow: str, run_id: str, job_id: str) -> dict[str, Any]:
        """Return the end of the logs of one job, which are empty until it starts."""
        run_dir, job_dir = self._job_dir(workflow, run_id, job_id)
        if not job_dir.is_dir() and job_id not in _summarize(run_dir)["jobs"]:
            raise _not_found(f"Job '{job_id}'")
        return {
            "job_id": job_id,
            "stdout": _tail(resolve_inside(job_dir, "stdout.log")),
            "stderr": _tail(resolve_inside(job_dir, "stderr.log")),
        }

    def follow(
        self, workflow: str, run_id: str, *, stopped: Callable[[float], bool], poll: float = 0.25
    ) -> Iterator[tuple[str, dict[str, Any]] | None]:
        """Yield a snapshot, then each new event, then ``end``. Yield None when nothing happened.

        ``stopped(seconds)`` waits that long and tells whether the server is closing.
        """
        run_dir = self.run_dir(workflow, run_id)
        events = resolve_inside(run_dir, "events.jsonl")
        # Read the size first: an event written meanwhile is then sent twice instead of lost.
        offset = events.stat().st_size
        snapshot = self.run_detail(workflow, run_id)
        yield "snapshot", snapshot
        finished = snapshot["status"] not in {"running", "pending"}
        while True:
            # Ask before reading: a run that stops being active has already written its last event.
            active = self.is_active(run_dir)
            with events.open("rb") as fh:
                if events.stat().st_size < offset:
                    offset = 0
                fh.seek(offset)
                complete, newline, _ = fh.read().rpartition(b"\n")
            offset += len(complete) + len(newline)
            lines = [line for line in complete.split(b"\n") if line.strip()]
            for line in lines:
                try:
                    event = json.loads(line)
                except ValueError:
                    continue
                finished = event.get("event") in _FINAL_EVENTS
                yield "run_event", event
            if finished and not active:
                yield "end", {"run_id": run_dir.name}
                return
            if not lines:
                yield None
            if stopped(poll):
                return

    # Starting and stopping runs

    def is_active(self, run_dir: Path) -> bool:
        with self._lock:
            return run_dir in self._active

    def _check_owned(self, wf: ValidatedWorkflow, runs: Path) -> None:
        """Refuse a workflow whose results would go somewhere else than ``runs``."""
        if _norm_path(runs_root(wf.config.runtime.experiments_dir, wf.name)) != runs:
            raise WebError(
                409,
                "YAM-CFG-012",
                f"Workflow '{wf.name}' does not write its runs to '{runs}'.",
                hint="Check `name:` and `runtime.experiments_dir` in the YAML, then restart the server.",
            )

    def start_run(self, *, use_cache: bool = True) -> dict[str, Any]:
        """Start a new run of the configured workflow in the background."""
        if self.workflow_path is None:
            raise WebError(
                409, "YAM-CFG-004", "No workflow YAML was given to this server.", hint="Start it with `yamelias serve <workflow.yml>`."
            )
        inventory = self.inventory()
        wf = _load_runnable_workflow(self.workflow_path, check_files=False, inventory=inventory)
        self.workflow_name = wf.name
        runs = resolve_inside(self.experiments_dir, wf.name, "runs")
        self._check_owned(wf, runs)
        run_dir = _norm_path(_load_resume_state(wf, None)[0])
        # Creating the run here gives its id at once. The runner then fills it as if it resumed an empty run.
        run_dir.mkdir(parents=True, exist_ok=True)
        (run_dir / "events.jsonl").touch()
        return self._launch(ManagedRun(wf.name, run_dir.name, run_dir, self.workflow_path, use_cache, inventory))

    def resume_run(self, workflow: str, run_id: str, *, force: bool = False) -> dict[str, Any]:
        """Resume a run in the background, with the configured workflow or the copy inside the run."""
        run_dir = self.run_dir(workflow, run_id)
        if self.is_active(run_dir):
            raise self._already_running(run_id)
        if not force and _summarize(run_dir)["status"] == "running":
            raise WebError(
                409,
                "YAM-RUN-018",
                f"Run '{run_id}' has not finished, and this server did not start it.",
                hint="Another process may be running it. If that process has stopped, resume with `force`.",
            )
        path = self.workflow_path or resolve_inside(run_dir, "workflow.resolved.yml")
        inventory = self.inventory()
        self._check_owned(_load_runnable_workflow(path, check_files=False, inventory=inventory), run_dir.parent)
        return self._launch(ManagedRun(workflow, run_dir.name, run_dir, path, inventory=inventory))

    @staticmethod
    def _already_running(run_id: str) -> WebError:
        return WebError(409, "YAM-RUN-017", f"Run '{run_id}' is already running in this server.")

    def _launch(self, run: ManagedRun) -> dict[str, Any]:
        with self._lock:
            if self._closed:
                raise WebError(503, "YAM-RUN-017", "The server is closing.")
            if run.run_dir in self._active:
                raise self._already_running(run.run_id)
            run.thread = threading.Thread(target=self._work, args=(run,), name=f"yamelias-{run.run_id}", daemon=True)
            self._active[run.run_dir] = run
            run.thread.start()
        return {"workflow": run.workflow, "run_id": run.run_id}

    def _work(self, run: ManagedRun) -> None:
        try:
            run_workflow(
                run.workflow_path,
                resume_run_id=str(run.run_dir),
                use_cache=run.use_cache,
                executor=run.executor,
                cancel_event=run.cancel_event,
                inventory=run.inventory,
                backends={**run.colab, "worker": self.hub.executor},
            )
        except (Exception, SystemExit) as exc:
            # Nobody waits for this thread: without this event the run would look alive forever.
            if not isinstance(exc, YameliasError):
                exc = StepExecutionError(code="YAM-RUN-000", stage="serve", cause=f"{type(exc).__name__}: {exc}")
            EventLog(run.run_dir / "events.jsonl", run_id=run.run_id).emit("run_failed", status="failed", error=exc.to_dict())
        finally:
            with self._lock:
                self._active.pop(run.run_dir, None)

    def cancel_run(self, workflow: str, run_id: str) -> dict[str, Any]:
        """Ask a run started by this server to stop."""
        run_dir = self.run_dir(workflow, run_id)
        with self._lock:
            run = self._active.get(run_dir)
        if run is None:
            raise WebError(409, "YAM-RUN-017", f"Run '{run_id}' is not running in this server, so it cannot be cancelled here.")
        run.cancel_event.set()
        run.executor.cancel_all()
        return {"workflow": workflow, "run_id": run_dir.name, "cancelling": True}

    def close(self, timeout: float = 15.0) -> None:
        """Cancel the runs started here and wait for them, so that no job is left without its runner.

        ``timeout`` does not apply to a run with a paid Colab runtime: it is always closed first.
        """
        with self._lock:
            self._closed = True
            runs = list(self._active.values())
        for run in runs:
            run.cancel_event.set()
            run.executor.cancel_all()
        deadline = time.monotonic() + timeout
        # The paid ones first: Ctrl+C while waiting for another run must not leave them behind.
        for run in sorted(runs, key=ManagedRun.has_paid_runtime, reverse=True):
            run.wait(deadline)
        self.hub.close()
