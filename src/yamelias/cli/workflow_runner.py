"""Workflow DAG runner: 3-zone layout, Overwatch staging, semantic cache, --resume, and --check (C1-C4)."""

from __future__ import annotations

import json
import shutil
import threading
import uuid
from datetime import datetime
from pathlib import Path
from typing import Any

import yaml

from yamelias.core.cache import (
    SemanticCache,
    cache_root,
    compute_semantic_cache_key,
    extract_with_file_digests,
    from_relative_paths,
    resolve_device_class,
    runs_root,
    safe_job_relpath,
    sha256_path,
    workflow_root,
    write_latest_pointer,
)
from yamelias.core.errors import ConfigError, DataError, YameliasError
from yamelias.core.events import EventLog, summarize_run_events
from yamelias.core.executor import Executor, JobSpec, LocalProcessExecutor
from yamelias.core.leaderboard import write_leaderboard_csv
from yamelias.core.manifest import sha256_file
from yamelias.core.overwatch import ArtifactOverwatch, StagedInputs
from yamelias.core.registry import StepDescriptor
from yamelias.core.workflow import ExpandedJob, ValidatedWorkflow, load_and_validate_workflow


def _load_runnable_workflow(workflow_path: str | Path, *, check_files: bool) -> ValidatedWorkflow:
    wf = load_and_validate_workflow(workflow_path, check_files=check_files)
    if wf.config.inputs:
        raise ConfigError(
            code="YAM-CFG-015",
            origin="workflow.inputs",
            cause=f"'{workflow_path}' is a reusable template and needs inputs: {', '.join(wf.config.inputs)}.",
            hint="Use it from another workflow with a `workflow:` job that passes `inputs:`.",
        )
    return wf


def _load_resume_state(wf: ValidatedWorkflow, resume_run_id: str | None) -> tuple[Path, dict[str, dict[str, Any]]]:
    base_runs = runs_root(wf.config.runtime.experiments_dir, wf.name)
    if resume_run_id is None:
        run_id = f"run_{datetime.now().strftime('%Y-%m-%d_%H-%M-%S')}_{uuid.uuid4().hex[:6]}"
        return base_runs / run_id, {}
    target = Path(resume_run_id)
    run_dir = target.resolve() if target.is_dir() else (base_runs / resume_run_id).resolve()
    if not (run_dir / "events.jsonl").is_file():
        raise DataError(
            code="YAM-DAT-007",
            origin=str(run_dir),
            cause=f"Cannot resume run '{resume_run_id}': no events.jsonl found in '{run_dir}'.",
            hint="Pass an existing run_id from experiments/<workflow>/runs/ or a valid run directory path.",
        )
    prev = summarize_run_events(run_dir)
    return run_dir, prev.get("jobs") or {}


def _outputs_exist(outputs: dict[str, Any]) -> bool:
    if not outputs:
        return False
    for val in outputs.values():
        if isinstance(val, str) and val and not Path(val).exists():
            return False
        if isinstance(val, list):
            for item in val:
                if isinstance(item, str) and item and not Path(item).exists():
                    return False
    return True


def _load_job_leaderboard_rows(job_dir: Path, job_id: str) -> list[dict[str, Any]]:
    for filename in ("leaderboard_rows.json", "job_result.json"):
        path = job_dir / filename
        if not path.is_file():
            continue
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, UnicodeDecodeError, json.JSONDecodeError):
            continue
        rows = data if isinstance(data, list) else (data.get("leaderboard_rows") if isinstance(data, dict) else None)
        if isinstance(rows, list):
            return [{**r, "job_id": job_id} for r in rows if isinstance(r, dict)]
    return []


def _digest_paths(value: Any) -> Any:
    if isinstance(value, list):
        return [_digest_paths(item) for item in value]
    if isinstance(value, dict):
        return {name: _digest_paths(item) for name, item in value.items()}
    return sha256_path(value)


def _files_in_settings(value: Any, name: str = "with") -> dict[str, str]:
    """Hash every setting that points to a local file or a non-ancestor folder."""
    if isinstance(value, dict | list):
        inside = value.items() if isinstance(value, dict) else enumerate(value)
        return {key: sha for part, item in inside for key, sha in _files_in_settings(item, f"{name}.{part}").items()}
    if not isinstance(value, str):
        return {}
    raw = value.strip()
    if not raw or raw in {".", "..", "/", "\\"}:
        return {}
    try:
        path = Path(raw)
        if path.is_file():
            return {name: sha256_path(path)}
        if path.is_dir():
            resolved = path.resolve()
            cwd = Path.cwd().resolve()
            # Never hash the working directory itself or any ancestor/root folder.
            if resolved != cwd and not cwd.is_relative_to(resolved):
                return {name: sha256_path(resolved)}
        return {}
    except (OSError, ValueError):  # a long text is not a path
        return {}


def _job_digests(job: ExpandedJob, spec: StepDescriptor, staged: StagedInputs) -> dict[str, Any]:
    """Return the content hash of everything ``job`` reads, for its cache key."""
    digests = {**staged.digests, **extract_with_file_digests(job.step, job.with_config)}
    if spec.run_fn is not None:
        # Nobody knows which settings of a custom step are files, and it can read outputs that hold several paths.
        digests.update(_files_in_settings(job.with_config))
        digests.update({k: _digest_paths(v) for k, v in staged.resolved.items() if isinstance(v, list | dict)})
    return digests


def _preview_input_digests(
    job: ExpandedJob,
    spec: StepDescriptor,
    produced_outputs: dict[str, dict[str, Any]],
    overwatch: ArtifactOverwatch,
) -> dict[str, Any] | None:
    """Compute input digests for ``--check``; returns None if any upstream output is not yet known."""
    try:
        staged = overwatch.stage_inputs(job, produced_outputs, event_log=None)
        return _job_digests(job, spec, staged)
    except Exception:
        return None


def plan_workflow_run(
    workflow_path: str | Path,
    *,
    resume_run_id: str | None = None,
    use_cache: bool = True,
) -> dict[str, Any]:
    """Preview which workflow jobs will hit cache vs execute/invalidate without running compute."""
    wf = _load_runnable_workflow(workflow_path, check_files=True)
    steps = wf.steps
    device_class = resolve_device_class(wf.config.runtime.device)
    cache = SemanticCache(cache_root(wf.config.runtime.experiments_dir))
    overwatch = ArtifactOverwatch(matrix_groups=wf.matrix_groups)

    prev_jobs: dict[str, dict[str, Any]] = {}
    if resume_run_id is not None:
        _, prev_jobs = _load_resume_state(wf, resume_run_id)

    known_outputs: dict[str, dict[str, Any]] = {}
    plan_jobs: list[dict[str, Any]] = []
    invalidated: set[str] = set()

    for jid in wf.execution_order:
        job = wf.jobs[jid]
        spec = steps[job.step]
        upstream_invalid = any(dep in invalidated for dep in wf.dependencies[jid])
        digests = None if upstream_invalid else _preview_input_digests(job, spec, known_outputs, overwatch)
        cache_key = (
            compute_semantic_cache_key(
                step_name=job.step,
                step_version=spec.step_version,
                with_config=job.with_config,
                input_digests=digests,
                random_state=wf.config.runtime.random_state,
                device_class=device_class,
                device_sensitive=spec.device_sensitive,
                redact_samples=job.redact_samples,
                strip_operational=spec.run_fn is None,
            )
            if (digests is not None and spec.cacheable)
            else None
        )
        prev = prev_jobs.get(jid)
        action, reason = "execute", "not cached"
        if upstream_invalid:
            action = "invalidated" if prev else "execute"
            reason = "upstream dependency invalidated"
            invalidated.add(jid)
        elif not spec.cacheable:
            action, reason = "execute", "step is not cacheable"
            invalidated.add(jid)
        elif prev and prev.get("status") in {"ok", "cached"} and prev.get("cache_key") == cache_key and _outputs_exist(prev.get("outputs") or {}):
            action, reason = "cached", "resumed matching job"
            known_outputs[jid] = dict(prev.get("outputs") or {})
        elif prev and prev.get("cache_key") and prev.get("cache_key") != cache_key:
            action, reason = "invalidated", "semantic cache key changed"
            invalidated.add(jid)
        elif use_cache and cache_key and (entry := cache.lookup(cache_key)) is not None:
            action, reason = "cached", "cache hit in .cache"
            art_root = cache.entry_dir(cache_key) / "artifacts"
            known_outputs[jid] = from_relative_paths(entry.get("outputs_rel") or {}, art_root)
        else:
            invalidated.add(jid)

        plan_jobs.append(
            {
                "job_id": jid,
                "step": job.step,
                "action": action,
                "reason": reason,
                "cache_key": cache_key,
                "dependencies": list(wf.dependencies[jid]),
            }
        )

    return {
        "mode": "check",
        "workflow": wf.name,
        "resume_run_id": resume_run_id,
        "use_cache": use_cache,
        "plugins": wf.active_plugins,
        "jobs": plan_jobs,
        "composite_groups": wf.composite_groups,
        "composite_outputs": wf.composite_outputs,
    }


def _execute_with_retries(
    job: ExpandedJob,
    *,
    run_id: str,
    job_dir: Path,
    resolved_inputs: dict[str, Any],
    runtime_dump: dict[str, Any],
    plugins_dump: dict[str, Any],
    cache_key: str | None,
    executor: Executor,
    event_log: EventLog,
    cancel_event: threading.Event | None,
) -> Any:
    timeout_s = job.timeout_minutes * 60.0 if job.timeout_minutes is not None else None
    with_payload = {
        **job.with_config,
        "__runtime__": runtime_dump,
        "__redact_samples__": job.redact_samples,
        "__plugins__": plugins_dump,
    }
    last_result = None
    for attempt in range(1, job.retries + 2):
        # Clear any previously hardlinked files so re-execution never mutates .cache or other runs (C3).
        if job_dir.exists():
            shutil.rmtree(job_dir)
        job_dir.mkdir(parents=True, exist_ok=True)
        event_log.emit("queued", job_id=job.job_id, step=job.step, attempt=attempt)
        spec = JobSpec(
            job_id=job.job_id,
            step=job.step,
            run_id=run_id,
            job_dir=job_dir,
            with_config=with_payload,
            attempt=attempt,
            timeout_seconds=timeout_s,
            runs_on=job.runs_on,
            cache_key=cache_key,
        )
        last_result = executor.submit(spec, resolved_inputs, event_log=event_log, cancel_event=cancel_event)
        if last_result.status in {"ok", "cancelled"}:
            return last_result
    return last_result


def _write_workflow_manifest(
    run_dir: Path,
    *,
    wf: ValidatedWorkflow,
    run_id: str,
    run_status: str,
    job_states: dict[str, dict[str, Any]],
    leaderboard_path: Path | None,
    saved: dict[str, dict[str, Any]] | None = None,
) -> Path:
    artifacts: dict[str, str] = {"events": sha256_file(run_dir / "events.jsonl")}
    if leaderboard_path is not None and leaderboard_path.is_file():
        artifacts["leaderboard"] = sha256_file(leaderboard_path)
    payload = {
        "schema_version": "1.0",
        "mode": "workflow",
        "workflow": wf.name,
        "run_id": run_id,
        "status": run_status,
        "plugins": wf.active_plugins,
        "execution_order": list(wf.execution_order),
        "jobs": job_states,
        "composite_groups": wf.composite_groups,
        "composite_outputs": wf.composite_outputs,
        "saved": dict(saved or {}),
        "artifacts": artifacts,
    }
    manifest_path = run_dir / "manifest.json"
    manifest_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return manifest_path


def _try_cache_or_resume(
    job: ExpandedJob,
    *,
    run_id: str,
    cache_key: str | None,
    job_dir: Path,
    prev_job: dict[str, Any] | None,
    cache: SemanticCache,
    use_cache: bool,
    step_cacheable: bool,
    event_log: EventLog,
) -> tuple[dict[str, Any], dict[str, Any], list[dict[str, Any]]] | None:
    if prev_job and prev_job.get("status") in {"ok", "cached"}:
        if cache_key and prev_job.get("cache_key") == cache_key and _outputs_exist(prev_job.get("outputs") or {}):
            outputs = dict(prev_job.get("outputs") or {})
            event_log.emit("cached", job_id=job.job_id, step=job.step, data={"cache_key": cache_key, "outputs": outputs})
            return outputs, {}, _load_job_leaderboard_rows(job_dir, job.job_id)
        event_log.emit(
            "invalidated",
            job_id=job.job_id,
            step=job.step,
            data={"previous_cache_key": prev_job.get("cache_key"), "cache_key": cache_key},
        )
    if use_cache and step_cacheable and cache_key and cache.lookup(cache_key) is not None:
        outputs, metrics, lb_rows = cache.materialize(cache_key, job_dir, job_id=job.job_id, run_id=run_id)
        event_log.emit("cache_hit", job_id=job.job_id, step=job.step, data={"cache_key": cache_key})
        event_log.emit("cached", job_id=job.job_id, step=job.step, data={"cache_key": cache_key, "outputs": outputs})
        return outputs, metrics, lb_rows
    return None


def _run_one_job(
    job: ExpandedJob,
    *,
    wf: ValidatedWorkflow,
    run_id: str,
    run_dir: Path,
    spec: StepDescriptor,
    device_class: str,
    runtime_dump: dict[str, Any],
    overwatch: ArtifactOverwatch,
    cache: SemanticCache,
    use_cache: bool,
    prev_job: dict[str, Any] | None,
    produced: dict[str, dict[str, Any]],
    tainted_jobs: set[str],
    executor: Executor,
    event_log: EventLog,
    cancel_event: threading.Event | None,
) -> tuple[dict[str, Any], list[dict[str, Any]], bool]:
    """Execute or reuse one job, returning ``(job_state, leaderboard_rows, blocking_failure)``."""
    job_dir = run_dir / "jobs" / safe_job_relpath(job.job_id)
    try:
        staged = overwatch.stage_inputs(job, produced, tainted_jobs=tainted_jobs, event_log=event_log)
    except YameliasError as exc:
        err = exc.to_dict()
        event_log.emit("failed", job_id=job.job_id, step=job.step, error=err)
        return {"status": "failed", "step": job.step, "error": err}, [], not job.continue_on_error

    if staged.tainted:
        tainted_jobs.add(job.job_id)
    all_digests = _job_digests(job, spec, staged)
    cache_key = (
        compute_semantic_cache_key(
            step_name=job.step,
            step_version=spec.step_version,
            with_config=job.with_config,
            input_digests=all_digests,
            random_state=wf.config.runtime.random_state,
            device_class=device_class,
            device_sensitive=spec.device_sensitive,
            redact_samples=job.redact_samples,
            strip_operational=spec.run_fn is None,
        )
        if spec.cacheable
        else None
    )
    cached = _try_cache_or_resume(
        job,
        run_id=run_id,
        cache_key=cache_key,
        job_dir=job_dir,
        prev_job=prev_job,
        cache=cache,
        use_cache=use_cache,
        step_cacheable=spec.cacheable,
        event_log=event_log,
    )
    if cached is not None:
        outputs, _, lb_rows = cached
        produced[job.job_id] = outputs
        state = {"status": "cached", "step": job.step, "cache_key": cache_key, "outputs": outputs, "tainted": staged.tainted}
        return state, lb_rows, False

    res = _execute_with_retries(
        job,
        run_id=run_id,
        job_dir=job_dir,
        resolved_inputs=staged.resolved,
        runtime_dump=runtime_dump,
        plugins_dump=wf.config.plugins.model_dump(mode="json"),
        cache_key=cache_key,
        executor=executor,
        event_log=event_log,
        cancel_event=cancel_event,
    )
    if res.status == "ok":
        produced[job.job_id] = res.outputs
        if use_cache and spec.cacheable and cache_key:
            cache.store(
                cache_key,
                step=job.step,
                job_dir=job_dir,
                outputs=res.outputs,
                metrics=res.metrics,
                leaderboard_rows=res.leaderboard_rows,
                plugins=wf.active_plugins,
            )
        state = {"status": "ok", "step": job.step, "cache_key": cache_key, "outputs": res.outputs, "tainted": staged.tainted}
        return state, res.leaderboard_rows, False
    if res.status == "cancelled":
        return {"status": "cancelled", "step": job.step, "error": res.error}, [], False
    return {"status": "failed", "step": job.step, "error": res.error}, [], not job.continue_on_error


def _is_report_redacted(
    job: ExpandedJob,
    *,
    wf: ValidatedWorkflow,
    steps: dict[str, Any],
    tainted_jobs: set[str],
    redacted_reports: set[str],
) -> bool:
    if job.step == "merge_reports":
        deps = wf.dependencies[job.job_id]
        if not deps:
            return False
        tainted_deps = [d for d in deps if d in tainted_jobs]
        checked = tainted_deps if tainted_deps else deps
        return all(d in redacted_reports for d in checked)
    return bool(job.redact_samples and steps[job.step].supports_redaction)


def _promote_workflow_saves(
    wf: ValidatedWorkflow,
    *,
    run_id: str,
    run_dir: Path,
    wf_root: Path,
    overwatch: ArtifactOverwatch,
    produced: dict[str, dict[str, Any]],
    tainted_jobs: set[str],
    redacted_reports: set[str],
    event_log: EventLog,
) -> dict[str, dict[str, Any]]:
    try:
        return overwatch.promote_saves(
            workflow_name=wf.name,
            run_id=run_id,
            save_rules=wf.save_rules,
            storage_roots=wf.config.storage_roots,
            produced_outputs=produced,
            tainted_jobs=tainted_jobs,
            redacted_reports=redacted_reports,
            event_log=event_log,
        )
    except Exception:
        event_log.emit("run_failed", status="failed")
        write_latest_pointer(wf_root, run_id=run_id, run_dir=run_dir)
        raise


def _init_workflow_run(
    workflow_path: str | Path,
    resume_run_id: str | None,
) -> tuple[ValidatedWorkflow, Path, Path, dict[str, dict[str, Any]], EventLog]:
    wf = _load_runnable_workflow(workflow_path, check_files=False)
    run_dir, prev_jobs = _load_resume_state(wf, resume_run_id)
    run_dir.mkdir(parents=True, exist_ok=True)
    wf_root = workflow_root(wf.config.runtime.experiments_dir, wf.name)
    write_latest_pointer(wf_root, run_id=run_dir.name, run_dir=run_dir)
    (run_dir / "workflow.resolved.yml").write_text(
        yaml.safe_dump(wf.config.model_dump(mode="json", by_alias=True), sort_keys=False, allow_unicode=True),
        encoding="utf-8",
    )
    event_log = EventLog(run_dir / "events.jsonl", run_id=run_dir.name)
    event_log.emit("run_started", data={"workflow": wf.name, "resumed": resume_run_id is not None})
    return wf, run_dir, wf_root, prev_jobs, event_log


def run_workflow(
    workflow_path: str | Path,
    *,
    resume_run_id: str | None = None,
    use_cache: bool = True,
    executor: Executor | None = None,
    cancel_event: threading.Event | None = None,
) -> dict[str, Any]:
    """Execute a validated ``jobs:`` workflow in 3-zone layout with Overwatch and caching."""
    wf, run_dir, wf_root, prev_jobs, event_log = _init_workflow_run(workflow_path, resume_run_id)
    run_id = run_dir.name
    steps = wf.steps
    exec_impl = executor if executor is not None else LocalProcessExecutor()
    cache = SemanticCache(cache_root(wf.config.runtime.experiments_dir))
    overwatch = ArtifactOverwatch(matrix_groups=wf.matrix_groups)
    device_class = resolve_device_class(wf.config.runtime.device)
    runtime_dump = wf.config.runtime.model_dump(mode="json")

    produced: dict[str, dict[str, Any]] = {}
    tainted_jobs: set[str] = set()
    redacted_reports: set[str] = set()
    job_states: dict[str, dict[str, Any]] = {}
    failed_blocking: list[str] = []
    cancelled_any = False
    leaderboard_rows: list[dict[str, Any]] = []

    for jid in wf.execution_order:
        job = wf.jobs[jid]
        bad_deps = [d for d in wf.dependencies[jid] if job_states.get(d, {}).get("status") not in {"ok", "cached"}]
        if bad_deps:
            job_states[jid] = {"status": "skipped", "step": job.step, "reason": f"upstream failed/skipped: {bad_deps}"}
            continue
        state, lb_rows, blocking_fail = _run_one_job(
            job,
            wf=wf,
            run_id=run_id,
            run_dir=run_dir,
            spec=steps[job.step],
            device_class=device_class,
            runtime_dump=runtime_dump,
            overwatch=overwatch,
            cache=cache,
            use_cache=use_cache,
            prev_job=prev_jobs.get(jid),
            produced=produced,
            tainted_jobs=tainted_jobs,
            executor=exec_impl,
            event_log=event_log,
            cancel_event=cancel_event,
        )
        job_states[jid] = state
        leaderboard_rows.extend(lb_rows)
        if state["status"] in {"ok", "cached"} and _is_report_redacted(
            job, wf=wf, steps=steps, tainted_jobs=tainted_jobs, redacted_reports=redacted_reports
        ):
            redacted_reports.add(jid)
        cancelled_any = cancelled_any or (state["status"] == "cancelled")
        if blocking_fail:
            failed_blocking.append(jid)

    saved = (
        _promote_workflow_saves(
            wf,
            run_id=run_id,
            run_dir=run_dir,
            wf_root=wf_root,
            overwatch=overwatch,
            produced=produced,
            tainted_jobs=tainted_jobs,
            redacted_reports=redacted_reports,
            event_log=event_log,
        )
        if (wf.config.save and not failed_blocking and not cancelled_any)
        else {}
    )
    run_status = "cancelled" if cancelled_any else ("failed" if failed_blocking else "ok")
    lb_path = write_leaderboard_csv(leaderboard_rows, run_dir / "leaderboard.csv") if leaderboard_rows else None
    manifest_path = _write_workflow_manifest(
        run_dir, wf=wf, run_id=run_id, run_status=run_status, job_states=job_states, leaderboard_path=lb_path, saved=saved
    )
    event_log.emit(
        "run_cancelled" if cancelled_any else ("run_failed" if failed_blocking else "run_finished"), status=run_status
    )
    write_latest_pointer(wf_root, run_id=run_id, run_dir=run_dir)
    return {
        "mode": "workflow",
        "workflow": wf.name,
        "run_id": run_id,
        "run_dir": str(run_dir),
        "run_status": run_status,
        "manifest": str(manifest_path),
        "leaderboard": str(lb_path) if lb_path else None,
        "saved": saved,
        "jobs": job_states,
    }
