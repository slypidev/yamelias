"""Flat `jobs:` YAML workflow schema, matrix expander, and static DAG validator (C1, C2, C4, C5)."""

from __future__ import annotations

import copy
import itertools
import re
from collections import deque
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from yamelias.core.config import (
    DatasetCleaningConfig,
    PluginsConfig,
    RuntimeConfig,
    expand_env_vars,
    read_config_file,
)
from yamelias.core.errors import ConfigError
from yamelias.core.options import validate_settings
from yamelias.core.registry import StepDescriptor, workflow_steps

_LEGACY_STAGE_KEYS: frozenset[str] = frozenset(
    {"preprocessing", "wordclouds", "topic_modeling", "classification", "llm", "rag", "storage"}
)
_SAFE_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]*$")
_LIST_PORT_ITEM_KINDS: dict[str, set[str]] = {
    "file_list": {"file", "dataset"},
    "html_report_list": {"html_report"},
}
_SCALAR_COMPAT: dict[str, set[str]] = {
    "dataset": {"dataset", "file"},
    "settings": {"settings", "file"},
    "html_report": {"html_report", "file"},
}


class StorageRootConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    path: str
    allow_private: bool = True
    ephemeral: bool = False

    @field_validator("path")
    @classmethod
    def _non_empty_path(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("Storage root path cannot be empty.")
        return value


class SaveRuleConfig(BaseModel):
    model_config = ConfigDict(extra="forbid", populate_by_name=True)

    from_job: str = Field(alias="from")
    output: str
    to: str
    redact_samples: bool = False


class InputRef(BaseModel):
    """Explicit upstream output reference: ``{from: <job_id>, output: <slot>}``."""

    model_config = ConfigDict(extra="forbid", populate_by_name=True)

    from_job: str = Field(alias="from")
    output: str


class FileInputSpec(BaseModel):
    """Path input with optional privacy taint flag: ``{path: ..., private: true}``."""

    model_config = ConfigDict(extra="forbid")

    path: str
    private: bool = False


class JobDefinition(BaseModel):
    model_config = ConfigDict(extra="forbid", populate_by_name=True)

    step: str | None = None
    workflow: str | None = None
    inputs: dict[str, Any] = Field(default_factory=dict)
    with_config: dict[str, Any] = Field(default_factory=dict, alias="with")
    needs: list[str] = Field(default_factory=list)
    runs_on: str = "local"
    matrix: dict[str, list[Any]] = Field(default_factory=dict)
    retries: int = Field(default=0, ge=0, le=10)
    timeout_minutes: float | None = Field(default=None, gt=0)
    continue_on_error: bool = False
    private: bool = False
    redact_samples: bool = False

    @field_validator("needs", mode="before")
    @classmethod
    def _coerce_needs(cls, value: Any) -> Any:
        if isinstance(value, str):
            return [value]
        return value

    @field_validator("matrix")
    @classmethod
    def _validate_matrix(cls, value: dict[str, list[Any]]) -> dict[str, list[Any]]:
        for key, items in value.items():
            if not isinstance(items, list) or not items:
                raise ValueError(f"matrix.{key} must be a non-empty list.")
        return value

    @model_validator(mode="after")
    def _check_step_or_workflow(self) -> JobDefinition:
        if self.step and self.workflow:
            raise ValueError("A job cannot declare both 'step' and 'workflow'.")
        if self.workflow:
            raise ValueError("Nested 'workflow:' templates are not supported in Phase 1 flat workflows yet.")
        if not self.step or not self.step.strip():
            raise ValueError("Every job must declare a non-empty 'step'.")
        return self


class WorkflowConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    name: str = "workflow"
    runtime: RuntimeConfig = Field(default_factory=RuntimeConfig)
    plugins: PluginsConfig = Field(default_factory=PluginsConfig)
    storage_roots: dict[str, StorageRootConfig] = Field(default_factory=dict)
    jobs: dict[str, JobDefinition]
    save: dict[str, SaveRuleConfig] = Field(default_factory=dict)

    @field_validator("name")
    @classmethod
    def _safe_workflow_name(cls, value: str) -> str:
        if not _SAFE_ID_RE.fullmatch(value) or ".." in value:
            raise ValueError(
                f"Invalid workflow name {value!r}: use letters, digits, '.', '_' or '-' (no path separators or '..')."
            )
        return value

    @field_validator("jobs")
    @classmethod
    def _non_empty_jobs(cls, value: dict[str, JobDefinition]) -> dict[str, JobDefinition]:
        if not value:
            raise ValueError("Workflow 'jobs:' must define at least one job.")
        seen_lower: dict[str, str] = {}
        for job_id in value:
            if not _SAFE_ID_RE.fullmatch(job_id) or ".." in job_id:
                raise ValueError(
                    f"Invalid job id {job_id!r}: use letters, digits, '.', '_' or '-' (no brackets, slashes or '..')."
                )
            low = job_id.lower()
            if low in seen_lower:
                raise ValueError(
                    f"Duplicate job id differing only by case: {seen_lower[low]!r} and {job_id!r}."
                )
            seen_lower[low] = job_id
        return value

    @field_validator("save")
    @classmethod
    def _safe_save_names(cls, value: dict[str, SaveRuleConfig]) -> dict[str, SaveRuleConfig]:
        for save_name in value:
            if not _SAFE_ID_RE.fullmatch(save_name) or ".." in save_name:
                raise ValueError(
                    f"Invalid save key {save_name!r}: use letters, digits, '.', '_' or '-' (no path separators or '..')."
                )
        return value


@dataclass(frozen=True)
class ExpandedJob:
    job_id: str
    template_id: str
    step: str
    inputs: dict[str, Any]
    with_config: dict[str, Any]
    needs: tuple[str, ...]
    runs_on: str
    retries: int
    timeout_minutes: float | None
    continue_on_error: bool
    private: bool
    redact_samples: bool
    matrix_values: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class ValidatedWorkflow:
    name: str
    config: WorkflowConfig
    jobs: dict[str, ExpandedJob]
    matrix_groups: dict[str, tuple[str, ...]]
    dependencies: dict[str, tuple[str, ...]]
    execution_order: tuple[str, ...]
    edges: tuple[dict[str, str], ...]
    source_path: Path | None = None


def is_workflow_yaml(raw: dict[str, Any]) -> bool:
    """Return True when a parsed YAML mapping declares ``jobs:`` workflow syntax."""
    return isinstance(raw, dict) and "jobs" in raw


def _strip_extension_keys(raw: dict[str, Any]) -> dict[str, Any]:
    return {k: v for k, v in raw.items() if not str(k).startswith("x-")}


def _set_dotted(target: dict[str, Any], key: str, value: Any) -> None:
    parts = key.split(".")
    cur = target
    for part in parts[:-1]:
        nxt = cur.get(part)
        if not isinstance(nxt, dict):
            nxt = {}
            cur[part] = nxt
        cur = nxt
    cur[parts[-1]] = copy.deepcopy(value)


def _expand_matrix_jobs(cfg: WorkflowConfig) -> tuple[dict[str, ExpandedJob], dict[str, tuple[str, ...]]]:
    expanded: dict[str, ExpandedJob] = {}
    groups: dict[str, tuple[str, ...]] = {}
    for job_id, job in cfg.jobs.items():
        if not job.matrix:
            expanded[job_id] = ExpandedJob(
                job_id=job_id,
                template_id=job_id,
                step=job.step or "",
                inputs=copy.deepcopy(job.inputs),
                with_config=copy.deepcopy(job.with_config),
                needs=tuple(job.needs),
                runs_on=job.runs_on,
                retries=job.retries,
                timeout_minutes=job.timeout_minutes,
                continue_on_error=job.continue_on_error,
                private=job.private,
                redact_samples=job.redact_samples,
            )
            groups[job_id] = (job_id,)
            continue

        keys = sorted(job.matrix)
        cell_ids: list[str] = []
        for combo in itertools.product(*(job.matrix[k] for k in keys)):
            params = dict(zip(keys, combo))
            suffix = ",".join(f"{k}={params[k]}" for k in keys)
            cell_id = f"{job_id}[{suffix}]"
            if cell_id in expanded:
                raise ConfigError(
                    code="YAM-CFG-015",
                    origin=f"jobs.{job_id}.matrix",
                    cause=f"Matrix expansion produced duplicate cell id '{cell_id}'.",
                )
            cell_with = copy.deepcopy(job.with_config)
            for k, v in params.items():
                _set_dotted(cell_with, k, v)
            expanded[cell_id] = ExpandedJob(
                job_id=cell_id,
                template_id=job_id,
                step=job.step or "",
                inputs=copy.deepcopy(job.inputs),
                with_config=cell_with,
                needs=tuple(job.needs),
                runs_on=job.runs_on,
                retries=job.retries,
                timeout_minutes=job.timeout_minutes,
                continue_on_error=job.continue_on_error,
                private=job.private,
                redact_samples=job.redact_samples,
                matrix_values=params,
            )
            cell_ids.append(cell_id)
        groups[job_id] = tuple(cell_ids)
    return expanded, groups


def _parse_input_item(item: Any, *, origin: str) -> tuple[str, Any, bool]:
    """Return ``('file', path_str, private)`` or ``('ref', InputRef, False)``."""
    if isinstance(item, str):
        if not item.strip():
            raise ConfigError(code="YAM-CFG-015", origin=origin, cause="Input file path cannot be empty.")
        return "file", item, False
    if isinstance(item, dict):
        if "from" in item or "output" in item:
            return "ref", validate_settings(InputRef, item), False
        if "path" in item:
            spec = validate_settings(FileInputSpec, item)
            return "file", spec.path, spec.private
    raise ConfigError(
        code="YAM-CFG-015",
        origin=origin,
        cause=f"Invalid input value {item!r}: expected a file path, {{path, private}}, or {{from, output}}.",
    )


def _check_port_compatible(producer_kind: str, consumer_kind: str, *, origin: str, is_list: bool) -> None:
    if is_list:
        allowed = _LIST_PORT_ITEM_KINDS.get(consumer_kind, {consumer_kind})
        if producer_kind not in allowed:
            raise ConfigError(
                code="YAM-CFG-015",
                origin=origin,
                cause=f"Incompatible port types: cannot wire '{producer_kind}' into list input '{consumer_kind}'.",
            )
        return
    allowed = _SCALAR_COMPAT.get(consumer_kind, {consumer_kind})
    if producer_kind not in allowed:
        raise ConfigError(
            code="YAM-CFG-015",
            origin=origin,
            cause=f"Incompatible port types: cannot wire '{producer_kind}' into input '{consumer_kind}'.",
        )


def _validate_job_with(job: ExpandedJob, spec: StepDescriptor) -> None:
    if not job.with_config:
        return
    if job.step == "preprocessing" and "config" in job.with_config and "datasets" not in job.with_config:
        cleaned = {k: v for k, v in job.with_config.items() if k != "config"}
        if isinstance(job.with_config["config"], dict):
            validate_settings(DatasetCleaningConfig, job.with_config["config"])
        else:
            raise ConfigError(
                code="YAM-CFG-001",
                origin=f"jobs.{job.job_id}.with.config",
                cause="preprocessing 'with.config' must be a mapping.",
            )
        if cleaned:
            validate_settings(spec.config_model, cleaned)
        return
    validate_settings(spec.config_model, job.with_config)


def _resolve_ref_targets(
    ref: InputRef,
    *,
    is_list_slot: bool,
    jobs: dict[str, ExpandedJob],
    groups: dict[str, tuple[str, ...]],
    origin: str,
) -> list[str]:
    if ref.from_job in jobs:
        return [ref.from_job]
    if ref.from_job in groups:
        cells = list(groups[ref.from_job])
        if len(cells) > 1 and not is_list_slot:
            raise ConfigError(
                code="YAM-CFG-015",
                origin=origin,
                cause=f"Matrix job '{ref.from_job}' expands to {len(cells)} cells and cannot wire into a single input slot.",
                hint=f"Reference a specific cell (e.g. '{cells[0]}') or wire into a list input slot.",
            )
        return cells
    raise ConfigError(
        code="YAM-CFG-015",
        origin=origin,
        cause=f"Input references unknown upstream job '{ref.from_job}'.",
        hint=f"Available jobs: {', '.join(sorted(groups))}.",
    )


def _validate_job_inputs(
    job: ExpandedJob,
    spec: StepDescriptor,
    *,
    jobs: dict[str, ExpandedJob],
    groups: dict[str, tuple[str, ...]],
    steps: dict[str, StepDescriptor],
    check_files: bool,
) -> tuple[set[str], list[dict[str, str]], bool]:
    port_map = {p.name: p for p in spec.inputs}
    unknown = sorted(set(job.inputs) - set(port_map))
    if unknown:
        raise ConfigError(
            code="YAM-CFG-015",
            origin=f"jobs.{job.job_id}.inputs",
            cause=f"Step '{job.step}' has unknown input slot(s): {', '.join(unknown)}.",
            hint=f"Valid inputs for '{job.step}': {', '.join(sorted(port_map))}.",
        )
    deps: set[str] = set()
    edges: list[dict[str, str]] = []
    has_private_file = job.private

    for slot_name, raw_val in job.inputs.items():
        port = port_map[slot_name]
        is_list_slot = port.kind in _LIST_PORT_ITEM_KINDS
        items = raw_val if isinstance(raw_val, list) else [raw_val]
        if not is_list_slot and isinstance(raw_val, list):
            raise ConfigError(
                code="YAM-CFG-015",
                origin=f"jobs.{job.job_id}.inputs.{slot_name}",
                cause=f"Input '{slot_name}' expects a single '{port.kind}', not a list.",
            )
        if is_list_slot and port.required and not items:
            raise ConfigError(
                code="YAM-CFG-015",
                origin=f"jobs.{job.job_id}.inputs.{slot_name}",
                cause=f"Required list input '{slot_name}' cannot be empty.",
            )
        for idx, item in enumerate(items):
            origin = f"jobs.{job.job_id}.inputs.{slot_name}" + (f"[{idx}]" if is_list_slot else "")
            kind, parsed, priv = _parse_input_item(item, origin=origin)
            has_private_file = has_private_file or priv
            if kind == "file":
                _check_port_compatible("file", port.kind, origin=origin, is_list=is_list_slot)
                if check_files and not Path(parsed).exists():
                    raise ConfigError(code="YAM-CFG-006", origin=origin, cause=f"Input file not found: {parsed}")
                continue
            targets = _resolve_ref_targets(parsed, is_list_slot=is_list_slot, jobs=jobs, groups=groups, origin=origin)
            for prod_id in targets:
                prod_step = steps[jobs[prod_id].step]
                out_ports = {p.name: p for p in prod_step.outputs}
                if parsed.output not in out_ports:
                    raise ConfigError(
                        code="YAM-CFG-015",
                        origin=origin,
                        cause=f"Job '{prod_id}' (step '{prod_step.name}') has no output '{parsed.output}'.",
                        hint=f"Valid outputs: {', '.join(sorted(out_ports))}.",
                    )
                _check_port_compatible(out_ports[parsed.output].kind, port.kind, origin=origin, is_list=is_list_slot)
                deps.add(prod_id)
                edges.append({"from": prod_id, "output": parsed.output, "to": job.job_id, "input": slot_name})

    for port in spec.inputs:
        if not port.required or port.name in job.inputs:
            continue
        if job.step == "preprocessing" and port.name == "files" and job.with_config.get("datasets"):
            continue
        if job.step == "llm" and port.name == "data" and job.with_config.get("data"):
            continue
        raise ConfigError(
            code="YAM-CFG-015",
            origin=f"jobs.{job.job_id}.inputs",
            cause=f"Job '{job.job_id}' (step '{job.step}') is missing required input '{port.name}'.",
        )
    return deps, edges, has_private_file


def _topological_sort(jobs: dict[str, ExpandedJob], deps: dict[str, tuple[str, ...]]) -> tuple[str, ...]:
    in_degree = {jid: len(deps[jid]) for jid in jobs}
    downstream: dict[str, list[str]] = {jid: [] for jid in jobs}
    for jid, upstream in deps.items():
        for up in upstream:
            downstream[up].append(jid)

    queue: deque[str] = deque(jid for jid in jobs if in_degree[jid] == 0)
    order: list[str] = []
    while queue:
        cur = queue.popleft()
        order.append(cur)
        for nxt in downstream[cur]:
            in_degree[nxt] -= 1
            if in_degree[nxt] == 0:
                queue.append(nxt)

    if len(order) != len(jobs):
        stuck = sorted(jid for jid, deg in in_degree.items() if deg > 0)
        raise ConfigError(
            code="YAM-CFG-015",
            origin="workflow.jobs",
            cause=f"Dependency cycle detected among job(s): {', '.join(stuck)}.",
            hint="Remove circular 'needs' or '{from, output}' references so the workflow is a DAG.",
        )
    return tuple(order)


def _job_produces_redacted_report(
    job_id: str,
    jobs: dict[str, ExpandedJob],
    deps: dict[str, tuple[str, ...]],
    steps: dict[str, StepDescriptor],
) -> bool:
    job = jobs[job_id]
    if job.step == "merge_reports":
        upstream = deps.get(job_id, ())
        return bool(upstream) and all(_job_produces_redacted_report(u, jobs, deps, steps) for u in upstream)
    return bool(job.redact_samples and steps[job.step].supports_redaction)


def _validate_save_rules(
    cfg: WorkflowConfig,
    jobs: dict[str, ExpandedJob],
    groups: dict[str, tuple[str, ...]],
    deps: dict[str, tuple[str, ...]],
    steps: dict[str, StepDescriptor],
) -> None:
    for save_name, rule in cfg.save.items():
        origin = f"save.{save_name}"
        if rule.to.strip().lower() == "colab":
            raise ConfigError(
                code="YAM-CFG-015",
                origin=origin,
                cause="Colab is ephemeral and cannot be used as a 'save:' target.",
                hint="Promote outputs to a durable storage root defined in storage_roots or inventory.yml.",
            )
        root = cfg.storage_roots.get(rule.to)
        if root is not None and root.ephemeral:
            raise ConfigError(
                code="YAM-CFG-015",
                origin=origin,
                cause=f"Storage root '{rule.to}' is marked ephemeral=true and cannot be used as a 'save:' target.",
            )
        if root is None:
            raise ConfigError(
                code="YAM-CFG-015",
                origin=origin,
                cause=f"Unknown storage root '{rule.to}' in save.{save_name}.",
                hint=(
                    f"Defined storage_roots: {', '.join(sorted(cfg.storage_roots))}."
                    if cfg.storage_roots
                    else "Declare durable destinations under top-level 'storage_roots:'."
                ),
            )
        ref = InputRef.model_validate({"from": rule.from_job, "output": rule.output})
        targets = _resolve_ref_targets(ref, is_list_slot=False, jobs=jobs, groups=groups, origin=origin)
        prod_id = targets[0]
        prod_step = steps[jobs[prod_id].step]
        out_ports = {p.name: p for p in prod_step.outputs}
        if rule.output not in out_ports:
            raise ConfigError(
                code="YAM-CFG-015",
                origin=origin,
                cause=f"Job '{prod_id}' (step '{prod_step.name}') has no output '{rule.output}'.",
                hint=f"Valid outputs: {', '.join(sorted(out_ports))}.",
            )
        if rule.redact_samples:
            if rule.output != "report":
                raise ConfigError(
                    code="YAM-CFG-015",
                    origin=origin,
                    cause="save.<name>.redact_samples=true is only valid when saving a 'report' output.",
                )
            if not _job_produces_redacted_report(prod_id, jobs, deps, steps):
                raise ConfigError(
                    code="YAM-CFG-015",
                    origin=origin,
                    cause=f"save.{save_name}.redact_samples=true requires job '{prod_id}' (and any merged report producers) to set redact_samples: true.",
                    hint=f"Set redact_samples: true on job '{prod_id}' (supported on preprocessing, classification, llm, rag).",
                )


def validate_workflow_dict(
    raw: dict[str, Any],
    *,
    default_name: str = "workflow",
    check_files: bool = False,
    source_path: Path | None = None,
) -> ValidatedWorkflow:
    """Validate an already-parsed workflow dictionary into an executable ``ValidatedWorkflow``."""
    cleaned = _strip_extension_keys(raw)
    mixed = sorted(_LEGACY_STAGE_KEYS & set(cleaned))
    if mixed:
        raise ConfigError(
            code="YAM-CFG-015",
            origin="workflow",
            cause=f"Cannot mix 'jobs:' workflow mode with legacy top-level section(s): {', '.join(mixed)}.",
            hint="Use either flat 'jobs:' workflow syntax or legacy single-pipeline syntax, not both.",
        )
    if "name" not in cleaned:
        cleaned["name"] = default_name
    cfg = validate_settings(WorkflowConfig, cleaned)
    steps = workflow_steps()
    expanded, groups = _expand_matrix_jobs(cfg)

    for job in expanded.values():
        if job.step not in steps:
            raise ConfigError(
                code="YAM-CFG-001",
                origin=f"jobs.{job.job_id}.step",
                cause=f"Unknown workflow step '{job.step}'.",
                hint=f"Registered steps: {', '.join(sorted(steps))}.",
            )
        spec = steps[job.step]
        if job.redact_samples and not spec.supports_redaction and job.step != "merge_reports":
            supported = ", ".join(sorted(n for n, s in steps.items() if s.supports_redaction))
            raise ConfigError(
                code="YAM-CFG-015",
                origin=f"jobs.{job.job_id}.redact_samples",
                cause=f"Step '{job.step}' does not support redact_samples=true.",
                hint=f"Steps supporting redact_samples: {supported}.",
            )
        _validate_job_with(job, spec)

    deps: dict[str, tuple[str, ...]] = {}
    all_edges: list[dict[str, str]] = []
    updated_jobs: dict[str, ExpandedJob] = {}
    for jid, job in expanded.items():
        job_deps: set[str] = set()
        for need in job.needs:
            if need in expanded:
                job_deps.add(need)
            elif need in groups:
                job_deps.update(groups[need])
            else:
                raise ConfigError(
                    code="YAM-CFG-015",
                    origin=f"jobs.{jid}.needs",
                    cause=f"Job '{jid}' depends on unknown job '{need}'.",
                    hint=f"Available jobs: {', '.join(sorted(groups))}.",
                )
        input_deps, edges, is_private = _validate_job_inputs(
            job, steps[job.step], jobs=expanded, groups=groups, steps=steps, check_files=check_files
        )
        job_deps.update(input_deps)
        if jid in job_deps:
            raise ConfigError(
                code="YAM-CFG-015",
                origin=f"jobs.{jid}",
                cause=f"Dependency cycle detected: job '{jid}' depends on itself.",
            )
        deps[jid] = tuple(sorted(job_deps))
        all_edges.extend(edges)
        updated_jobs[jid] = ExpandedJob(
            **{**job.__dict__, "private": is_private},
        )

    order = _topological_sort(updated_jobs, deps)
    _validate_save_rules(cfg, updated_jobs, groups, deps, steps)
    return ValidatedWorkflow(
        name=cfg.name,
        config=cfg,
        jobs=updated_jobs,
        matrix_groups=groups,
        dependencies=deps,
        execution_order=order,
        edges=tuple(all_edges),
        source_path=source_path,
    )


def load_and_validate_workflow(
    yaml_path: str | Path,
    *,
    check_files: bool = False,
) -> ValidatedWorkflow:
    """Load UTF-8 YAML, expand env vars, reject mixed legacy sections, and validate the workflow DAG."""
    path = Path(yaml_path)
    raw = expand_env_vars(read_config_file(path))
    return validate_workflow_dict(raw, default_name=path.stem, check_files=check_files, source_path=path.resolve())
