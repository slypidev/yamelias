"""`jobs:` YAML workflow schema, composite and matrix expander, and static DAG validator (C1, C2, C4, C5)."""

from __future__ import annotations

import copy
import itertools
import re
from collections import deque
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator
from pydantic_core import to_jsonable_python

from yamelias.core.classification_starter import with_starter
from yamelias.core.config import (
    DatasetCleaningConfig,
    PluginsConfig,
    RuntimeConfig,
    expand_env_vars,
    read_config_file,
)
from yamelias.core.errors import ConfigError
from yamelias.core.options import validate_settings
from yamelias.core.plugins import load_step_plugins
from yamelias.core.registry import LIST_PORT_ITEM_KINDS as _LIST_PORT_ITEM_KINDS
from yamelias.core.registry import PortSpec, StepDescriptor, workflow_steps

_LEGACY_STAGE_KEYS: frozenset[str] = frozenset(
    {"preprocessing", "wordclouds", "topic_modeling", "classification", "llm", "deep_learning", "rag", "storage"}
)
_SAFE_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]*$")
_SCALAR_COMPAT: dict[str, set[str]] = {
    "dataset": {"dataset", "file"},
    "settings": {"settings", "file"},
    "html_report": {"html_report", "file"},
}
# Settings of a `workflow:` job that its child jobs inherit, unless a child sets its own value.
_INHERITED_FIELDS: tuple[str, ...] = ("runs_on", "retries", "timeout_minutes", "continue_on_error", "redact_samples")
_ROOT_ONLY_KEYS: tuple[str, ...] = ("save", "storage_roots", "runtime", "plugins")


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


class WorkflowInputRef(BaseModel):
    """Reference from inside a template to one of its declared inputs: ``{from: workflow, input: <slot>}``."""

    model_config = ConfigDict(extra="forbid", populate_by_name=True)

    from_job: Literal["workflow"] = Field(alias="from")
    input: str


class TemplateInputSpec(BaseModel):
    """Typed input declared by a reusable template: ``<slot>: <kind>`` or ``<slot>: {kind, required}``."""

    model_config = ConfigDict(extra="forbid")

    kind: str
    required: bool = True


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
        if self.step is not None and self.workflow is not None:
            raise ValueError("A job cannot declare both 'step' and 'workflow'.")
        if not (self.step or self.workflow or "").strip():
            raise ValueError("Every job must declare a non-empty 'step' or 'workflow'.")
        return self


class WorkflowConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    name: str = "workflow"
    runtime: RuntimeConfig = Field(default_factory=RuntimeConfig)
    plugins: PluginsConfig = Field(default_factory=PluginsConfig)
    storage_roots: dict[str, StorageRootConfig] = Field(default_factory=dict)
    inputs: dict[str, TemplateInputSpec] = Field(default_factory=dict)
    outputs: dict[str, InputRef] = Field(default_factory=dict)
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

    @field_validator("inputs", mode="before")
    @classmethod
    def _coerce_input_kinds(cls, value: Any) -> Any:
        if not isinstance(value, dict):
            return value
        return {name: {"kind": spec} if isinstance(spec, str) else spec for name, spec in value.items()}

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
    # `save:` rules pointing at the job that really produces the output.
    save_rules: dict[str, SaveRuleConfig] = field(default_factory=dict)
    # Scoped id of each `workflow:` job -> every job inside it, and where each of its outputs comes from.
    composite_groups: dict[str, tuple[str, ...]] = field(default_factory=dict)
    composite_outputs: dict[str, dict[str, dict[str, str]]] = field(default_factory=dict)
    # Every step this workflow can use, with those of its own plugins, and the version of each loaded plugin.
    steps: dict[str, StepDescriptor] = field(default_factory=workflow_steps)
    active_plugins: dict[str, str] = field(default_factory=dict)


@dataclass(frozen=True)
class _Scope:
    """One YAML file being expanded: the root workflow or one use of a template."""

    cfg: WorkflowConfig
    prefix: str
    base_dir: Path
    stack: tuple[Path, ...]
    # Declared input -> values given by the caller. An optional input that was not given is missing.
    bindings: dict[str, list[Any]]
    inherited: dict[str, Any] = field(default_factory=dict)
    private: bool = False


@dataclass
class _Expansion:
    """Flat jobs collected from the root workflow and all its templates, plus what is left to check."""

    steps: dict[str, StepDescriptor]
    jobs: dict[str, ExpandedJob] = field(default_factory=dict)
    groups: dict[str, tuple[str, ...]] = field(default_factory=dict)
    # Parents come before their nested composites, so the reverse order is innermost first.
    composites: dict[str, tuple[str, ...]] = field(default_factory=dict)
    composite_needs: dict[str, tuple[str, ...]] = field(default_factory=dict)
    outputs: dict[str, dict[str, InputRef]] = field(default_factory=dict)
    given_inputs: list[tuple[str, str, Any]] = field(default_factory=list)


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


def _config_error(origin: str, cause: str, hint: str | None = None, *, code: str = "YAM-CFG-015") -> ConfigError:
    return ConfigError(code=code, origin=origin, cause=cause, hint=hint)


def _scoped_id(name: str, scope: _Scope, *, origin: str) -> str:
    """Return the full id of a job, or matrix cell, that ``scope`` refers to by its local name."""
    local = name.partition("[")[0]
    if local in scope.cfg.jobs:
        return f"{scope.prefix}{name}"
    hint = f"Available jobs: {', '.join(sorted(scope.cfg.jobs))}."
    if "/" in local:
        hint += " Jobs inside a composite are private: use what its template declares under `outputs:`."
    raise _config_error(origin, f"Reference to unknown job '{name}'.", hint)


def _check_declared_kind(declared: str, consumer: str, *, origin: str) -> None:
    if declared != consumer:
        _check_port_compatible(declared, consumer, origin=origin, is_list=consumer in _LIST_PORT_ITEM_KINDS)


def _scope_item(item: Any, kind: str | None, scope: _Scope, *, origin: str) -> list[Any]:
    """Translate one input value into full job ids, replacing a template input by the values it was given."""
    if not isinstance(item, dict) or "from" not in item:
        return [item]
    if "input" not in item:
        ref = validate_settings(InputRef, item, origin=origin)
        return [{"from": _scoped_id(ref.from_job, scope, origin=origin), "output": ref.output}]
    slot = validate_settings(WorkflowInputRef, item, origin=origin).input
    declared = scope.cfg.inputs.get(slot)
    if declared is None:
        known = ", ".join(sorted(scope.cfg.inputs)) or "none"
        raise _config_error(
            origin,
            f"Workflow input '{slot}' is not declared.",
            f"Only a template with a top-level `inputs:` can use {{from: workflow, input: ...}}. Declared inputs: {known}.",
        )
    if kind is not None:
        _check_declared_kind(declared.kind, kind, origin=origin)
    return copy.deepcopy(scope.bindings.get(slot, []))


def _scope_inputs(inputs: dict[str, Any], kinds: dict[str, str], scope: _Scope, *, origin: str) -> dict[str, Any]:
    """Translate the ``inputs:`` of one job. Slots that take a list always get one."""
    scoped: dict[str, Any] = {}
    for slot, raw in inputs.items():
        kind = kinds.get(slot)
        as_list = isinstance(raw, list) or kind in _LIST_PORT_ITEM_KINDS
        values: list[Any] = []
        for idx, item in enumerate(raw if isinstance(raw, list) else [raw]):
            where = f"{origin}.inputs.{slot}" + (f"[{idx}]" if as_list else "")
            values.extend(_scope_item(item, kind, scope, origin=where))
        if as_list:
            scoped[slot] = values
        elif values:
            scoped[slot] = values[0]
    return scoped


def _expand_step_job(job_id: str, job: JobDefinition, settings: dict[str, Any], scope: _Scope, exp: _Expansion) -> None:
    """Add a ``step:`` job, or one job per cell of its matrix."""
    scoped = f"{scope.prefix}{job_id}"
    origin = f"jobs.{scoped}"
    spec = exp.steps.get(job.step or "")
    kinds = {port.name: port.kind for port in spec.inputs} if spec else {}
    settings = dict(settings)
    # A composite asks for redaction on the steps that can do it; asking a step directly is checked later.
    if "redact_samples" not in job.model_fields_set and not (spec and spec.supports_redaction):
        settings.pop("redact_samples", None)
    base = ExpandedJob(
        job_id=scoped,
        template_id=scoped,
        step=job.step or "",
        inputs=_scope_inputs(job.inputs, kinds, scope, origin=origin),
        with_config=copy.deepcopy(job.with_config),
        needs=tuple(_scoped_id(need, scope, origin=f"{origin}.needs") for need in job.needs),
        private=job.private or scope.private,
        **{name: settings.get(name, getattr(job, name)) for name in _INHERITED_FIELDS},
    )
    if not job.matrix:
        exp.jobs[scoped] = base
        exp.groups[scoped] = (scoped,)
        return

    keys = sorted(job.matrix)
    cell_ids: list[str] = []
    seen_lower = {existing.lower(): existing for existing in exp.jobs}
    for combo in itertools.product(*(job.matrix[k] for k in keys)):
        params = dict(zip(keys, combo))
        cell_id = f"{scoped}[{','.join(f'{k}={params[k]}' for k in keys)}]"
        if cell_id in exp.jobs:
            raise _config_error(f"{origin}.matrix", f"Matrix expansion produced duplicate cell id '{cell_id}'.")
        low = cell_id.lower()
        if low in seen_lower:
            raise _config_error(
                f"{origin}.matrix",
                f"Matrix expansion produced duplicate cell id differing only by case: {seen_lower[low]!r} and {cell_id!r}.",
            )
        seen_lower[low] = cell_id
        cell_with = copy.deepcopy(job.with_config)
        for k, v in params.items():
            _set_dotted(cell_with, k, v)
        exp.jobs[cell_id] = replace(
            base, job_id=cell_id, inputs=copy.deepcopy(base.inputs), with_config=cell_with, matrix_values=params
        )
        cell_ids.append(cell_id)
    exp.groups[scoped] = tuple(cell_ids)


def _load_template(reference: str, scope: _Scope, exp: _Expansion, *, origin: str) -> tuple[WorkflowConfig, Path]:
    """Read a template file. A relative path starts at the folder of the file that uses it."""
    path = (scope.base_dir / reference).resolve()
    if path in scope.stack:
        chain = [*scope.stack[scope.stack.index(path) :], path]
        raise _config_error(
            origin,
            f"Recursive workflow cycle: {' -> '.join(map(str, chain))}.",
            "A template cannot use itself, directly or through other templates.",
        )
    if not path.is_file():
        raise _config_error(
            origin,
            f"Workflow template not found: {path}",
            f"Relative paths start at the folder of the file that uses the template: {scope.base_dir}",
            code="YAM-CFG-004",
        )
    raw = expand_env_vars(read_config_file(path))
    return _parse_workflow(raw, exp.steps, default_name="workflow", is_template=True, origin=path.name), path


def _bind_template_inputs(
    cfg: WorkflowConfig, inputs: dict[str, Any], exp: _Expansion, *, origin: str
) -> dict[str, list[Any]]:
    """Match the values a caller gives with the inputs a template declares."""
    bindings: dict[str, list[Any]] = {}
    for slot, spec in cfg.inputs.items():
        is_list = spec.kind in _LIST_PORT_ITEM_KINDS
        if slot not in inputs:
            if spec.required:
                raise _config_error(f"{origin}.inputs", f"Template is missing required input '{slot}' ({spec.kind}).")
            continue
        where = f"{origin}.inputs.{slot}"
        value = inputs[slot]
        if isinstance(value, list) and not is_list:
            raise _config_error(where, f"Input '{slot}' expects a single '{spec.kind}', not a list.")
        if is_list and spec.required and not value:
            raise _config_error(where, f"Required list input '{slot}' cannot be empty.")
        bindings[slot] = value if is_list else [value]
        exp.given_inputs.extend((where, spec.kind, item) for item in bindings[slot])
    return bindings


def _expand_composite(job_id: str, job: JobDefinition, settings: dict[str, Any], scope: _Scope, exp: _Expansion) -> None:
    """Add every job of the template that a ``workflow:`` job uses, under ``<job_id>/``."""
    scoped = f"{scope.prefix}{job_id}"
    origin = f"jobs.{scoped}"
    if job.with_config:
        raise _config_error(f"{origin}.with", "A `workflow:` job has no settings.", "Pass values to composite workflows via `inputs:`.")
    if job.matrix:
        raise _config_error(
            f"{origin}.matrix",
            "A `workflow:` job cannot have a matrix.",
            "Put `matrix:` on a `step:` job inside the template, or use the template once per variant.",
        )
    cfg, path = _load_template(job.workflow or "", scope, exp, origin=f"{origin}.workflow")
    unknown = sorted(set(job.inputs) - set(cfg.inputs))
    if unknown:
        raise _config_error(
            f"{origin}.inputs",
            f"Template '{job.workflow}' has unknown input slot(s): {', '.join(unknown)}.",
            f"Valid inputs: {', '.join(sorted(cfg.inputs)) or 'none'}.",
        )
    inputs = _scope_inputs(job.inputs, {k: v.kind for k, v in cfg.inputs.items()}, scope, origin=origin)
    exp.composite_needs[scoped] = tuple(_scoped_id(need, scope, origin=f"{origin}.needs") for need in job.needs)
    exp.composites[scoped] = ()
    jobs_before = len(exp.jobs)
    child = _Scope(
        cfg=cfg,
        prefix=f"{scoped}/",
        base_dir=path.parent,
        stack=(*scope.stack, path),
        bindings=_bind_template_inputs(cfg, inputs, exp, origin=origin),
        inherited=settings,
        private=job.private or scope.private,
    )
    _expand_scope(child, exp)
    exp.composites[scoped] = tuple(exp.jobs)[jobs_before:]
    exp.outputs[scoped] = _scoped_outputs(child, exp, origin=origin)


def _expand_scope(scope: _Scope, exp: _Expansion) -> None:
    for job_id, job in scope.cfg.jobs.items():
        own = {name: getattr(job, name) for name in _INHERITED_FIELDS if name in job.model_fields_set}
        expand = _expand_composite if job.workflow else _expand_step_job
        expand(job_id, job, {**scope.inherited, **own}, scope, exp)


def _scoped_outputs(scope: _Scope, exp: _Expansion, *, origin: str) -> dict[str, InputRef]:
    """Return where each declared output of ``scope`` really comes from, checking that it exists."""
    outputs: dict[str, InputRef] = {}
    for slot, declared in scope.cfg.outputs.items():
        where = f"{origin}.outputs.{slot}"
        ref = InputRef(from_job=_scoped_id(declared.from_job, scope, origin=where), output=declared.output)
        outputs[slot] = _resolve_composite_ref(ref, exp, origin=where)
        _producer_ports(outputs[slot], exp, is_list_slot=True, origin=where)
    return outputs


def _resolve_composite_ref(ref: InputRef, exp: _Expansion, *, origin: str) -> InputRef:
    """Follow a reference to the output of a composite down to the job that produces it."""
    if ref.from_job not in exp.composites:
        return ref
    outputs = exp.outputs[ref.from_job]
    if ref.output not in outputs:
        raise _config_error(
            origin,
            f"Composite job '{ref.from_job}' has no output '{ref.output}'.",
            f"Valid outputs: {', '.join(sorted(outputs)) or 'none'}.",
        )
    return outputs[ref.output]


def _resolve_job_refs(job: ExpandedJob, exp: _Expansion) -> ExpandedJob:
    """Point every input of ``job`` at real jobs, so that nothing after this needs to know about composites."""

    def resolve(item: Any, origin: str) -> Any:
        if not isinstance(item, dict) or "from" not in item or "output" not in item:
            return item
        ref = _resolve_composite_ref(InputRef.model_validate(item), exp, origin=origin)
        return {"from": ref.from_job, "output": ref.output}

    inputs: dict[str, Any] = {}
    for slot, raw in job.inputs.items():
        origin = f"jobs.{job.job_id}.inputs.{slot}"
        inputs[slot] = [resolve(item, origin) for item in raw] if isinstance(raw, list) else resolve(raw, origin)
    return replace(job, inputs=inputs)


def _check_given_inputs(exp: _Expansion, *, check_files: bool) -> None:
    """Check the values given to templates against the declared kinds, used by a child job or not."""
    for origin, kind, item in exp.given_inputs:
        is_list = kind in _LIST_PORT_ITEM_KINDS
        source, parsed, _ = _parse_input_item(item, origin=origin)
        if source == "file":
            _check_port_compatible("file", kind, origin=origin, is_list=is_list)
            _check_file(parsed, check_files, origin=origin)
        elif source == "ref":
            ref = _resolve_composite_ref(parsed, exp, origin=origin)
            for _, port in _producer_ports(ref, exp, is_list_slot=is_list, origin=origin):
                _check_port_compatible(port.kind, kind, origin=origin, is_list=is_list)


def _parse_input_item(item: Any, *, origin: str) -> tuple[str, Any, bool]:
    """Return ``('file', path_str, private)``, ``('ref', InputRef, False)`` or ``('workflow', slot, False)``.

    The last one only remains when a template is validated alone, without a caller to give its inputs.
    """
    if isinstance(item, str):
        if not item.strip():
            raise ConfigError(code="YAM-CFG-015", origin=origin, cause="Input file path cannot be empty.")
        return "file", item, False
    if isinstance(item, dict):
        if "from" in item and "input" in item:
            return "workflow", validate_settings(WorkflowInputRef, item).input, False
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
    if spec.run_fn is not None:  # a custom step: its settings may be required
        validate_settings(spec.config_model, job.with_config, origin=f"jobs.{job.job_id}.with")
        return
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
    settings = with_starter(job.with_config) if job.step == "classification" else job.with_config
    validate_settings(spec.config_model, settings)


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


def _producer_ports(
    ref: InputRef, exp: _Expansion, *, is_list_slot: bool, origin: str
) -> list[tuple[str, PortSpec]]:
    """Return the jobs behind ``ref``, several for a matrix, each with the output port it refers to."""
    found: list[tuple[str, PortSpec]] = []
    for prod_id in _resolve_ref_targets(ref, is_list_slot=is_list_slot, jobs=exp.jobs, groups=exp.groups, origin=origin):
        step = _known_step(exp.jobs[prod_id], exp.steps)
        out_ports = {p.name: p for p in step.outputs}
        if ref.output not in out_ports:
            raise _config_error(
                origin,
                f"Job '{prod_id}' (step '{step.name}') has no output '{ref.output}'.",
                f"Valid outputs: {', '.join(sorted(out_ports))}.",
            )
        found.append((prod_id, out_ports[ref.output]))
    return found


def _check_file(path: str, check_files: bool, *, origin: str) -> None:
    if check_files and not Path(path).exists():
        raise _config_error(origin, f"Input file not found: {path}", code="YAM-CFG-006")


def _validate_job_inputs(
    job: ExpandedJob, spec: StepDescriptor, exp: _Expansion, *, check_files: bool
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
                _check_file(parsed, check_files, origin=origin)
            elif kind == "ref":
                for prod_id, out_port in _producer_ports(parsed, exp, is_list_slot=is_list_slot, origin=origin):
                    _check_port_compatible(out_port.kind, port.kind, origin=origin, is_list=is_list_slot)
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


def _add_inventory_roots(cfg: WorkflowConfig, roots: Mapping[str, StorageRootConfig]) -> WorkflowConfig:
    """Add the private roots that ``save:`` uses, and only those, because the run keeps a copy of its settings."""
    used = sorted({rule.to for rule in cfg.save.values()} & set(roots))
    for name in used:
        if name in cfg.storage_roots and cfg.storage_roots[name] != roots[name]:
            raise _config_error(
                f"storage_roots.{name}",
                f"Storage root '{name}' has other settings in the inventory.",
                "Define it only in one place, or give one of them another name.",
            )
    return cfg.model_copy(update={"storage_roots": {**cfg.storage_roots, **{name: roots[name] for name in used}}})


def _validate_save_rules(
    scope: _Scope, exp: _Expansion, deps: dict[str, tuple[str, ...]], remote_roots: Mapping[str, str]
) -> dict[str, SaveRuleConfig]:
    """Check ``save:`` and return its rules pointing at the jobs that really produce each output."""
    cfg = scope.cfg
    resolved: dict[str, SaveRuleConfig] = {}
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
        if root is None and rule.to in remote_roots:
            raise _config_error(
                origin,
                f"Storage root '{rule.to}' is on machine '{remote_roots[rule.to]}', and 'save:' writes on this computer.",
                "Use a root declared under the top-level 'storage_roots:' of the inventory or the workflow.",
            )
        if root is None:
            raise ConfigError(
                code="YAM-CFG-015",
                origin=origin,
                cause=f"Unknown storage root '{rule.to}' in save.{save_name}.",
                hint=(
                    f"Defined storage_roots: {', '.join(sorted(cfg.storage_roots))}."
                    if cfg.storage_roots
                    else "Declare durable destinations under top-level 'storage_roots:', or pass your inventory with -i."
                ),
            )
        ref = InputRef(from_job=_scoped_id(rule.from_job, scope, origin=origin), output=rule.output)
        ref = _resolve_composite_ref(ref, exp, origin=origin)
        prod_id = _producer_ports(ref, exp, is_list_slot=False, origin=origin)[0][0]
        if rule.redact_samples:
            if ref.output != "report":
                raise ConfigError(
                    code="YAM-CFG-015",
                    origin=origin,
                    cause="save.<name>.redact_samples=true is only valid when saving a 'report' output.",
                )
            if not _job_produces_redacted_report(prod_id, exp.jobs, deps, exp.steps):
                raise ConfigError(
                    code="YAM-CFG-015",
                    origin=origin,
                    cause=f"save.{save_name}.redact_samples=true requires job '{prod_id}' (and any merged report producers) to set redact_samples: true.",
                    hint=f"Set redact_samples: true on job '{prod_id}' (supported on preprocessing, classification, llm, deep_learning, rag).",
                )
        resolved[save_name] = rule.model_copy(update={"from_job": prod_id, "output": ref.output})
    return resolved


def _known_step(job: ExpandedJob, steps: dict[str, StepDescriptor]) -> StepDescriptor:
    if job.step not in steps:
        raise _config_error(
            f"jobs.{job.job_id}.step",
            f"Unknown workflow step '{job.step}'.",
            f"Registered steps: {', '.join(sorted(steps))}. "
            "A step from a plugin must be listed under plugins.enabled in the top-level workflow.",
            code="YAM-CFG-001",
        )
    return steps[job.step]


def _validate_job_settings(job: ExpandedJob, steps: dict[str, StepDescriptor]) -> None:
    spec = _known_step(job, steps)
    if job.redact_samples and not spec.supports_redaction and job.step != "merge_reports":
        supported = ", ".join(sorted(n for n, s in steps.items() if s.supports_redaction))
        raise _config_error(
            f"jobs.{job.job_id}.redact_samples",
            f"Step '{job.step}' does not support redact_samples=true.",
            f"Steps supporting redact_samples: {supported}.",
        )
    _validate_job_with(job, spec)


def _needed_jobs(need: str, exp: _Expansion, *, origin: str) -> tuple[str, ...]:
    if need in exp.jobs:
        return (need,)
    found = exp.composites.get(need) or exp.groups.get(need)
    if found is None:
        raise _config_error(f"{origin}.needs", f"'{need}' is not a job of this workflow.")
    return found


def _resolve_dependencies(
    exp: _Expansion, *, check_files: bool
) -> tuple[dict[str, tuple[str, ...]], tuple[dict[str, str], ...]]:
    """Return the upstream jobs of each job and the data edges, marking jobs that read private files."""
    deps: dict[str, set[str]] = {}
    all_edges: list[dict[str, str]] = []
    for jid, job in exp.jobs.items():
        job_deps, edges, is_private = _validate_job_inputs(job, exp.steps[job.step], exp, check_files=check_files)
        for need in job.needs:
            job_deps.update(_needed_jobs(need, exp, origin=f"jobs.{jid}"))
        deps[jid] = job_deps
        all_edges.extend(edges)
        exp.jobs[jid] = replace(job, private=is_private)

    # Only the first jobs of a composite wait for its `needs`. Innermost first: what an inner composite
    # needs from a sibling decides whether its jobs are among the first ones of the outer composite.
    for cid, inside in reversed(exp.composites.items()):
        needed = [up for need in exp.composite_needs[cid] for up in _needed_jobs(need, exp, origin=f"jobs.{cid}")]
        for jid in [jid for jid in inside if deps[jid].isdisjoint(inside)]:
            deps[jid].update(needed)

    for jid, job_deps in deps.items():
        if jid in job_deps:
            raise _config_error(f"jobs.{jid}", f"Dependency cycle detected: job '{jid}' depends on itself.")
    return {jid: tuple(sorted(job_deps)) for jid, job_deps in deps.items()}, tuple(all_edges)


def _parse_workflow(
    raw: dict[str, Any], steps: dict[str, StepDescriptor], *, default_name: str, is_template: bool = False, origin: str = ""
) -> WorkflowConfig:
    """Check the top-level sections of a workflow or template file and build its settings."""
    cleaned = _strip_extension_keys(raw)
    where = origin or "workflow"
    mixed = sorted(_LEGACY_STAGE_KEYS & set(cleaned))
    if mixed:
        raise _config_error(
            where,
            f"Cannot mix 'jobs:' workflow mode with the section(s) of a pipeline: {', '.join(mixed)}.",
            "Write either a 'jobs:' workflow or a pipeline, not both.",
        )
    if is_template or cleaned.get("inputs") or cleaned.get("outputs"):
        root_only = [key for key in _ROOT_ONLY_KEYS if cleaned.get(key)]
        if root_only:
            raise _config_error(
                where,
                f"A reusable template cannot declare: {', '.join(root_only)}.",
                "Move these sections to the top-level workflow that uses the template.",
            )
    cfg = validate_settings(WorkflowConfig, {"name": default_name, **cleaned}, origin=origin)
    kinds = {"file"} | {port.kind for spec in steps.values() for port in (*spec.inputs, *spec.outputs)}
    for slot, declared in cfg.inputs.items():
        if declared.kind not in kinds:
            raise _config_error(
                f"{where}.inputs.{slot}", f"Unknown input kind '{declared.kind}'.", f"Valid kinds: {', '.join(sorted(kinds))}."
            )
    return cfg


def _load_workflow_plugins(
    config: PluginsConfig, entry_points: Iterable[Any] | None
) -> tuple[dict[str, StepDescriptor], dict[str, str]]:
    """Load the allow-listed plugins of a workflow. Return the steps it can use and the plugin versions."""
    registry, custom = load_step_plugins(config, entry_points=entry_points)
    steps = workflow_steps(extra_steps=custom)
    preprocessors = [registry.fingerprint(spec) for spec in registry.list_by_kind("preprocessor")]
    if preprocessors:
        # They change the cleaned texts, so another version of a plugin must not reuse the cached ones.
        clean = steps["preprocessing"]
        steps["preprocessing"] = replace(clean, step_version="+".join([clean.step_version, *preprocessors]))
    return steps, registry.active_versions()


def validate_workflow_dict(
    raw: dict[str, Any],
    *,
    default_name: str = "workflow",
    check_files: bool = False,
    source_path: Path | None = None,
    entry_points: Iterable[Any] | None = None,
    inventory_roots: Mapping[str, StorageRootConfig] | None = None,
    remote_roots: Mapping[str, str] | None = None,
) -> ValidatedWorkflow:
    """Validate an already-parsed workflow dictionary into an executable ``ValidatedWorkflow``.

    Composite ``workflow:`` jobs are replaced by the jobs of their template, with ids like ``bench/train``.
    Only the plugins allow-listed under ``plugins:`` are loaded; ``entry_points`` replaces the installed ones.
    ``save:`` can also use ``inventory_roots``; ``remote_roots`` are those it cannot reach, with their machine.
    """
    cfg = _parse_workflow(raw, workflow_steps(), default_name=default_name)
    cfg = _add_inventory_roots(cfg, inventory_roots or {})
    steps, active_plugins = _load_workflow_plugins(cfg.plugins, entry_points)
    exp = _Expansion(steps=steps)
    source = source_path.resolve() if source_path else None
    scope = _Scope(
        cfg=cfg,
        prefix="",
        base_dir=source.parent if source else Path.cwd(),
        stack=(source,) if source else (),
        # A template validated alone has no caller: its inputs stay as they are and only their kinds are checked.
        bindings={slot: [{"from": "workflow", "input": slot}] for slot in cfg.inputs},
    )
    _expand_scope(scope, exp)
    for jid, job in exp.jobs.items():
        _validate_job_settings(job, exp.steps)
        if exp.steps[job.step].run_fn is not None:
            # YAML has values that JSON lacks, such as dates, and these settings travel to the worker as JSON.
            exp.jobs[jid] = replace(job, with_config=to_jsonable_python(job.with_config))
    _scoped_outputs(scope, exp, origin="workflow")
    _check_given_inputs(exp, check_files=check_files)
    exp.jobs = {jid: _resolve_job_refs(job, exp) for jid, job in exp.jobs.items()}

    deps, edges = _resolve_dependencies(exp, check_files=check_files)
    order = _topological_sort(exp.jobs, deps)
    return ValidatedWorkflow(
        name=cfg.name,
        config=cfg,
        jobs=exp.jobs,
        matrix_groups=exp.groups,
        dependencies=deps,
        execution_order=order,
        edges=edges,
        source_path=source_path,
        save_rules=_validate_save_rules(scope, exp, deps, remote_roots or {}),
        composite_groups=exp.composites,
        composite_outputs={
            cid: {slot: ref.model_dump(by_alias=True) for slot, ref in exp.outputs[cid].items()} for cid in exp.composites
        },
        steps=exp.steps,
        active_plugins=active_plugins,
    )


def load_and_validate_workflow(
    yaml_path: str | Path,
    *,
    check_files: bool = False,
    entry_points: Iterable[Any] | None = None,
    inventory_roots: Mapping[str, StorageRootConfig] | None = None,
    remote_roots: Mapping[str, str] | None = None,
) -> ValidatedWorkflow:
    """Load UTF-8 YAML, expand env vars, reject the sections of a pipeline, and validate the workflow DAG."""
    path = Path(yaml_path)
    raw = expand_env_vars(read_config_file(path))
    return validate_workflow_dict(
        raw,
        default_name=path.stem,
        check_files=check_files,
        source_path=path.resolve(),
        entry_points=entry_points,
        inventory_roots=inventory_roots,
        remote_roots=remote_roots,
    )
