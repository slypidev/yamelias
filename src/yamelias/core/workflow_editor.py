"""Read and write `jobs:` workflows for the visual editor, without losing what people wrote in the YAML.

The YAML is the only source of truth. ``ruamel.yaml`` gives the position of every value and writes the new ones,
and only the text of what changed is replaced: comments, blank lines, quotes and anchors elsewhere keep every byte.
The positions of the boxes live in ``<name>.layout.json``, next to the workflow.
"""

from __future__ import annotations

import difflib
import hashlib
import io
import json
import math
import os
import re
import shutil
import stat
import threading
import time
import uuid
from collections import Counter
from collections.abc import Iterator, Mapping
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field, field_validator
from pydantic.errors import PydanticInvalidForJsonSchema
from ruamel.yaml import YAML
from ruamel.yaml.comments import CommentedMap, CommentedSeq
from ruamel.yaml.error import YAMLError as RuamelYAMLError
from ruamel.yaml.nodes import MappingNode, ScalarNode, SequenceNode
from ruamel.yaml.representer import RoundTripRepresenter
from ruamel.yaml.resolver import VersionedResolver
from ruamel.yaml.scalarstring import LiteralScalarString

from yamelias.core.cache import _atomic_write_text
from yamelias.core.config import (
    PluginsConfig,
    _check_literal_passwords,
    expand_env_vars,
    read_config_file,
)
from yamelias.core.errors import ConfigError, DataError, YameliasError
from yamelias.core.inventory import InventoryConfig
from yamelias.core.llm_presets import LLM_PRESETS
from yamelias.core.options import validate_settings
from yamelias.core.registry import LIST_PORT_ITEM_KINDS, PortSpec, StepDescriptor, workflow_steps
from yamelias.core.workflow import (
    _SAFE_ID_RE,
    JobDefinition,
    ValidatedWorkflow,
    WorkflowConfig,
    _strip_extension_keys,
    is_workflow_yaml,
    validate_workflow_dict,
)

# A short YAML with nested aliases can describe billions of values.
MAX_VALUES = 200_000
MAX_NODES = 50_000  # with a copy for each alias
MAX_DEPTH = 60

# Field of a job in the graph -> its key in the YAML, in the order used to write a new job.
_JOB_FIELDS: dict[str, str] = {
    "step": "step",
    "workflow": "workflow",
    "needs": "needs",
    "inputs": "inputs",
    "with_config": "with",
    "matrix": "matrix",
    "runs_on": "runs_on",
    "retries": "retries",
    "timeout_minutes": "timeout_minutes",
    "continue_on_error": "continue_on_error",
    "private": "private",
    "redact_samples": "redact_samples",
}
# What the graph shows of a job, but that comes from somewhere else.
_NODE_INFO = frozenset({"id", "original_id", "kind", "ports", "composite_summary"})
_GRAPH_KEYS = frozenset(
    {"name", "workflow_path", "storage_roots", "save", "save_renames", "runtime", "plugins", "template", "nodes", "edges"}
)
# The server only follows the runs of one folder, so the editor does not move it.
_FIXED_RUNTIME = "experiments_dir"
_NOTHING: tuple[Any, ...] = (None, {}, [])


class WorkflowConflictError(DataError):
    """The file changed on disk after the editor read it (YAM-DAT-008)."""

    def __init__(self, base_revision: str, current_revision: str, *, origin: str) -> None:
        self.base_revision = base_revision
        self.current_revision = current_revision
        super().__init__(
            code="YAM-DAT-008",
            origin=origin,
            cause="The workflow changed on disk after it was opened, so nothing was saved.",
            hint="Reload the workflow and make your changes again.",
        )

    def to_dict(self) -> dict[str, Any]:
        return {**super().to_dict(), "base_revision": self.base_revision, "current_revision": self.current_revision}


class WorkflowSecurityError(YameliasError):
    """Something that the editor may never do (YAM-SEC-004)."""

    stage = "editor"

    def __init__(self, cause: str, *, origin: str, hint: str | None = None) -> None:
        super().__init__("YAM-SEC-004", cause, origin=origin, hint=hint)


# Layout


class NodeLayout(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True, allow_inf_nan=False)

    x: float
    y: float
    collapsed: bool = False


class ViewportLayout(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True, allow_inf_nan=False)

    x: float
    y: float
    zoom: float = Field(gt=0)


class LayoutDocument(BaseModel):
    """Content of ``<name>.layout.json``: where each box is drawn."""

    model_config = ConfigDict(extra="forbid")

    schema_version: Literal["1.0"] = "1.0"
    nodes: dict[str, NodeLayout] = Field(default_factory=dict)
    viewport: ViewportLayout | None = None

    @field_validator("nodes")
    @classmethod
    def _safe_node_ids(cls, value: dict[str, NodeLayout]) -> dict[str, NodeLayout]:
        for node_id in value:
            if not _SAFE_ID_RE.fullmatch(node_id) or ".." in node_id:
                raise ValueError(f"Invalid node id {node_id!r}: use the id of a job.")
        return value


def layout_path(workflow_path: str | Path) -> Path:
    path = Path(workflow_path)
    return path.with_name(f"{path.stem}.layout.json")


def _refuse_link(path: Path) -> None:
    if path.is_symlink():
        raise WorkflowSecurityError("The editor does not follow links.", origin=path.name, hint="Open the real file instead.")


def load_layout(workflow_path: str | Path) -> LayoutDocument:
    """Read the layout of a workflow. Without a file, every box goes in its default place."""
    path = layout_path(workflow_path)
    _refuse_link(path)
    try:
        return validate_settings(LayoutDocument, json.loads(path.read_bytes()), origin=path.name)
    except FileNotFoundError:
        return LayoutDocument()
    except (ValueError, RecursionError, ConfigError) as exc:
        cause = exc.cause if isinstance(exc, ConfigError) else str(exc)
        raise DataError(
            code="YAM-DAT-007",
            origin=path.name,
            cause=f"The layout file is not valid: {cause}",
            hint="Fix it, or delete it to place the boxes again.",
        ) from exc


def _write_layout(workflow_path: Path, layout: LayoutDocument) -> None:
    path = layout_path(workflow_path)
    _refuse_link(path)
    _atomic_write_text(path, json.dumps(layout.model_dump(), indent=2) + "\n")


def save_layout(workflow_path: str | Path, layout: Any) -> LayoutDocument:
    """Check and write the layout. The YAML is not touched."""
    path = Path(workflow_path).absolute()
    _check_given(layout)
    document = validate_settings(LayoutDocument, layout, origin="layout")
    with _lock_for(path):
        _write_layout(path, document)
    return document


# Reading


def compute_yaml_revision(raw_bytes: bytes) -> str:
    """Identify the exact content of a file."""
    return hashlib.sha256(raw_bytes).hexdigest()


def _too_many() -> ConfigError:
    return ConfigError(code="YAM-CFG-005", origin="workflow", cause="The workflow has too many or too deeply nested values.")


def _check_size(value: Any) -> None:
    """Refuse values that would take forever to copy, such as a YAML alias that contains itself."""
    count = 0
    pending = [(value, 0)]
    while pending:
        item, depth = pending.pop()
        count += 1
        if count > MAX_VALUES or depth > MAX_DEPTH:
            raise _too_many()
        if isinstance(item, dict | list):
            children = item.values() if isinstance(item, dict) else item
            pending.extend((child, depth + 1) for child in children)


def _check_given(value: Any) -> None:
    """Refuse what cannot be copied, or written as UTF-8, before using it in an answer."""
    _check_size(value)
    try:
        json.dumps(value, ensure_ascii=False).encode("utf-8")
    except UnicodeEncodeError as exc:
        raise ConfigError(code="YAM-CFG-005", origin="request", cause="The text has characters that are not valid.") from exc


def _plain(value: Any) -> Any:
    """Copy a YAML value using only what JSON has. Dates and infinite numbers become text."""
    if isinstance(value, dict):
        return {str(key): _plain(item) for key, item in value.items()}
    if isinstance(value, list | tuple):
        return [_plain(item) for item in value]
    if isinstance(value, float) and not math.isfinite(value):
        return ".nan" if math.isnan(value) else ".inf" if value > 0 else "-.inf"
    return value if value is None or isinstance(value, str | int | float) else str(value)


def _same(old: Any, new: Any) -> bool:
    """Compare a plain value of the file with one of a request.

    Browsers write 1.0 as 1, so that is not a change. But 1.0 instead of 1 is, and true is never 1.
    """
    if isinstance(old, dict) and isinstance(new, dict):
        return old.keys() == new.keys() and all(_same(old[key], new[key]) for key in old)
    if isinstance(old, list) and isinstance(new, list):
        return len(old) == len(new) and all(map(_same, old, new))
    if isinstance(old, int) and isinstance(new, float):
        return False
    return isinstance(old, bool) == isinstance(new, bool) and bool(old == new)


def _identical(a: Any, b: Any) -> bool:
    """Compare two values read from YAML, with the types of everything inside: 1, 1.0, true and "1" are different."""
    if type(a) is not type(b):
        return False
    if isinstance(a, dict):
        if len(a) != len(b) or {(type(key), key) for key in a} != {(type(key), key) for key in b}:
            return False
        return all(_identical(a[key], b[key]) for key in a)
    if isinstance(a, list | tuple):
        return len(a) == len(b) and all(map(_identical, a, b))
    return bool(a == b) or (isinstance(a, float) and math.isnan(a) and math.isnan(b))


def _canonical(value: Any) -> Any:
    """Return a plain value where 1.0 is 1, to look for the same item in two lists."""
    if isinstance(value, dict):
        return {key: _canonical(item) for key, item in value.items()}
    if isinstance(value, list):
        return [_canonical(item) for item in value]
    return int(value) if isinstance(value, float) and value.is_integer() else value


def _alike(old: Any, new: Any) -> int:
    """Count what two items have in common. Wires from different jobs are different items."""
    if isinstance(old, dict) and isinstance(new, dict):
        if old.get("from") != new.get("from"):
            return 0
        return sum(1 + (old[key] == new[key]) for key in old if key in new)
    if isinstance(old, list) and isinstance(new, list):
        return sum(item in new for item in old)
    return 0


def _is_same_file(old: Any, new: Any) -> bool:
    """Return True for the two ways to write a file: `a.csv` and `{path: a.csv, private: true}`."""
    if isinstance(old, dict) and isinstance(new, str):
        return bool(old.get("path") == new)
    return isinstance(old, str) and isinstance(new, dict) and bool(new.get("path") == old)


def _align(old: list[Any], new: list[Any], *, loose: bool = False) -> list[int | None]:
    """Return which old item each new one is: the same value, or one that was changed in its place.

    ``loose`` also finds the changed items when others were added or removed next to them, which is only a guess.
    """
    olds, news = _canonical(_plain(old)), _canonical(_plain(new))
    texts = [[json.dumps(item, sort_keys=True) for item in items] for items in (olds, news)]
    found: list[int | None] = [None] * len(new)
    blocks = []
    for kind, i1, i2, j1, j2 in difflib.SequenceMatcher(None, *texts, autojunk=False).get_opcodes():
        if kind == "equal":
            found[j1:j2] = range(i1, i2)
        else:
            blocks.append((range(i1, i2), range(j1, j2)))
    free: dict[str, list[int]] = {}
    for i in sorted({i for items, _ in blocks for i in items}, reverse=True):
        free.setdefault(texts[0][i], []).append(i)
    for j in (j for _, items in blocks for j in items):
        if free.get(texts[1][j]):
            found[j] = free[texts[1][j]].pop()  # it was moved
    left = {i for items in free.values() for i in items}
    for j in range(len(new)):
        if found[j] is None and (same_file := [i for i in left if _is_same_file(olds[i], news[j])]):
            found[j] = min(same_file)
            left.discard(min(same_file))

    def pair_in_place(*, alike: bool) -> None:
        for before, after in blocks:
            olds_left, news_left = [i for i in before if i in left], [j for j in after if found[j] is None and j not in guesses]
            if len(olds_left) != len(news_left):
                continue
            for i, j in zip(olds_left, news_left):
                is_text = not isinstance(olds[i], dict | list) and not isinstance(news[j], dict | list)
                if not alike or is_text or _alike(olds[i], news[j]):
                    found[j] = i
                    left.discard(i)

    guesses: dict[int, int] = {}
    pair_in_place(alike=True)
    for j in range(len(new)):
        if found[j] is None and left:
            best = max(sorted(left), key=lambda i: _alike(olds[i], news[j]))
            if _alike(olds[best], news[j]):
                guesses[j] = best
                left.discard(best)
    pair_in_place(alike=False)
    if loose:
        for j, i in guesses.items():
            found[j] = i
    return found


def _overlap(old: Any, new: Any) -> bool:
    """Return True when a value still has something of the old one."""
    if isinstance(old, dict) and isinstance(new, dict):
        return bool(old.keys() & new.keys())
    if isinstance(old, list) and isinstance(new, list):
        return any(i is not None for i in _align(old, new, loose=True))
    return False


def _typed(old: Any, new: Any) -> Any:
    """Give plain values the types of the file. JSON has no dates, infinite numbers or keys that are not text."""
    if _same(_plain(old), new):
        return old
    if isinstance(old, dict) and isinstance(new, dict):
        names = {str(key): key for key in old}
        if len(names) != len(old):
            raise _cannot_write()  # such as `1` and `"1"`: JSON cannot tell which one changed
        return {names.get(key, key): _typed(old[names[key]], item) if key in names else item for key, item in new.items()}
    if isinstance(old, list) and isinstance(new, list):
        sources = _align(old, new, loose=True)
        return [item if i is None else _typed(old[i], item) for i, item in zip(sources, new)]
    return new


# What PyYAML raises with a wrong value, such as `!!bool maybe`, `!!int ""` or `"\UFFFFFFFF"`.
_YAML_ERRORS = (
    yaml.YAMLError,
    ArithmeticError,
    AttributeError,
    LookupError,
    RecursionError,
    TypeError,
    ValueError,
)


def _check_nodes(root: Any) -> None:
    """Refuse a YAML bomb before reading its values: each alias and each `<<:` counts as a copy of what it repeats."""
    sizes: dict[int, tuple[int, int]] = {}
    parents: set[int] = set()
    pending = [(root, False)]
    while pending:
        node, is_counted = pending.pop()
        if id(node) in sizes:
            continue
        children = node.value if isinstance(node, yaml.SequenceNode) else []
        if isinstance(node, yaml.MappingNode):
            children = [part for pair in node.value for part in pair]
        if not is_counted:
            if id(node) in parents:
                raise _too_many()  # a value that contains itself
            parents.add(id(node))
            pending += [(node, True), *((child, False) for child in children)]
            continue
        size = 1 + sum(sizes[id(child)][0] for child in children)
        depth = 1 + max((sizes[id(child)][1] for child in children), default=-1)
        if size > MAX_NODES or depth > MAX_DEPTH:
            raise _too_many()
        sizes[id(node)] = size, depth
        parents.remove(id(node))


def _load_yaml(text: str) -> dict[str, Any]:
    """Read YAML text as ``yaml.safe_load`` does, but refusing what would take forever."""
    try:
        loader = yaml.SafeLoader(text)
        root = loader.get_single_node()
        if root is not None:
            _check_nodes(root)
        raw = None if root is None else loader.construct_document(root)
        # An answer cannot have a number with thousands of digits or half of an emoji.
        json.dumps(_plain(raw), ensure_ascii=False).encode("utf-8")
    except _YAML_ERRORS as exc:
        raise ConfigError(
            code="YAM-CFG-005", origin="workflow", cause=f"Invalid YAML syntax: {exc}", hint="Fix it in the YAML view."
        ) from exc
    if not isinstance(raw, dict):
        raise ConfigError(code="YAM-CFG-001", origin="workflow", cause="The root of a workflow must be a mapping.")
    return raw


def _parse_yaml(text: str) -> dict[str, Any]:
    """Read YAML text exactly as `yamelias run` does."""
    raw = _load_yaml(text)
    _check_literal_passwords(raw)
    return raw


def _require_jobs(raw: dict[str, Any]) -> None:
    if not is_workflow_yaml(raw):
        raise ConfigError(
            code="YAM-CFG-015",
            origin="workflow",
            cause="The visual editor only supports workflows with a top-level `jobs:` section.",
            hint="Single-pipeline files still work with `yamelias run`, and can be edited as text.",
        )


def _check_shape(raw: dict[str, Any]) -> None:
    """Check the type of every section and job field, but not whether the jobs fit together."""
    validate_settings(WorkflowConfig, {"name": "workflow", **_strip_extension_keys(expand_env_vars(raw))})


def _validate(raw: dict[str, Any], path: Path, inventory: InventoryConfig | None) -> ValidatedWorkflow:
    return validate_workflow_dict(
        expand_env_vars(raw),
        default_name=path.stem,
        source_path=path,
        inventory_roots=inventory.save_roots() if inventory else None,
        remote_roots=inventory.remote_roots() if inventory else None,
    )


def _read_bytes(path: Path) -> bytes:
    _refuse_link(path)
    try:
        return path.read_bytes()
    except FileNotFoundError as exc:
        raise DataError(code="YAM-DAT-007", origin=path.name, cause="The workflow file no longer exists.") from exc


def _decode(raw: bytes, path: Path) -> str:
    try:
        return raw.decode("utf-8")
    except UnicodeDecodeError as exc:
        raise ConfigError(code="YAM-CFG-005", origin=path.name, cause="The workflow file is not valid UTF-8.") from exc


def _describe(text: str, path: Path, inventory: InventoryConfig | None) -> dict[str, Any]:
    """Validate YAML text and draw it. A wrong workflow is still drawn if the shape of its sections is right."""
    errors: list[dict[str, Any]] = []
    graph = None
    try:
        raw = _parse_yaml(text)
        _require_jobs(raw)
        wf = None
        try:
            wf = _validate(raw, path, inventory)
        except YameliasError as exc:
            errors.append(exc.to_dict())
        graph = _build_graph(raw, path, wf)
    except YameliasError as exc:
        errors = errors or [exc.to_dict()]
    return {"valid": not errors, "errors": errors, "graph": graph}


def _document(raw_bytes: bytes, path: Path, layout: LayoutDocument, inventory: InventoryConfig | None) -> dict[str, Any]:
    text = _decode(raw_bytes, path)
    return {
        "revision": compute_yaml_revision(raw_bytes),
        "yaml_text": text,
        "layout": layout.model_dump(),
        **_describe(text, path, inventory),
    }


def load_editor_document(workflow_path: str | Path, *, inventory: InventoryConfig | None = None) -> dict[str, Any]:
    """Return a workflow as text and as a graph. With errors, the text is still returned so that it can be fixed."""
    path = Path(workflow_path).absolute()
    raw_bytes = _read_bytes(path)
    try:
        raw = _parse_yaml(_decode(raw_bytes, path))
    except ConfigError:
        raw = None  # not even YAML: the document explains why
    if raw is not None:
        _require_jobs(raw)
    return _document(raw_bytes, path, load_layout(path), inventory)


# Graph


def _ports(ports: tuple[PortSpec, ...]) -> list[dict[str, Any]]:
    return [asdict(port) for port in ports]


def _effective(job: Mapping[str, Any], key: str) -> Any:
    """Return the value of one key of a job, or its default, as the graph shows it."""
    value = job.get(key)
    if value is None:
        info = JobDefinition.model_fields["with_config" if key == "with" else key]
        value = info.get_default(call_default_factory=True)
    return [value] if key == "needs" and isinstance(value, str) else value


def _composite_view(job_id: str, reference: str, path: Path, wf: ValidatedWorkflow | None) -> dict[str, Any]:
    """Describe the template of a `workflow:` job, without its inner jobs becoming nodes."""
    try:
        source = (path.parent / expand_env_vars(reference)).resolve()
        raw = expand_env_vars(read_config_file(source))
        cfg = validate_settings(WorkflowConfig, {"name": "workflow", **_strip_extension_keys(raw)}, origin=source.name)
    except (YameliasError, OSError, ValueError) as exc:
        cause = exc.cause if isinstance(exc, YameliasError) else str(exc)
        return {"inputs": [], "outputs": [], "jobs": [], "error": cause}
    resolved = wf.composite_outputs.get(job_id, {}) if wf else {}
    return {
        "inputs": [{"name": name, **spec.model_dump()} for name, spec in cfg.inputs.items()],
        "outputs": [
            {
                "name": name,
                "kind": _output_kind(wf, resolved[name]["from"], resolved[name]["output"]) if wf and name in resolved else None,
                **ref.model_dump(by_alias=True),
            }
            for name, ref in cfg.outputs.items()
        ],
        "jobs": [{"id": name, "step": job.step, "workflow": job.workflow} for name, job in cfg.jobs.items()],
        "error": None,
    }


def _output_kind(wf: ValidatedWorkflow, job_id: str, output: str) -> str | None:
    job = wf.jobs[wf.matrix_groups.get(job_id, (job_id,))[0]]
    return next((port.kind for port in wf.steps[job.step].outputs if port.name == output), None)


def _node(job_id: str, job: dict[str, Any], path: Path, wf: ValidatedWorkflow | None) -> dict[str, Any]:
    """Describe one job as it is written, with its ports."""
    fields = {name: _effective(job, key) for name, key in _JOB_FIELDS.items()}
    node = {"id": job_id, "kind": "workflow" if fields["workflow"] else "step", **fields}
    if node["kind"] == "workflow":
        summary = _composite_view(job_id, fields["workflow"], path, wf)
        outputs = [{"name": port["name"], "kind": port["kind"], "required": True} for port in summary["outputs"]]
        return {**node, "ports": {"inputs": summary["inputs"], "outputs": outputs}, "composite_summary": summary}
    spec = (wf.steps if wf else workflow_steps()).get(str(expand_env_vars(fields["step"])))
    ports = {"inputs": _ports(spec.inputs), "outputs": _ports(spec.outputs)} if spec else {"inputs": [], "outputs": []}
    return {**node, "ports": ports, "composite_summary": None}


def _job_edges(job_id: str, job: dict[str, Any]) -> Iterator[dict[str, Any]]:
    """Return the wires that arrive to a job: one per ``{from, output}`` and one per ``needs:``."""
    inputs = _effective(job, "inputs")
    for slot, value in inputs.items() if isinstance(inputs, dict) else ():
        for item in value if isinstance(value, list) else [value]:
            if isinstance(item, dict) and isinstance(item.get("from"), str) and isinstance(item.get("output"), str):
                yield {"kind": "data", "source_ref": item["from"], "source_output": item["output"], "target": job_id, "target_input": slot}
    for need in _effective(job, "needs"):
        yield {"kind": "order", "source_ref": need, "source_output": None, "target": job_id, "target_input": None}


def _edges(jobs: dict[str, Any], nodes: list[dict[str, Any]]) -> list[dict[str, Any]]:
    kinds = {(node["id"], port["name"]): port["kind"] for node in nodes for port in node["ports"]["outputs"]}
    found: dict[str, dict[str, Any]] = {}
    for job_id, job in jobs.items():
        for edge in _job_edges(job_id, job):
            # `train[lr=0.1]` is one cell of the matrix job `train`, which has a single box.
            source = edge["source_ref"].partition("[")[0]
            start = f"{edge['source_ref']}.{edge['source_output']}" if edge["kind"] == "data" else edge["source_ref"]
            end = f"{job_id}.{edge['target_input']}" if edge["kind"] == "data" else job_id
            edge_id = f"{edge['kind']}:{start}->{end}"
            port_kind = kinds.get((source, edge["source_output"]))
            found[edge_id] = {"id": edge_id, "source": source, **edge, "port_kind": port_kind}
    return list(found.values())


def _build_graph(raw: dict[str, Any], path: Path, wf: ValidatedWorkflow | None) -> dict[str, Any]:
    """Describe the jobs of the file itself. A `workflow:` job stays as one node."""
    if wf is None:
        _check_shape(raw)
    doc = _plain(raw)
    nodes = [_node(job_id, job, path, wf) for job_id, job in doc["jobs"].items()]
    return {
        "name": doc.get("name", path.stem),
        "workflow_path": str(path),
        "storage_roots": doc.get("storage_roots") or {},
        "save": doc.get("save") or {},
        "runtime": {key: value for key, value in (doc.get("runtime") or {}).items() if key != _FIXED_RUNTIME},
        "plugins": _plugins(raw),
        "template": _template(doc),
        "nodes": nodes,
        "edges": _edges(doc["jobs"], nodes),
    }


def _template(doc: dict[str, Any]) -> dict[str, Any]:
    return {"inputs": doc.get("inputs") or {}, "outputs": doc.get("outputs") or {}}


# From a graph to the values that the YAML must have


def _bad_graph(origin: str, cause: str, hint: str | None = None) -> ConfigError:
    return ConfigError(code="YAM-CFG-012", origin=origin, cause=cause, hint=hint)


def _section(graph: dict[str, Any], name: str) -> dict[str, Any]:
    value = graph.get(name)
    if value is not None and not isinstance(value, dict):
        raise _bad_graph(f"graph.{name}", "This section must be an object.")
    return value or {}


def _target_job(node: dict[str, Any], old: dict[str, Any]) -> dict[str, Any]:
    """Apply one node to the job it comes from. A field that the node does not have stays as it was."""
    origin = f"graph.nodes.{node['id']}"
    unknown = sorted(set(node) - set(_JOB_FIELDS) - _NODE_INFO)
    if unknown:
        raise _bad_graph(origin, f"Unknown field(s): {', '.join(unknown)}.", f"Valid fields: {', '.join(_JOB_FIELDS)}.")
    job = dict(old)
    for name, key in _JOB_FIELDS.items():
        if name not in node or _same(_effective(old, key), _effective({key: node[name]}, key)):
            continue
        if node[name] in _NOTHING:
            job.pop(key, None)
        else:
            job[key] = _plain(node[name])
    return job


def _edge_keys(edges: Any) -> dict[tuple[Any, ...], dict[str, Any]]:
    if not isinstance(edges, list) or not all(isinstance(edge, dict) for edge in edges):
        raise _bad_graph("graph.edges", "The edges must be a list of objects.")
    found = {}
    for edge in edges:
        data = edge.get("kind", "data") == "data"
        source = edge.get("source_ref") or edge.get("source")
        key = ("data" if data else "order", source, edge.get("source_output"), edge.get("target"), edge.get("target_input"))
        if not all(isinstance(part, str) for part in (key if data else (key[1], key[3]))):
            raise _bad_graph("graph.edges", "An edge needs source and target, and a data edge also source_output and target_input.")
        found[key if data else (*key[:2], None, key[3], None)] = edge
    return found


def _takes_list(job: dict[str, Any], node: dict[str, Any], slot: str) -> bool:
    spec = workflow_steps().get(str(job.get("step")))
    ports = node.get("ports")
    shown = ports.get("inputs") if isinstance(ports, dict) else None
    known = _ports(spec.inputs) if spec else shown if isinstance(shown, list) else []
    return any(isinstance(p, dict) and p.get("name") == slot and p.get("kind") in LIST_PORT_ITEM_KINDS for p in known)


def _wire(job: dict[str, Any], node: dict[str, Any], key: tuple[Any, ...], *, add: bool) -> None:
    """Add or remove one edge in the ``inputs:`` or ``needs:`` of a job that may already have the change."""
    kind, source, output, _, slot = key
    if kind == "order":
        needs = [need for need in _effective(job, "needs") if need != source]
        if add != (source in _effective(job, "needs")):
            job["needs"] = [*needs, source] if add else needs
            if not job["needs"]:
                del job["needs"]
        return
    ref = {"from": source, "output": output}
    inputs = dict(_effective(job, "inputs"))
    value = inputs.get(slot)
    items = value if isinstance(value, list) else [] if value is None else [value]
    if add == (ref in items):
        return
    if not add:
        items = [item for item in items if item != ref]
        if items:
            inputs[slot] = items
        else:
            del inputs[slot]
    elif isinstance(value, list) or _takes_list(job, node, slot):
        inputs[slot] = [*items, ref]
    else:
        inputs[slot] = ref
    job["inputs"] = inputs
    if not inputs:
        del job["inputs"]


def _rename_ref(ref: Any, renames: dict[str, str]) -> Any:
    if not isinstance(ref, str):
        return ref
    job, bracket, cell = ref.partition("[")  # `train[lr=0.1]` is one cell of `train`
    return renames.get(job, job) + bracket + cell


def _rename_wires(value: Any, renames: dict[str, str]) -> Any:
    """Copy a value with every ``{from, output}`` inside it pointing to the new names."""
    if not renames:
        return value
    if isinstance(value, list):
        return [_rename_wires(item, renames) for item in value]
    if not isinstance(value, dict):
        return value
    is_wire = "from" in value and "output" in value
    return {key: _rename_ref(item, renames) if is_wire and key == "from" else _rename_wires(item, renames) for key, item in value.items()}


def _rename_job_refs(job: Any, renames: dict[str, str]) -> Any:
    """Point the ``inputs`` and the ``needs`` of a job or a node to the new names."""
    if not isinstance(job, dict):
        return job
    job = {key: _rename_wires(value, renames) if key == "inputs" else value for key, value in job.items()}
    if "needs" in job:
        needs = job["needs"]
        job["needs"] = [_rename_ref(need, renames) for need in needs] if isinstance(needs, list) else _rename_ref(needs, renames)
    return job


def _renames(raw: dict[str, Any], graph: dict[str, Any]) -> dict[str, str]:
    """Return the jobs with a new name: those whose node says its ``original_id``."""
    nodes = graph.get("nodes")
    renames: dict[str, str] = {}
    origins: set[str] = set()
    for node in nodes if isinstance(nodes, list) else ():
        if not isinstance(node, dict) or node.get("original_id") is None or not isinstance(node.get("id"), str):
            continue
        origin = node["original_id"]
        if not isinstance(origin, str) or origin not in raw["jobs"] or origin in origins:
            raise _bad_graph(f"graph.nodes.{node['id']}.original_id", "It must be the id of a job of the file, used only once.")
        origins.add(origin)
        if origin != node["id"]:
            renames[origin] = node["id"]
    return renames


def _save_renames(raw: dict[str, Any], graph: dict[str, Any]) -> dict[str, str]:
    """Return the saved results with a new name, from the ``save_renames`` of the graph: ``{new name: name in the file}``."""
    given = _section(graph, "save_renames")
    names, rules = list(given.values()), raw.get("save") or {}
    if not all(isinstance(name, str) and name in rules for name in names) or len(set(names)) != len(names):
        raise _bad_graph("graph.save_renames", "Each value must be the name of a saved result of the file, used only once.")
    if not given.keys() <= _section(graph, "save").keys():
        raise _bad_graph("graph.save_renames", "Each key must be the new name of a saved result in `save`.")
    return {old: new for new, old in given.items() if old != new}


def _rename_rules(raw: dict[str, Any], renames: dict[str, str]) -> dict[str, Any]:
    """Return the values of the file as if the saved results already had their new names."""
    if not renames:
        return raw
    taken = set(renames.values())
    return {**raw, "save": {renames.get(key, key): rule for key, rule in raw["save"].items() if key in renames or key not in taken}}


def _renamed_document(raw: dict[str, Any], renames: dict[str, str]) -> dict[str, Any]:
    """Return the values of the file as if the jobs already had their new names."""
    if not renames:
        return raw
    taken = set(renames.values())
    jobs = {
        renames.get(job_id, job_id): _rename_job_refs(job, renames)
        for job_id, job in raw["jobs"].items()
        if job_id in renames or job_id not in taken
    }
    return {**{key: _rename_wires(raw[key], renames) if key in ("save", "outputs") else raw[key] for key in raw}, "jobs": jobs}


def _renamed_graph(graph: dict[str, Any], renames: dict[str, str]) -> dict[str, Any]:
    """Update the wires that still use the old name of a job, when no other job has that name now."""
    nodes = graph.get("nodes")
    used = {node.get("id") for node in nodes if isinstance(node, dict)} if renames and isinstance(nodes, list) else set()
    renames = {old: new for old, new in renames.items() if old not in used}
    if not renames:
        return graph
    graph = {key: _rename_wires(value, renames) if key in ("save", "template") else value for key, value in graph.items()}
    graph["nodes"] = [_rename_job_refs(node, renames) for node in graph["nodes"]]
    if isinstance(graph.get("edges"), list):
        ends = ("source", "source_ref", "target")
        graph["edges"] = [
            {key: _rename_ref(value, renames) if key in ends else value for key, value in edge.items()} if isinstance(edge, dict) else edge
            for edge in graph["edges"]
        ]
    return graph


def _target_jobs(old: dict[str, Any], graph: dict[str, Any]) -> dict[str, Any]:
    """Return the jobs that the YAML must have.

    Wires are both in the nodes (``inputs``, ``needs``) and in ``edges``, and an editor may change either one.
    So only the edges that were added or removed, compared with the file, are applied to the nodes.
    """
    nodes = graph.get("nodes")
    if not isinstance(nodes, list) or not all(isinstance(n, dict) and isinstance(n.get("id"), str) for n in nodes):
        raise _bad_graph("graph.nodes", "The nodes must be a list of objects with an id.")
    by_id = {node["id"]: node for node in nodes}
    if len(by_id) != len(nodes):
        raise _bad_graph("graph.nodes", "Two nodes have the same id.")
    if any(not isinstance(node.get(name) or {}, dict) for node in nodes for name in ("inputs", "with_config", "matrix")):
        raise _bad_graph("graph.nodes", "The inputs, with_config and matrix of a node must be objects.")
    for node in nodes:
        needs = node.get("needs") or []
        if not isinstance(needs, list) or not all(isinstance(need, str) for need in needs):
            raise _bad_graph(f"graph.nodes.{node['id']}.needs", "It must be a list of job ids.")
    order = [*(job_id for job_id in old if job_id in by_id), *(job_id for job_id in by_id if job_id not in old)]
    jobs = {job_id: _target_job(by_id[job_id], old.get(job_id) or {}) for job_id in order}
    if graph.get("edges") is not None:
        given = _edge_keys(graph["edges"])
        before = _edge_keys([edge for job_id, job in old.items() for edge in _job_edges(job_id, job or {})])
        changes = [*((key, False) for key in before if key not in given), *((key, True) for key in given if key not in before)]
        for key, add in changes:
            if key[3] in jobs:
                _wire(jobs[key[3]], by_id[key[3]], key, add=add)
            elif add:
                raise _bad_graph("graph.edges", f"An edge goes to the unknown job '{key[3]}'.")
    return jobs


def _target_document(raw: dict[str, Any], graph: dict[str, Any]) -> dict[str, Any]:
    """Return the values that the YAML must have after applying ``graph``. Anything it does not show stays."""
    unknown = sorted(set(graph) - _GRAPH_KEYS)
    if unknown:
        raise _bad_graph("graph", f"Unknown field(s): {', '.join(unknown)}.", f"Valid fields: {', '.join(sorted(_GRAPH_KEYS))}.")
    if "plugins" in graph and _plugins({"plugins": graph["plugins"]}) != _plugins(raw):
        raise _plugin_change()
    doc = _plain(raw)
    if "template" in graph and not _same(_template(doc), graph["template"]):
        raise _bad_graph("graph.template", "The inputs and outputs of a template can only be changed in the YAML view.")
    target = {**doc, "jobs": _target_jobs(doc["jobs"], graph)}
    if "name" in graph and ("name" in doc or graph["name"] != Path(str(graph.get("workflow_path", ""))).stem):
        target["name"] = graph["name"]
    for name in ("runtime", "storage_roots", "save"):
        if name not in graph:
            continue
        new, old = _plain(_section(graph, name)), doc.get(name) or {}
        if name == "runtime" and _FIXED_RUNTIME in {*new, *old}:
            if _FIXED_RUNTIME in new and new[_FIXED_RUNTIME] != old.get(_FIXED_RUNTIME):
                raise _bad_graph(f"graph.runtime.{_FIXED_RUNTIME}", "The folder of the runs can only be changed in the YAML view.")
            new = {**new, **{key: old[key] for key in (_FIXED_RUNTIME,) if key in old}}
        if _same(old, new):
            continue
        if new:
            target[name] = new
        else:
            target.pop(name, None)
    return target


# Writing only what changed


class _Resolver(VersionedResolver):
    """Give plain values the type that PyYAML gives them, because PyYAML reads the workflows to run them."""

    @property
    def processing_version(self) -> Any:
        return (1, 1)

    @property
    def versioned_resolver(self) -> Any:
        return yaml.SafeLoader.yaml_implicit_resolvers


class _Representer(RoundTripRepresenter):
    pass


def _represent_float(representer: Any, value: float) -> Any:
    text = repr(value)
    if not math.isfinite(value):
        text = ".nan" if math.isnan(value) else ".inf" if value > 0 else "-.inf"
    elif "e" in text and "." not in text:
        text = text.replace("e", ".0e")  # PyYAML reads 2e-05 as text
    return representer.represent_scalar("tag:yaml.org,2002:float", text)


_Representer.add_representer(float, _represent_float)
_Representer.add_representer(type(None), lambda r, _: r.represent_scalar("tag:yaml.org,2002:null", "null"))

# Text that can be written as a `|` block without changing it.
_BLOCK_TEXT = re.compile(r"\S[^\r\t\x00-\x08\x0b-\x1f\x7f-\x9f\u2028\u2029\ufeff]*\n[^\r\t\x00-\x08\x0b-\x1f\x7f-\x9f\u2028\u2029\ufeff]*")
_ALIAS = re.compile(r"(?:[\s:,\[\-]|#[^\n]*)*(\*[^\s,\]}]+)")
_NO_VALUE = {"map": re.compile(r"\s*:"), "seq": re.compile(r"(?:\s|#[^\n]*)*-")}


def _yaml_engine() -> YAML:
    engine = YAML(typ="rt")
    engine.Resolver = _Resolver
    engine.Representer = _Representer
    engine.preserve_quotes = True
    engine.width = 1_000_000
    return engine


def _styled(value: Any, *, flow: bool) -> Any:
    """Choose how a new value is written: references and lists of words on one line, everything else in blocks."""
    if isinstance(value, dict):
        flow = flow or ("from" in value and all(not isinstance(item, dict | list) for item in value.values()))
        styled: Any = CommentedMap((key, _styled(item, flow=flow)) for key, item in value.items())
    elif isinstance(value, list):
        flow = flow or all(not isinstance(item, dict | list) for item in value)
        styled = CommentedSeq(_styled(item, flow=flow) for item in value)
    else:
        is_block = isinstance(value, str) and not flow and _BLOCK_TEXT.fullmatch(value)
        return LiteralScalarString(value) if is_block else value
    if flow:
        styled.fa.set_flow_style()
    return styled


@dataclass(frozen=True)
class _Child:
    """A value inside a mapping or a list, and where its text is."""

    node: Any
    alias: bool
    start: int
    end: int
    key: Any = ""
    key_node: Any = None

    @property
    def is_merge(self) -> bool:
        return self.key_node is not None and str(self.key_node.tag).endswith(":merge")

    @property
    def is_block(self) -> bool:
        return not self.alias and not isinstance(self.node, ScalarNode) and not self.node.flow_style


# Start and end of the text of each entry of a mapping or a list, with its key or its dash.
_Spans = list[tuple[int, int]]
_Edit = tuple[int, int, str]

_COMMENT = re.compile(r"#[^\r\n]*")
# What may follow an entry of a `{...}` or `[...]` that has a line for itself.
_FLOW_TAIL = re.compile(r"[ \t]*(,?)[ \t]*(?:#[^\r\n]*)?(?=\r?\n)")
# The comment on the line of a value, when nothing else is on it.
_AFTER_VALUE = re.compile(r"[ \t]*,?[ \t]*(#[^\r\n]*)")
_BEFORE_DASH = re.compile(r"(?:\s|#[^\n]*|[&!]\S*)*+")


def _cannot_write() -> ConfigError:
    return ConfigError(
        code="YAM-CFG-012",
        origin="graph",
        cause="This change cannot be written without risking the rest of the file.",
        hint="Make it in the YAML view.",
    )


def _comments(text: str) -> list[tuple[int, str]]:
    """Return the position and the text of every comment. A `#` inside a value is not one."""
    found: list[tuple[int, str]] = []
    position = 0
    for token in yaml.scan(text, Loader=yaml.SafeLoader):
        start, end = token.start_mark.index, token.end_mark.index
        if end <= position:
            continue
        gaps = [(position, start)]
        if isinstance(token, yaml.ScalarToken) and token.style in ("|", ">"):
            gaps.append((start, text.find("\n", start, end)))  # `|  # comment`
        found += [(match.start(), match.group().rstrip()) for gap in gaps for match in _COMMENT.finditer(text, *gap)]
        position = end
    return found + [(match.start(), match.group().rstrip()) for match in _COMMENT.finditer(text, position)]


def _key_value(key: Any) -> Any:
    """Return a key with the type that PyYAML gives it: `0`, `"0"` and `false` are different keys."""
    tag = str(key.tag)
    if not isinstance(key, ScalarNode):
        raise _cannot_write()
    if tag.endswith((":str", ":merge", ":value")):
        return key.value
    try:
        return yaml.SafeLoader("").construct_object(yaml.ScalarNode(tag, key.value))
    except _YAML_ERRORS as exc:
        raise _cannot_write() from exc


def _merge_sources(merge: Any) -> list[Any]:
    return merge.value if isinstance(merge, SequenceNode) else [merge]


def _inherited_keys(merge: Any) -> set[Any]:
    """Return the keys that a `<<:` brings."""
    keys: set[Any] = set()
    for source in _merge_sources(merge):
        for key, value in source.value:
            keys |= _inherited_keys(value) if str(key.tag).endswith(":merge") else {_key_value(key)}
    return keys


class _Patcher:
    """Collect the smallest changes that turn the values of a YAML text into others."""

    def __init__(self, text: str, renames: dict[str, str], save_renames: dict[str, str]) -> None:
        self.text = text
        self.root = _yaml_engine().compose(text)
        self.renames = renames
        sections = {"jobs": renames, "save": save_renames}
        self.new_keys = {id(value): sections[key.value] for key, value in self.root.value if key.value in sections}
        self.edits: list[_Edit] = []
        self.dropped: list[tuple[int, int]] = []  # text of removed values: its comments may go too
        self.expand: set[int] = set()
        self.comments = _comments(text)
        self._known: dict[int, list[_Child]] = {}
        self.map_indent, self.dash_indent = self._indentation()

    # Positions

    def _indentation(self) -> tuple[int, int]:
        """Return how many spaces this file uses for a mapping and for the dash of a list."""
        maps, dashes, pending, seen = [], [], [self.root], set()
        while pending:
            node = pending.pop()
            if id(node) in seen or isinstance(node, ScalarNode):
                continue
            seen.add(id(node))
            if isinstance(node, SequenceNode):
                pending.extend(node.value)
                continue
            for key, value in node.value:
                pending.append(value)
                gap = value.start_mark.column - key.start_mark.column
                if not node.flow_style and not getattr(value, "flow_style", True) and value.start_mark.line > key.start_mark.line:
                    (maps if isinstance(value, MappingNode) else dashes).append(gap)
        return max(min(maps, default=2), 1), max(min(dashes, default=2), 0)

    def shared(self) -> list[int]:
        """Return the values with an alias. Those of `x-` sections are left out: the graph never changes them."""
        seen: dict[int, bool] = {}
        found: dict[int, None] = {}

        def visit(node: Any, extension: bool) -> None:
            if id(node) in seen:
                if not seen[id(node)]:
                    found[id(node)] = None
                return
            seen[id(node)] = extension
            if isinstance(node, MappingNode):
                for key, value in node.value:
                    visit(value, extension or (node is self.root and str(key.value).startswith("x-")))
            elif isinstance(node, SequenceNode):
                for value in node.value:
                    visit(value, extension)

        visit(self.root, False)
        return list(found)

    def _child(self, position: int, node: Any, parent_start: int, **key: Any) -> _Child:
        """Find the text of a value that comes after ``position``."""
        alias = node.start_mark.index < parent_start
        if alias:
            match = _ALIAS.match(self.text, position)
        elif isinstance(node, ScalarNode) and not node.value and node.style is None and node.anchor is None:
            match = _NO_VALUE["map" if key else "seq"].match(self.text, position)
            if match:
                return _Child(node, False, match.end(), match.end(), **key)
        else:
            return _Child(node, False, node.start_mark.index, self._end(node), **key)
        if match is None:
            raise _cannot_write()
        return _Child(node, True, match.start(1), match.end(1), **key)

    def _children(self, node: Any) -> list[_Child]:
        if id(node) not in self._known:
            children: list[_Child] = []
            position = start = node.start_mark.index
            for item in node.value:
                if isinstance(node, MappingNode):
                    key, value = item
                    if key.start_mark.index < position:
                        raise _cannot_write()  # the key is an alias
                    child = self._child(key.end_mark.index, value, key.start_mark.index, key=_key_value(key), key_node=key)
                else:
                    child = self._child(position, item, max(position, start))
                position = child.end
                children.append(child)
            self._known[id(node)] = children
        return self._known[id(node)]

    def _spans(self, node: Any, children: list[_Child]) -> _Spans:
        if isinstance(node, MappingNode):
            return [(child.key_node.start_mark.index, child.end) for child in children]
        if node.flow_style:
            return [(child.start, child.end) for child in children]
        spans: _Spans = []
        position = node.start_mark.index
        for child in children:
            match = _BEFORE_DASH.match(self.text, position)
            if match is None or self.text[match.end() : match.end() + 1] != "-":
                raise _cannot_write()
            spans.append((match.end(), child.end))
            position = child.end
        return spans

    def _end(self, node: Any) -> int:
        """Return where the text of a value ends, without the comments and blank lines after it."""
        if not isinstance(node, ScalarNode) and not node.flow_style:
            return self._children(node)[-1].end
        start, end = node.start_mark.index, node.end_mark.index
        return start + len(self.text[start:end].rstrip())

    def _line_start(self, position: int) -> int:
        start = self.text.rfind("\n", 0, position) + 1
        return start + self.text.startswith("\ufeff", start)

    def _line_end(self, position: int) -> int:
        end = self.text.find("\n", position)
        if end < 0:
            return len(self.text)
        return end - 1 if self.text[max(end - 1, 0)] == "\r" else end

    def _next_line(self, position: int) -> int:
        return self.text.find("\n", position) + 1 or len(self.text)

    def _starts_line(self, position: int) -> bool:
        return not self.text[self._line_start(position) : position].strip(" ")

    def _own_line(self, span: tuple[int, int], *, flow: bool) -> bool:
        return self._starts_line(span[0]) and (not flow or _FLOW_TAIL.match(self.text, span[1]) is not None)

    def _above(self, position: int) -> int:
        """Return where the lines of comments just above a line start, or that line."""
        start = self._line_start(position)
        while start and self.text[self._line_start(start - 1) : start].lstrip().startswith("#"):
            start = self._line_start(start - 1)
        return start

    # New text

    def _dump(self, value: Any) -> list[str]:
        engine = _yaml_engine()
        engine.indent(mapping=self.map_indent, sequence=self.dash_indent + 2, offset=self.dash_indent)
        out = io.StringIO()
        engine.dump(value, out)
        return out.getvalue().rstrip("\n").split("\n")

    def _after_key(self, value: Any, column: int, *, flow: bool) -> str:
        """Write what goes after a key that starts at ``column``, with the colon."""
        first, *rest = self._dump({"k": _styled(value, flow=flow)})
        return "\n".join([first[1:], *(" " * column + line if line else "" for line in rest)])

    def _key_text(self, key: Any) -> str:
        return self._dump({key: None})[0].removesuffix(": null")

    def _item(self, value: Any, column: int, *, flow: bool) -> str:
        """Write an item of a list, whose content starts at ``column``."""
        styled = _styled(value, flow=flow)
        if not isinstance(value, dict | list) or not value or styled.fa.flow_style():
            return self._after_key(value, column - self.map_indent, flow=flow)[1:].lstrip(" ")
        lines = self._dump(styled)
        margin = len(lines[0]) - len(lines[0].lstrip(" "))
        return ("\n" + " " * column).join(line[margin:] for line in lines)

    def _path_comment(self, child: _Child, old: Any, new: Any) -> tuple[int, int] | None:
        """Return where the comment of the `path:` of a file is, when only the path stays: `{path: a.csv, ...}` -> `a.csv`."""
        if child.alias or not isinstance(child.node, MappingNode) or not isinstance(old, dict) or not isinstance(new, str):
            return None
        for part in self._children(child.node):
            if part.key == "path" and (match := _AFTER_VALUE.match(self.text, part.end)):
                return match.span(1)
        return None

    def _with_gap(self, start: int, end: int) -> str:
        """Return a comment with the spaces before it, or with two when it has its own line."""
        before = self.text[self._line_start(start) : start]
        gap = before[len(before.rstrip()) :] if before.strip() else ""
        return (gap or "  ") + self.text[start:end].rstrip()

    def _replace(self, start: int, child: _Child, new: str, *, survivors: bool, about: tuple[int, int] | None = None) -> None:
        """Replace the text from ``start`` to the end of a value, keeping the comments of its first line.

        With ``survivors``, the new value still has a part of the old one, so no comment inside may be lost.
        ``about`` is a comment from further inside that is also about the new value.
        """
        end = child.end
        is_text = isinstance(child.node, ScalarNode)
        lead = _COMMENT.search(self.text, start, child.start)
        if lead is None and not child.alias and (not is_text or child.node.style in ("|", ">")):
            lead = _COMMENT.search(self.text, child.start, self._line_end(child.start))  # after an anchor, a `|` or a `{`
            if lead and not is_text and child.node.value and self._children(child.node)[0].start < lead.start():
                lead = None  # it is about the first value inside
        first, newline, rest = new.partition("\n")
        notes = [span for span in (lead.span() if lead else None, about) if span]
        first += "".join(self._with_gap(*span) for span in notes)
        if child.is_block:
            end = self._line_end(end)  # the comment after the last value inside is about that value
        inner = (child.start, end)
        if not child.is_block and (newline or notes) and self.text[end : self._line_end(end)].strip():
            if not re.match(r"[ \t]+#", self.text[end:]):
                raise _cannot_write()
            first += self.text[end : self._line_end(end)]
            notes.append((end, self._line_end(end)))
            end = self._line_end(end)
        if not survivors:
            self.dropped += [(start, lead.start()), (lead.end(), inner[1])] if lead else [inner]
        if len(notes) > 1:
            self.dropped += notes  # they are all kept, but now read as a single comment
        self.edits.append((start, end, first + newline + rest))

    def _remove(self, spans: _Spans, gone: list[int], *, flow: bool) -> None:
        """Delete some entries, but never all of them."""
        kept = [i for i in range(len(spans)) if i not in set(gone)]
        done = -1
        for i in gone:
            start, end = spans[i]
            if self._own_line(spans[i], flow=flow):
                self.dropped.append((start, self._line_end(end)))
                if i > done:
                    self.edits.append((self._line_start(start), self._next_line(end), ""))
                continue
            self.dropped.append((start, end if flow else self._line_end(end)))
            if i <= done:
                continue
            # The entry shares its line, so the next one that stays takes its place.
            done = next((j for j in kept if j > i), len(spans)) - 1
            if done + 1 < len(spans):
                self.edits.append((start, spans[done + 1][0], ""))
            elif flow and i:
                before = spans[i - 1][1]
                self.edits.append((start if "\n" in self.text[before:start] else before, spans[-1][1], ""))
            else:
                raise _cannot_write()

    def _insert(self, spans: _Spans, after: int | None, texts: list[str], column: int, *, flow: bool, gap: str = "\n") -> None:
        """Write new entries after one that stays, or before all of them."""
        if not texts:
            return
        margin = " " * column
        if after is None:
            start = spans[0][0]
            comma = "," if flow else ""
            if self._own_line(spans[0], flow=flow):
                top = self._above(start)
                self.edits.append((top, top, "".join(f"{margin}{text}{comma}\n" for text in texts)))
            else:
                self.edits.append((start, start, "".join(f"{text}, " if flow else f"{text}\n{margin}" for text in texts)))
            return
        end = spans[after][1]
        line_end = self._line_end(end)
        if not flow:
            self.edits.append((line_end, line_end, "".join(f"{gap}{margin}{text}" for text in texts)))
        elif self._own_line(spans[after], flow=True):
            tail = _FLOW_TAIL.match(self.text, end)
            comma = tail.group(1) if tail else ""
            if not comma:
                self.edits.append((end, end, ","))
            self.edits.append((line_end, line_end, ",".join(f"\n{margin}{text}" for text in texts) + comma))
        else:
            self.edits.append((end, end, "".join(f", {text}" for text in texts)))

    # Comparing

    def sync(self, node: Any, old: Any, new: Any) -> bool:
        """Change ``node`` in place. Return False, without any edit, when its whole text must be written again."""
        if _identical(old, new) and (not self.expand or isinstance(node, ScalarNode)):
            return True
        before = len(self.edits), len(self.dropped)
        done = False
        if node.value and isinstance(node, MappingNode) and isinstance(old, dict) and isinstance(new, dict):
            done = self._sync_map(node, old, new)
        elif node.value and isinstance(node, SequenceNode) and isinstance(old, list) and isinstance(new, list):
            done = self._sync_list(node, old, new)
        if not done:
            del self.edits[before[0] :], self.dropped[before[1] :]
        return done

    def _keeps(self, child: _Child, old: Any, new: Any) -> bool:
        """Return True when the text of ``child`` is already right, or was changed in place."""
        if child.alias:
            return _identical(old, new) and id(child.node) not in self.expand
        return self.sync(child.node, old, new)

    def _expand_merge(self, child: _Child, values: dict[Any, Any], column: int, *, flow: bool) -> None:
        """Write the values that a `<<:` brings instead of it, without touching the entries next to it."""
        start, end = child.key_node.start_mark.index, child.end
        texts = [self._key_text(key) + self._after_key(value, column, flow=flow) for key, value in values.items()]
        if flow:
            self.edits.append((start, end, ", ".join(texts)))
            return
        comment = _COMMENT.search(self.text, end, self._line_end(end))
        lines = [comment.group(), *texts] if comment else texts
        self.edits.append((start, self._line_end(end), f"\n{' ' * column}".join(lines)))

    def _sync_map(self, node: Any, old: dict[Any, Any], new: dict[Any, Any]) -> bool:
        children = self._children(node)
        own = {child.key: child for child in children if not child.is_merge}
        merges = [i for i, child in enumerate(children) if child.is_merge]
        if len(own) + len(merges) != len(children):
            raise _bad_graph("workflow", "The YAML has a repeated key.", "Remove one of them in the YAML view.")
        flow = bool(node.flow_style)
        renames = self.new_keys.get(id(node), {})
        taken = set(renames.values())
        names = {key: renames.get(key, key) for key in own if key in renames or key not in taken}
        names = {key: name for key, name in names.items() if name in new}
        # What a `<<:` brings cannot be removed in place, so its values are written here instead.
        opened = any(id(source) in self.expand for i in merges for source in _merge_sources(children[i].node)) or any(
            key not in new or key in renames for i in merges for key in _inherited_keys(children[i].node)
        )
        inherited = {key: new[key] for key in old if opened and key not in own and key in new and key not in taken}
        gone = [
            i
            for i, child in enumerate(children)
            if (opened and not (inherited and i == merges[0]) if child.is_merge else child.key not in names)
        ]
        if len(gone) == len(children):
            return False
        spans = self._spans(node, children)
        column = spans[0][0] - self._line_start(spans[0][0])
        if flow:
            first_own = next((start for start, end in spans if self._own_line((start, end), flow=True)), None)
            column = column if first_own is None else first_own - self._line_start(first_own)
        self._remove(spans, gone, flow=flow)
        for i, child in enumerate(children):
            if i in gone:
                continue
            if child.is_merge:
                if opened:
                    self._expand_merge(child, inherited, column, flow=flow)
                continue
            name, key = names[child.key], child.key_node
            if name != child.key:
                self.edits.append((key.start_mark.index, key.end_mark.index, self._key_text(name)))
            if not self._keeps(child, old[child.key], new[name]):
                text = self._after_key(new[name], column, flow=flow)
                about = self._path_comment(child, old[child.key], new[name])
                self._replace(key.end_mark.index, child, text, survivors=_overlap(old[child.key], new[name]), about=about)
        present = {*names.values(), *inherited}
        if not opened:
            present |= {key for key in old if key not in own and key in new and _identical(old[key], new[key])}
        texts = [self._key_text(key) + self._after_key(value, column, flow=flow) for key, value in new.items() if key not in present]
        kept = [i for i in range(len(children)) if i not in gone]
        self._insert(spans, kept[-1], texts, column, flow=flow, gap=self._gap(spans, kept))
        return True

    def _gap(self, spans: _Spans, kept: list[int]) -> str:
        """Return what separates two entries of a block: a blank line if the last ones have it."""
        if len(kept) < 2:
            return "\n"
        between = self.text[spans[kept[-2]][1] : spans[kept[-1]][0]]
        return "\n\n" if re.search(r"\n[ \t]*\r?\n", between) else "\n"

    def _sync_list(self, node: Any, old: list[Any], new: list[Any]) -> bool:
        children = self._children(node)
        before = _rename_wires(old, self.renames)  # a renamed job is still the same wire
        sources = _align(before, new)
        used = {i for i in sources if i is not None}
        if not used:
            return False
        flow = bool(node.flow_style)
        spans = self._spans(node, children)
        gone = [i for i in range(len(old)) if i not in used]
        first = next((start for start, end in spans if self._own_line((start, end), flow=flow)), spans[0][0])
        column = first - self._line_start(first)
        changes: dict[int, list[_Edit]] = {}
        for j, i in enumerate(sources):
            if i is None:
                continue
            child, mark = children[i], len(self.edits)
            if not self._keeps(child, old[i], new[j]):
                start = child.start - self._line_start(child.start)
                space = " " * self.text[: child.start].endswith("-")  # an item without a value ends in its dash
                text = space + self._item(new[j], start + len(space), flow=flow)
                about = self._path_comment(child, old[i], new[j])
                self._replace(child.start, child, text, survivors=_overlap(old[i], new[j]), about=about)
            changes[i] = self.edits[mark:]
        dash = "" if flow else "- "
        added = {
            j: dash + self._item(new[j], column + len(dash), flow=flow) for j, i in enumerate(sources) if i is None
        }
        # An item that looks changed, and not removed, must not lose its comments.
        changed = {i for i in _align(before, new, loose=True) if i is not None} - used
        dropped = len(self.dropped)
        order = [i for i in sources if i is not None]
        if order == sorted(order):
            self._remove(spans, gone, flow=flow)
            last: int | None = None
            texts: list[str] = []
            for j, i in enumerate(sources):
                if i is None:
                    texts.append(added[j])
                    continue
                self._insert(spans, last, texts, column, flow=flow)
                last, texts = i, []
            self._insert(spans, last, texts, column, flow=flow)
        else:
            del self.edits[len(self.edits) - sum(map(len, changes.values())) :]
            self.dropped += [(spans[i][0], spans[i][1] if flow else self._line_end(spans[i][1])) for i in gone]
            self._reorder(spans, [added[j] if i is None else i for j, i in enumerate(sources)], changes, column, flow=flow)
        kept_comments = [spans[i] for i in changed]
        self.dropped[dropped:] = [span for span in self.dropped[dropped:] if all(span[0] != start for start, _ in kept_comments)]
        return True

    def _reorder(
        self, spans: _Spans, order: list[int | str], changes: dict[int, list[_Edit]], column: int, *, flow: bool
    ) -> None:
        """Move the text of the items of a list, each one with its own comments."""
        margin = " " * column
        if flow and not all(self._own_line(span, flow=True) for span in spans):
            parts = [part if isinstance(part, str) else self._slice(*spans[part], changes[part]) for part in order]
            self.edits.append((spans[0][0], spans[-1][1], ", ".join(parts)))
            return
        first = spans[0][0]
        shares_line = not self._starts_line(first)
        top = first if shares_line else self._above(first)
        starts = [top, *(self._next_line(end) for _, end in spans[:-1])]
        parts = []
        for part in order:
            if isinstance(part, str):
                parts.append(f"{margin}{part}{',' if flow else ''}")
                continue
            end = spans[part][1]
            edits = changes[part]
            tail = _FLOW_TAIL.match(self.text, end) if flow else None
            if tail and not tail.group(1):
                edits = [*edits, (end, end, ",")]
            text = self._slice(starts[part], self._line_end(end), edits)
            parts.append(margin + text if shares_line and part == 0 else text)
        joined = "\n".join(parts)
        self.edits.append((top, self._line_end(spans[-1][1]), joined.lstrip() if shares_line else joined))

    # Result

    def _outside_deleted(self, edits: list[_Edit]) -> Iterator[_Edit]:
        """Return the edits, moving what goes after a deleted line to the end of the line before it."""
        deleted = sorted(((start, end) for start, end, text in edits if not text), reverse=True)
        for start, end, text in edits:
            if start == end:
                for first, last in deleted:
                    if first < start <= last and first == self._line_start(first):
                        start = end = self._line_end(first - 1)
            yield start, end, text

    def _slice(self, low: int, high: int, edits: list[_Edit]) -> str:
        """Return a part of the text with its edits."""
        newline = "\r\n" if "\r\n" in self.text else "\n"
        parts, position = [], low
        # The sort is stable, so inner values come first.
        for start, end, text in sorted(self._outside_deleted(edits), key=lambda edit: edit[:2]):
            if start < position:
                raise _cannot_write()
            parts += [self.text[position:start], text.replace("\r\n", "\n").replace("\n", newline)]
            position = end
        result = "".join([*parts, self.text[position:high]])
        return result.removesuffix("\n").removesuffix("\r") if position > high else result

    def _keeps_comments(self, text: str) -> bool:
        """Check that only the comments of what was removed are gone."""
        expected = Counter(
            comment for position, comment in self.comments if not any(start <= position < end for start, end in self.dropped)
        )
        return not expected - Counter(comment for _, comment in _comments(text))

    def patched(self, old: Any, new: Any, expand: set[int]) -> str | None:
        """Return the new text. The aliases of the values in ``expand`` are replaced by the value itself."""
        self.edits, self.dropped, self.expand = [], [], expand
        if not self.sync(self.root, old, new):
            return None
        text = self._slice(0, len(self.text), self.edits)
        return text if _reads_as(text, new) and self._keeps_comments(text) else None


def _reads_as(text: str, target: Any) -> bool:
    try:
        return _identical(_parse_yaml(text), target)
    except ConfigError:
        return False


def apply_graph_to_yaml(original_yaml: str, graph: dict[str, Any]) -> str:
    """Write the changes of ``graph`` in the YAML text, leaving everything else as it was.

    Comments inside a removed job go with it. Those around it stay, because they may be about something else.
    The result is read again before returning it: it must have exactly the values of the graph, with their types,
    and every comment of what was not removed.
    """
    _check_size(graph)
    raw = _parse_yaml(original_yaml)
    _require_jobs(raw)
    _check_shape(raw)
    renames = _renames(raw, graph)
    save_renames = _save_renames(raw, graph)
    base = _renamed_document(_rename_rules(raw, save_renames), renames)
    target = _typed(base, _target_document(base, _renamed_graph(graph, renames)))
    if _identical(raw, target):
        return original_yaml
    try:
        patcher = _Patcher(original_yaml, renames, save_renames)
        # Changing a value that other jobs reuse with an alias must not change them: they get their own copy.
        shared = patcher.shared()
    except (RuamelYAMLError, *_YAML_ERRORS) as exc:
        raise _cannot_write() from exc
    failure: Exception | None = None
    for expand in [set(), *({node} for node in shared[:20]), set(shared)]:
        try:
            text = patcher.patched(raw, target, expand)
        except (ConfigError, RuamelYAMLError, *_YAML_ERRORS) as exc:
            failure = failure or exc
            continue
        if text is not None:
            return text
    if isinstance(failure, ConfigError):
        raise failure
    raise _cannot_write() from failure


# The plugin allowlist


def _plugins(raw: Mapping[str, Any]) -> Any:
    """Return the ``plugins:`` section with every default, or as it is when it is wrong."""
    section = raw.get("plugins")
    try:
        return validate_settings(PluginsConfig, {} if section is None else section, origin="plugins").model_dump()
    except ConfigError:
        return {"invalid": _plain(section)}


def _plugin_change() -> WorkflowSecurityError:
    return WorkflowSecurityError(
        "The editor cannot change `plugins:`, because plugins run code on this computer.",
        origin="plugins",
        hint="Edit that section in the file itself.",
    )


# `plugins` can also be written with escapes, such as `"\x70lugins"`, or split with a `\` at the end of a line.
_MAY_HAVE_PLUGINS = re.compile(r"plugins|\\[xu\r\n\x85\u2028\u2029]", re.IGNORECASE)


def _check_plugins(current: str, disk: dict[str, Any] | None, raw: dict[str, Any]) -> None:
    """Refuse new values with other plugins than the file. ``disk`` is None when the file is broken.

    Nobody can tell which plugins a broken file allows, so it can only be repaired here if it never mentions them.
    """
    if disk is None:
        if "plugins" in raw or _MAY_HAVE_PLUGINS.search(current):
            raise _plugin_change()
    elif _plugins(raw) != _plugins(disk):
        raise _plugin_change()


# Checking and saving


def _candidate(current: str, graph: dict[str, Any] | None, yaml_text: str | None) -> str:
    """Return the YAML text that would be saved. It never has other plugins than the file."""
    if (graph is None) == (yaml_text is None):
        raise ConfigError(code="YAM-CFG-012", origin="request", cause="Give either `graph` or `yaml_text`, and not both.")
    _check_given(yaml_text if graph is None else graph)
    try:
        disk = _load_yaml(current)
    except ConfigError:
        disk = None
    if disk is not None:
        _require_jobs(disk)  # a file of another kind is never replaced
    if graph is not None:
        text = apply_graph_to_yaml(current, graph)
    else:
        text = str(yaml_text)
        if "\r\n" in current and "\r" not in text:
            text = text.replace("\n", "\r\n")  # browsers only keep \n
    _check_plugins(current, disk, _parse_yaml(text))
    return text


def validate_editor_payload(
    workflow_path: str | Path,
    *,
    graph: dict[str, Any] | None = None,
    yaml_text: str | None = None,
    inventory: InventoryConfig | None = None,
) -> dict[str, Any]:
    """Check what would be saved, without writing. A change of plugins or a wrong request is an exception."""
    path = Path(workflow_path).absolute()
    current = _decode(_read_bytes(path), path)
    if (graph is None) == (yaml_text is None):
        _candidate(current, graph, yaml_text)
    try:
        text = _candidate(current, graph, yaml_text)
    except ConfigError as exc:
        return {"valid": False, "errors": [exc.to_dict()], "yaml_preview": None, "graph": None}
    return {"yaml_preview": text, **_describe(text, path, inventory)}


_LOCKS: dict[str, threading.Lock] = {}
_LOCKS_GUARD = threading.Lock()


def _lock_for(path: Path) -> threading.Lock:
    with _LOCKS_GUARD:
        return _LOCKS.setdefault(os.path.normcase(path.resolve()), threading.Lock())


def _atomic_write_bytes(target: Path, content: bytes) -> None:
    """Replace a file in one step. Unlike text, bytes keep their line endings on Windows."""
    tmp = target.with_name(f".{target.name}.{os.getpid()}.{uuid.uuid4().hex[:8]}.tmp")
    try:
        tmp.write_bytes(content)
        shutil.copymode(target, tmp)
        for attempt in range(10):
            try:
                os.replace(tmp, target)
                return
            except PermissionError:
                if attempt == 9:
                    raise
                time.sleep(0.005 * (attempt + 1))
    finally:
        if tmp.exists():
            tmp.chmod(stat.S_IREAD | stat.S_IWRITE)  # Windows does not delete read-only files
            tmp.unlink(missing_ok=True)


def save_editor_workflow(
    workflow_path: str | Path,
    *,
    base_revision: str,
    graph: dict[str, Any] | None = None,
    yaml_text: str | None = None,
    layout: Any = None,
    inventory: InventoryConfig | None = None,
) -> dict[str, Any]:
    """Save a workflow if it is valid and nobody changed the file since ``base_revision``."""
    path = Path(workflow_path).absolute()
    with _lock_for(path):
        current = _read_bytes(path)
        revision = compute_yaml_revision(current)
        if base_revision != revision:
            raise WorkflowConflictError(base_revision, revision, origin=path.name)
        text = _candidate(_decode(current, path), graph, yaml_text)
        raw = _parse_yaml(text)
        _require_jobs(raw)
        _validate(raw, path, inventory)
        _check_given(layout)
        document = load_layout(path) if layout is None else validate_settings(LayoutDocument, layout, origin="layout")
        content = text.encode("utf-8")
        result = _document(content, path, document, inventory)
        # Validating takes a moment, and an agent may have written the file meanwhile.
        latest = compute_yaml_revision(_read_bytes(path))
        if latest != revision:
            raise WorkflowConflictError(base_revision, latest, origin=path.name)
        # The layout goes first: if it cannot be written, the workflow and its revision are still the same.
        if layout is not None:
            _write_layout(path, document)
        if content != current:
            _atomic_write_bytes(path, content)
    return result


# Catalog


def _config_schema(spec: StepDescriptor) -> dict[str, Any]:
    try:
        return spec.config_model.model_json_schema()
    except PydanticInvalidForJsonSchema:  # only possible in a plugin: its settings are then edited as text
        return {"type": "object"}


def build_editor_catalog(active_plugins: Mapping[str, StepDescriptor] | None = None) -> dict[str, Any]:
    """Describe every step that can be added, with the schema of its settings.

    ``active_plugins`` are the custom steps that the workflow already allows.
    """
    return {
        "steps": [
            {
                "name": spec.name,
                "extras": list(spec.extras),
                "inputs": _ports(spec.inputs),
                "outputs": _ports(spec.outputs),
                "supports_redaction": spec.supports_redaction,
                "supports_colab": spec.supports_colab,
                "device_sensitive": spec.device_sensitive,
                "cacheable": spec.cacheable,
                "is_plugin": spec.run_fn is not None,
                "config_schema": _config_schema(spec),
            }
            for spec in workflow_steps(extra_steps=active_plugins).values()
        ],
        "list_port_item_kinds": {kind: sorted(items) for kind, items in LIST_PORT_ITEM_KINDS.items()},
        "llm_presets": [asdict(preset) for preset in LLM_PRESETS],
    }
