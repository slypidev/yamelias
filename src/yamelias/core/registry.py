"""Declarative Step Registry describing built-in and custom yamelias steps."""

from __future__ import annotations

from collections.abc import Callable, Mapping, MutableMapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from pydantic import BaseModel, ConfigDict

from yamelias.core.config import (
    ClassificationConfig,
    DeepLearningConfig,
    LLMConfig,
    PreprocessingConfig,
    RAGConfig,
    RuntimeConfig,
    TopicModelingConfig,
    WordcloudConfig,
)
from yamelias.core.errors import ConfigError

# Input kinds that take several files, with the kinds of artifact that fit in them.
LIST_PORT_ITEM_KINDS: dict[str, set[str]] = {
    "file_list": {"file", "dataset"},
    "html_report_list": {"html_report"},
}


class MergeReportsConfig(BaseModel):
    """Settings for the built-in ``merge_reports`` workflow step."""

    model_config = ConfigDict(extra="forbid")

    title: str | None = None
    redact_samples: bool = False


@dataclass(frozen=True)
class PortSpec:
    """Typed input or output artifact slot for a step."""

    name: str
    kind: str
    required: bool = True


@dataclass(frozen=True)
class StepRunContext:
    """Everything a custom step receives. It writes its results inside ``job_dir``, an absolute path."""

    job_id: str
    job_dir: Path
    config: Any  # an instance of the step's ``config_model``
    inputs: dict[str, Any]  # slot -> path, or list of paths
    runtime: RuntimeConfig
    redact_samples: bool = False


@dataclass(frozen=True)
class StepRunResult:
    """What a custom step returns. ``outputs`` maps each output port to files or folders inside ``job_dir``."""

    outputs: dict[str, Any] = field(default_factory=dict)
    metrics: dict[str, Any] = field(default_factory=dict)
    leaderboard_rows: list[dict[str, Any]] = field(default_factory=list)
    extra: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class StepDescriptor:
    """Single source of truth for a step's config model, ports, extras, and telemetry metadata."""

    name: str
    config_section: str
    config_model: type[BaseModel]
    extras: tuple[str, ...]
    inputs: tuple[PortSpec, ...]
    outputs: tuple[PortSpec, ...]
    supports_colab: bool = True
    content_column_attr: str | None = "content_column"
    cacheable: bool = True
    device_sensitive: bool = False
    supports_redaction: bool = False
    step_version: str = "1.0"
    # Only custom steps have these. ``check_fn`` looks for problems without writing, in `yamelias step --check`.
    run_fn: Callable[[StepRunContext], StepRunResult] | None = None
    check_fn: Callable[[StepRunContext], dict[str, Any] | None] | None = None


STEP_ORDER: tuple[str, ...] = (
    "preprocessing",
    "wordclouds",
    "topic_modeling",
    "classification",
    "llm",
    "deep_learning",
    "rag",
)

BUILTIN_STEPS: dict[str, StepDescriptor] = {
    "preprocessing": StepDescriptor(
        name="preprocessing",
        config_section="preprocessing",
        config_model=PreprocessingConfig,
        extras=("preprocessing",),
        inputs=(PortSpec("files", "file_list"),),
        outputs=(
            PortSpec("corpus", "dataset"),
            PortSpec("settings", "settings"),
            PortSpec("report", "html_report", required=False),
        ),
        content_column_attr=None,
        supports_redaction=True,
    ),
    "wordclouds": StepDescriptor(
        name="wordclouds",
        config_section="wordclouds",
        config_model=WordcloudConfig,
        extras=("preprocessing",),
        inputs=(PortSpec("data", "dataset"),),
        outputs=(
            PortSpec("images", "image_list"),
            PortSpec("settings", "settings"),
            PortSpec("report", "html_report", required=False),
        ),
        supports_colab=False,
        content_column_attr="text_column",
    ),
    "topic_modeling": StepDescriptor(
        name="topic_modeling",
        config_section="topic_modeling",
        config_model=TopicModelingConfig,
        extras=("topic",),
        inputs=(PortSpec("data", "dataset"),),
        outputs=(
            PortSpec("topics", "json"),
            PortSpec("settings", "settings"),
            PortSpec("report", "html_report"),
        ),
    ),
    "classification": StepDescriptor(
        name="classification",
        config_section="classification",
        config_model=ClassificationConfig,
        extras=("classification",),
        inputs=(
            PortSpec("data", "dataset"),
            PortSpec("cleaned_with", "settings", required=False),
        ),
        outputs=(
            PortSpec("models", "model_map"),
            PortSpec("best_model", "model", required=False),
            PortSpec("results", "table"),
            PortSpec("manifest", "manifest"),
            PortSpec("settings", "settings"),
            PortSpec("report", "html_report"),
        ),
        device_sensitive=True,
        supports_redaction=True,
    ),
    "llm": StepDescriptor(
        name="llm",
        config_section="llm",
        config_model=LLMConfig,
        extras=("llm",),
        inputs=(PortSpec("data", "dataset"),),
        outputs=(
            PortSpec("adapter", "model_dir", required=False),
            PortSpec("metrics", "table"),
            PortSpec("settings", "settings"),
            PortSpec("report", "html_report"),
        ),
        device_sensitive=True,
        supports_redaction=True,
    ),
    "deep_learning": StepDescriptor(
        name="deep_learning",
        config_section="deep_learning",
        config_model=DeepLearningConfig,
        extras=("dl",),
        inputs=(
            PortSpec("data", "dataset"),
            PortSpec("cleaned_with", "settings", required=False),
        ),
        outputs=(
            PortSpec("checkpoint", "model_dir", required=False),
            PortSpec("metrics", "table"),
            PortSpec("settings", "settings"),
            PortSpec("report", "html_report"),
        ),
        supports_colab=True,
        device_sensitive=True,
        supports_redaction=True,
    ),
    "rag": StepDescriptor(
        name="rag",
        config_section="rag",
        config_model=RAGConfig,
        extras=("rag",),
        inputs=(PortSpec("data", "dataset"),),
        outputs=(
            PortSpec("index", "index_dir", required=False),
            PortSpec("results", "table"),
            PortSpec("settings", "settings"),
            PortSpec("report", "html_report"),
        ),
        supports_redaction=True,
    ),
}


def register_step(
    spec: StepDescriptor,
    *,
    registry: MutableMapping[str, StepDescriptor] | None = None,
) -> StepDescriptor:
    """Register a custom step descriptor into ``registry`` (defaults to ``BUILTIN_STEPS``)."""
    target = BUILTIN_STEPS if registry is None else registry
    if not spec.name.strip():
        raise ConfigError(code="YAM-CFG-001", origin="registry", cause="Step name must be non-empty.")
    if spec.name in target:
        raise ConfigError(
            code="YAM-CFG-001",
            origin=f"registry.{spec.name}",
            cause=f"Step '{spec.name}' is already registered.",
        )
    target[spec.name] = spec
    return spec


def get_step(
    name: str,
    *,
    registry: MutableMapping[str, StepDescriptor] | None = None,
) -> StepDescriptor:
    target = BUILTIN_STEPS if registry is None else registry
    spec = target.get(name)
    if spec is None:
        raise ConfigError(
            code="YAM-CFG-001",
            origin="registry",
            cause=f"Unknown step '{name}'.",
            hint=f"Registered steps: {', '.join(sorted(target))}.",
        )
    return spec


def list_steps(
    *,
    registry: MutableMapping[str, StepDescriptor] | None = None,
) -> list[StepDescriptor]:
    target = BUILTIN_STEPS if registry is None else registry
    ordered = [target[name] for name in STEP_ORDER if name in target]
    extras = [spec for name, spec in target.items() if name not in STEP_ORDER]
    return [*ordered, *extras]


WORKFLOW_EXTRA_STEPS: dict[str, StepDescriptor] = {
    "merge_reports": StepDescriptor(
        name="merge_reports",
        config_section="merge_reports",
        config_model=MergeReportsConfig,
        extras=(),
        inputs=(PortSpec("reports", "html_report_list"),),
        outputs=(PortSpec("report", "html_report"),),
        supports_colab=False,
        content_column_attr=None,
    ),
}


def workflow_steps(
    *,
    registry: MutableMapping[str, StepDescriptor] | None = None,
    extra_steps: Mapping[str, StepDescriptor] | None = None,
) -> dict[str, StepDescriptor]:
    """Return all steps callable from ``jobs:`` workflows (pipeline stages + workflow utilities).

    ``extra_steps`` are the custom steps of one workflow. They only go in the returned copy.
    """
    base = BUILTIN_STEPS if registry is None else registry
    steps = {**WORKFLOW_EXTRA_STEPS, **base}
    for spec in (extra_steps or {}).values():
        register_step(spec, registry=steps)
    return steps
