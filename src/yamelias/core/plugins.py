"""Single-group entry-point plugin registry with strict pre-load allowlist."""

from __future__ import annotations

import importlib.metadata
import json
from collections.abc import Callable, Iterable
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

from pydantic import BaseModel
from pydantic_core import to_json

from yamelias.core.config import PluginsConfig
from yamelias.core.errors import PluginError, StepExecutionError, YameliasError
from yamelias.core.registry import (
    PortSpec,
    StepDescriptor,
    StepRunContext,
    StepRunResult,
    workflow_steps,
)

PLUGIN_ENTRY_POINT_GROUP = "yamelias.plugins"

# Only plugin kinds actually consumed by the runtime are accepted here.
VALID_PLUGIN_KINDS: frozenset[str] = frozenset({"preprocessor", "step"})

# Files that yamelias writes in the folder of a job, so a step cannot use them as outputs.
_RESERVED_FILES: frozenset[str] = frozenset(
    {
        "job_manifest.json",
        "job_request.json",
        "job_result.json",
        "leaderboard_rows.json",
        "settings.yml",
        "stdout.log",
        "stderr.log",
    }
)


@dataclass(frozen=True)
class PluginSpec:
    """Typed descriptor returned by every yamelias plugin entry point."""

    name: str
    kind: str
    factory: Callable[..., Any]
    version: str = "0.0.0"
    description: str = ""


def _entry_point_dist_name(ep: Any) -> str:
    dist = getattr(ep, "dist", None)
    return str(getattr(dist, "name", "") or "")


def _entry_point_dist_version(ep: Any) -> str:
    dist = getattr(ep, "dist", None)
    return str(getattr(dist, "version", "0.0.0") or "0.0.0")


def _matches_selector(ep_name: str, dist_name: str, selectors: Iterable[str]) -> bool:
    qualified = f"{dist_name}:{ep_name}" if dist_name else ep_name
    for sel in selectors:
        s = str(sel).strip()
        if s == ep_name or (dist_name and s == qualified):
            return True
    return False


class PluginRegistry:
    """Explicitly allow-listed plugin loader and typed lookup registry."""

    def __init__(self) -> None:
        self._plugins: dict[tuple[str, str], PluginSpec] = {}
        self._releases: dict[tuple[str, str], str] = {}

    def register(self, spec: PluginSpec) -> None:
        if spec.kind not in VALID_PLUGIN_KINDS:
            raise PluginError(
                code="YAM-PLG-002",
                origin=spec.name,
                cause=f"Invalid plugin kind '{spec.kind}'.",
                hint=f"Allowed kinds: {', '.join(sorted(VALID_PLUGIN_KINDS))}.",
            )
        if not callable(spec.factory):
            raise PluginError(
                code="YAM-PLG-002",
                origin=spec.name,
                cause=f"Plugin '{spec.name}' factory must be callable.",
            )
        key = (spec.kind, spec.name)
        if key in self._plugins:
            raise PluginError(
                code="YAM-PLG-003",
                origin=f"{spec.kind}:{spec.name}",
                cause=f"Duplicate plugin registration for '{spec.kind}:{spec.name}'.",
                hint="Disable one of the colliding plugins under plugins.disabled or qualify by distribution:name.",
            )
        self._plugins[key] = spec

    def get(self, kind: str, name: str) -> PluginSpec:
        spec = self._plugins.get((kind, name))
        if spec is None:
            raise PluginError(
                code="YAM-PLG-001",
                origin=f"{kind}:{name}",
                cause=f"Plugin '{name}' of kind '{kind}' is not loaded.",
                hint="Install the plugin package and add it under plugins.enabled in YAML.",
            )
        return spec

    def list_by_kind(self, kind: str) -> list[PluginSpec]:
        return [spec for (k, _), spec in sorted(self._plugins.items()) if k == kind]

    def active_versions(self) -> dict[str, str]:
        return {f"{spec.kind}:{spec.name}": spec.version for spec in self._plugins.values()}

    def fingerprint(self, spec: PluginSpec) -> str:
        """Identify the code of a loaded plugin: its own version and that of the package it was installed from."""
        release = self._releases.get((spec.kind, spec.name), "")
        return f"{spec.kind}:{spec.name}@{spec.version}" + (f"[{release}]" if release else "")

    @staticmethod
    def discover_available(entry_points: Iterable[Any] | None = None) -> list[dict[str, str]]:
        """List installed entry points WITHOUT calling ``.load()``."""
        eps = (
            list(entry_points)
            if entry_points is not None
            else list(importlib.metadata.entry_points(group=PLUGIN_ENTRY_POINT_GROUP))
        )
        return [
            {
                "name": str(ep.name),
                "distribution": _entry_point_dist_name(ep),
                "version": _entry_point_dist_version(ep),
            }
            for ep in eps
        ]

    def load_from_entry_points(
        self,
        config: PluginsConfig,
        *,
        entry_points: Iterable[Any] | None = None,
    ) -> list[PluginSpec]:
        """Load ONLY allow-listed entry points; never calls ``.load()`` on unapproved entries."""
        eps = (
            list(entry_points)
            if entry_points is not None
            else list(importlib.metadata.entry_points(group=PLUGIN_ENTRY_POINT_GROUP))
        )
        loaded: list[PluginSpec] = []
        loaded_ep_names: set[str] = set()

        for ep in eps:
            ep_name = str(ep.name)
            dist_name = _entry_point_dist_name(ep)
            ep_origin = f"{dist_name}:{ep_name}" if dist_name else ep_name

            # Security invariant: disabled overrides enabled; check allowlist BEFORE .load().
            if _matches_selector(ep_name, dist_name, config.disabled):
                continue
            if not _matches_selector(ep_name, dist_name, config.enabled):
                continue

            try:
                obj = ep.load()
                spec = obj() if callable(obj) and not isinstance(obj, PluginSpec) else obj
            except PluginError:
                raise
            except Exception as exc:
                raise PluginError(
                    code="YAM-PLG-004",
                    origin=ep_origin,
                    cause=f"Failed to load plugin '{ep_origin}': {exc}",
                    hint="Verify the plugin package dependencies and entry point definition.",
                ) from exc

            if not isinstance(spec, PluginSpec):
                raise PluginError(
                    code="YAM-PLG-002",
                    origin=ep_origin,
                    cause="Entry point did not return a PluginSpec instance.",
                    hint="Return a yamelias.core.plugins.PluginSpec from your plugin entry point.",
                )
            if spec.name != ep_name:
                raise PluginError(
                    code="YAM-PLG-002",
                    origin=ep_origin,
                    cause=f"Plugin self-reported name '{spec.name}' does not match entry point name '{ep_name}'.",
                )
            self.register(spec)
            self._releases[(spec.kind, spec.name)] = f"{dist_name}=={_entry_point_dist_version(ep)}"
            loaded.append(spec)
            loaded_ep_names.add(ep_name)
            if dist_name:
                loaded_ep_names.add(f"{dist_name}:{ep_name}")

        missing = [req for req in config.required if req not in loaded_ep_names]
        if missing:
            raise PluginError(
                code="YAM-PLG-001",
                origin="plugins.required",
                cause=f"Required plugin(s) not installed or not enabled: {missing}.",
                hint="Install the required plugin package(s) and allow-list them under plugins.enabled.",
            )

        return loaded


def _build_step(spec: PluginSpec, fingerprint: str, builtin: Iterable[str]) -> StepDescriptor:
    """Create and check the descriptor of one ``step`` plugin."""
    origin = f"step:{spec.name}"
    try:
        step = spec.factory()
    except YameliasError:
        raise
    except Exception as exc:
        raise PluginError(
            code="YAM-PLG-004", origin=origin, cause=f"The factory of step plugin '{spec.name}' failed: {exc}"
        ) from exc

    problem = ""
    if not isinstance(step, StepDescriptor):
        problem = f"Its factory must return a StepDescriptor, not {type(step).__name__}."
    elif step.name != spec.name:
        problem = f"Its descriptor is named '{step.name}', but the plugin is named '{spec.name}'."
    elif step.name in builtin:
        problem = "Its name belongs to a built-in step."
    elif not callable(step.run_fn):
        problem = "Its run_fn must be callable."
    elif step.check_fn is not None and not callable(step.check_fn):
        problem = "Its check_fn must be callable or None."
    elif not (isinstance(step.config_model, type) and issubclass(step.config_model, BaseModel)):
        problem = "Its config_model must be a pydantic.BaseModel subclass."
    elif not all(isinstance(port, PortSpec) for port in (*step.inputs, *step.outputs)):
        problem = "Its inputs and outputs must be tuples of PortSpec."
    if problem:
        raise PluginError(
            code="YAM-PLG-002",
            origin=origin,
            cause=f"Invalid step plugin '{spec.name}'. {problem}",
            hint="Fix the plugin package, or remove it from plugins.enabled.",
        )
    # The version is part of the cache key: results of another version of the plugin are never reused.
    return replace(step, step_version=f"{step.step_version}+{fingerprint}")


def load_step_plugins(
    config: PluginsConfig, *, entry_points: Iterable[Any] | None = None
) -> tuple[PluginRegistry, dict[str, StepDescriptor]]:
    """Load the allow-listed plugins, of any kind, and return them with the custom steps among them.

    The built-in steps are never changed, so the plugins of one workflow cannot reach another one.
    """
    registry = PluginRegistry()
    registry.load_from_entry_points(config, entry_points=entry_points)
    builtin = workflow_steps()
    steps = {
        spec.name: _build_step(spec, registry.fingerprint(spec), builtin) for spec in registry.list_by_kind("step")
    }
    return registry, steps


def _contract_error(step: str, cause: str) -> PluginError:
    return PluginError(code="YAM-PLG-005", origin=f"step:{step}", cause=f"Step plugin '{step}' {cause}")


def _output_paths(value: Any, port: str, step: str, job_dir: Path) -> Any:
    """Return ``value`` with absolute paths, after checking that every file is where the cache can keep it."""
    if isinstance(value, list | tuple):
        return [_output_paths(item, port, step, job_dir) for item in value]
    if isinstance(value, dict):
        return {str(name): _output_paths(item, port, step, job_dir) for name, item in value.items()}
    if not isinstance(value, str | Path):
        raise _contract_error(step, f"returned a {type(value).__name__} in output '{port}'. Outputs must be paths.")
    path = (job_dir / value).resolve()
    if path == job_dir or not path.is_relative_to(job_dir):
        raise _contract_error(step, f"returned output '{port}' at '{path}', which is not inside its job_dir.")
    if path.parent == job_dir and path.name.lower() in _RESERVED_FILES:
        raise _contract_error(step, f"returned '{path.name}' in output '{port}', a file name that yamelias uses.")
    if not path.exists():
        raise StepExecutionError(
            code="YAM-RUN-013", stage=step, origin=port, cause=f"Output '{port}' does not exist: {path}"
        )
    return str(path)


def _plain(value: Any) -> Any:
    """Convert numbers of libraries such as NumPy, and show anything else as text."""
    return value.item() if hasattr(value, "item") else str(value)


def _as_json(value: Any) -> Any:
    return json.loads(to_json(value, inf_nan_mode="null", fallback=_plain))


def run_step_plugin(
    step: StepDescriptor, ctx: StepRunContext, *, provided: dict[str, str] | None = None
) -> StepRunResult:
    """Run a custom step and return its result, checked and ready to be written as JSON.

    ``provided`` are files that the caller writes itself, used for declared outputs that the step does not return.
    """
    try:
        result = step.run_fn(ctx)  # type: ignore[misc]
    except YameliasError:
        raise
    except SystemExit as exc:
        raise _contract_error(step.name, f"called sys.exit({exc.code!r}) instead of returning a StepRunResult.") from exc
    except Exception as exc:
        raise _contract_error(step.name, f"failed: {type(exc).__name__}: {exc}") from exc
    if not isinstance(result, StepRunResult):
        raise _contract_error(step.name, f"must return a StepRunResult, not {type(result).__name__}.")
    unknown = sorted(set(result.outputs) - {port.name for port in step.outputs})
    if unknown:
        raise _contract_error(step.name, f"returned undeclared output(s): {', '.join(unknown)}.")
    if not all(isinstance(row, dict) for row in result.leaderboard_rows):
        raise _contract_error(step.name, "returned leaderboard_rows that are not dictionaries.")

    job_dir = ctx.job_dir.resolve()
    outputs: dict[str, Any] = {}
    for port in step.outputs:
        value = result.outputs.get(port.name)
        if value is not None and value != "":
            outputs[port.name] = _output_paths(value, port.name, step.name, job_dir)
        elif port.name in (provided or {}):
            outputs[port.name] = provided[port.name]  # type: ignore[index]
        elif port.required:
            raise StepExecutionError(
                code="YAM-RUN-013",
                stage=step.name,
                origin=ctx.job_id,
                cause=f"Step '{step.name}' did not produce required output '{port.name}'.",
            )
        else:
            outputs[port.name] = None
    return StepRunResult(
        outputs=outputs,
        metrics=_as_json(result.metrics),
        leaderboard_rows=[{"stage": step.name, **_as_json(row), "job_id": ctx.job_id} for row in result.leaderboard_rows],
        extra=_as_json(result.extra),
    )
