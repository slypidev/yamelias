"""Single-group entry-point plugin registry with strict pre-load allowlist."""

from __future__ import annotations

import importlib.metadata
from collections.abc import Callable, Iterable
from dataclasses import dataclass
from typing import Any

from yamelias.core.config import PluginsConfig
from yamelias.core.errors import PluginError

PLUGIN_ENTRY_POINT_GROUP = "yamelias.plugins"

VALID_PLUGIN_KINDS: frozenset[str] = frozenset(
    {"step", "preprocessor", "vectorizer", "model", "searcher", "splitter", "storage"}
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
