"""Composable registry of atomic preprocessing transforms and plugin hooks."""

from __future__ import annotations

from collections.abc import Callable, Iterable
from dataclasses import dataclass
from typing import Any

from yamelias.core.config import DatasetCleaningConfig, DatasetEntryConfig
from yamelias.core.errors import ConfigError, PluginError
from yamelias.core.language import lowercase, straighten_apostrophes
from yamelias.core.plugins import PluginRegistry
from yamelias.preprocessing import transforms as tx

TransformFn = Callable[[str, "TransformContext"], str]


@dataclass(frozen=True)
class TransformContext:
    config: DatasetCleaningConfig
    extra_stopwords: tuple[str, ...] = ()
    base_stopwords: Iterable[str] | None = None
    detect_language: bool = True


def _t_strip_urls(text: str, ctx: TransformContext) -> str:
    return tx.strip_urls_and_emails(text)


def _t_strip_social(text: str, ctx: TransformContext) -> str:
    return tx.strip_mentions(tx.strip_hashtags(text, language=ctx.config.language))


def _t_replace_newlines_tabs(text: str, ctx: TransformContext) -> str:
    return tx.replace_newlines_and_tabs(text, clean_n=ctx.config.clean_n, clean_t=ctx.config.clean_t)


def _t_filter_language(text: str, ctx: TransformContext) -> str:
    if not ctx.detect_language or not tx.filters_language(ctx.config):
        return text
    return text if tx.is_in_language(text, ctx.config) else ""


def _t_normalize_apostrophes(text: str, ctx: TransformContext) -> str:
    return straighten_apostrophes(text)


def _t_normalize_chars(text: str, ctx: TransformContext) -> str:
    return tx.normalize_characters(text, preserve_emojis=ctx.config.preserve_emojis, language=ctx.config.language)


def _t_lowercase(text: str, ctx: TransformContext) -> str:
    return lowercase(text, ctx.config.language)


def _t_fix_contractions(text: str, ctx: TransformContext) -> str:
    return tx.fix_contractions_text(text, ctx.config)


def _t_remove_stopwords(text: str, ctx: TransformContext) -> str:
    return tx.remove_words(text, tx.stopwords_to_remove(ctx.config, ctx.extra_stopwords, base=ctx.base_stopwords), ctx.config.language)


def _t_collapse_whitespace(text: str, ctx: TransformContext) -> str:
    return tx.collapse_whitespace(text)


BUILTIN_TRANSFORMS: dict[str, TransformFn] = {
    "strip_urls_and_emails": _t_strip_urls,
    "strip_hashtags_mentions": _t_strip_social,
    "replace_newlines_and_tabs": _t_replace_newlines_tabs,
    "filter_language": _t_filter_language,
    "filter_english_language": _t_filter_language,  # old name
    "normalize_apostrophes": _t_normalize_apostrophes,
    "normalize_characters": _t_normalize_chars,
    "lowercase": _t_lowercase,
    "fix_contractions": _t_fix_contractions,
    "remove_stopwords": _t_remove_stopwords,
    "collapse_whitespace": _t_collapse_whitespace,
}


def list_builtin_transforms() -> list[str]:
    """Return sorted names of all built-in atomic preprocessing transforms."""
    return sorted(BUILTIN_TRANSFORMS.keys())


def cleaning_metadata(dataset: DatasetEntryConfig) -> dict[str, Any]:
    """Describe how a dataset was cleaned, so that ``yamelias predict`` can repeat it."""
    metadata: dict[str, Any] = {"cleaning_config": dataset.config.model_dump(mode="json")}
    if dataset.variables.stopwords:
        metadata["extra_stopwords"] = list(dataset.variables.stopwords)
    builtins = set(list_builtin_transforms())
    if plugins := [name for name in dataset.config.transforms or [] if name not in builtins]:
        metadata["preprocessor_plugins"] = plugins
    return metadata


def resolve_transform(
    name: str,
    *,
    plugin_registry: PluginRegistry | None = None,
) -> TransformFn:
    """Resolve a transform by name from built-ins first, then enabled preprocessor plugins."""
    if name in BUILTIN_TRANSFORMS:
        return BUILTIN_TRANSFORMS[name]

    if plugin_registry is not None:
        plugin_specs = {spec.name: spec for spec in plugin_registry.list_by_kind("preprocessor")}
        if name in plugin_specs:
            fn = plugin_specs[name].factory

            def _wrapped_plugin(text: str, _ctx: TransformContext, _fn=fn, _name=name) -> str:
                try:
                    res = _fn(text)
                except Exception as exc:
                    raise PluginError(
                        code="YAM-PLG-005",
                        origin=f"preprocessor:{_name}",
                        cause=f"Preprocessor plugin '{_name}' raised an error: {exc}",
                    ) from exc
                return "" if res is None else str(res)

            return _wrapped_plugin

    available = list_builtin_transforms()
    if plugin_registry is not None:
        available.extend(spec.name for spec in plugin_registry.list_by_kind("preprocessor"))
    raise ConfigError(
        code="YAM-CFG-010",
        origin=f"preprocessing.config.transforms.{name}",
        cause=f"Unknown preprocessing transform '{name}'.",
        hint=f"Available transforms: {', '.join(sorted(set(available)))}.",
    )


def validate_transform_sequence(
    transform_names: list[str],
    *,
    plugin_registry: PluginRegistry | None = None,
) -> list[TransformFn]:
    """Resolve and validate all transform names up front before iterating rows."""
    return [resolve_transform(name, plugin_registry=plugin_registry) for name in transform_names]


def apply_transform_sequence(
    text: str,
    transform_names: list[str],
    ctx: TransformContext,
    *,
    plugin_registry: PluginRegistry | None = None,
) -> str:
    """Execute an ordered sequence of registered/plugin transforms, short-circuiting on empty."""
    resolved = validate_transform_sequence(transform_names, plugin_registry=plugin_registry)
    value = text
    for fn in resolved:
        value = fn(value, ctx)
        if not value:
            return ""
    return value
