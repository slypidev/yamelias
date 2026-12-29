"""Clear error messages for settings, shared by the YAML and the step commands."""

from __future__ import annotations

from collections.abc import Sequence
from difflib import get_close_matches
from typing import Any, get_args

from pydantic import BaseModel, ValidationError

from yamelias.core.errors import ConfigError


def nested_settings(annotation: Any) -> type[BaseModel] | None:
    """Find the settings class inside a type such as ``list[DatasetEntryConfig] | None``."""
    if isinstance(annotation, type) and issubclass(annotation, BaseModel):
        return annotation
    return next(filter(None, map(nested_settings, get_args(annotation))), None)


def option_names(settings: type[BaseModel]) -> list[str]:
    return [field.alias or name for name, field in settings.model_fields.items()]


def _settings_at(settings: type[BaseModel], location: Sequence[int | str]) -> type[BaseModel]:
    """Follow an error location; list positions and free names (such as model IDs) stay in place."""
    for part in location:
        field = settings.model_fields.get(str(part))
        settings = (nested_settings(field.annotation) if field else None) or settings
    return settings


def _unknown_option_hint(settings: type[BaseModel], location: Sequence[int | str]) -> str:
    valid = option_names(_settings_at(settings, location[:-1]))
    close = get_close_matches(str(location[-1]), valid, n=1, cutoff=0.75)
    return f"Did you mean '{close[0]}'?" if close else f"Valid options: {', '.join(sorted(valid))}."


def settings_error(settings: type[BaseModel], exc: ValidationError) -> ConfigError:
    """Describe every problem in ``exc`` without showing any value, which could be a secret."""
    problems: list[tuple[str, str, str]] = []
    for error in exc.errors(include_input=False, include_url=False):
        location = error["loc"]
        origin = ".".join(map(str, location)) or "root"
        if error["type"] == "extra_forbidden":
            problems.append((origin, "Unknown option.", _unknown_option_hint(settings, location)))
        else:
            problems.append((origin, error["msg"].removeprefix("Value error, "), ""))
    (origin, cause, hint), *others = problems
    also = "".join(f"\n  also at '{where}': {what} {tip}".rstrip() for where, what, tip in others)
    return ConfigError(code="YAM-CFG-001", origin=origin, cause=cause, hint=(hint + also).strip() or None)
