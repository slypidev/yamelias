"""Clear error messages for settings, shared by the YAML and the step commands."""

from __future__ import annotations

import re
from collections.abc import Collection, Sequence
from difflib import get_close_matches
from types import NoneType, UnionType
from typing import Any, Literal, Union, get_args, get_origin

from pydantic import BaseModel, ValidationError
from pydantic_core import to_jsonable_python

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


def _is_choice(annotation: Any) -> bool:
    return get_origin(annotation) in (Union, UnionType)


def _wrong_choice(settings: type[BaseModel], location: Sequence[int | str]) -> tuple[Sequence[int | str], str] | None:
    """Pydantic reports every type that an option could have had. Return the option and all of them at once."""
    for end in range(1, len(location)):
        field = _settings_at(settings, location[: end - 1]).model_fields.get(str(location[end - 1]))
        if field and _is_choice(field.annotation) and not nested_settings(field.annotation):
            return location[:end], _type_name(field.annotation)
    return None


def _type_name(annotation: Any) -> str:
    if get_origin(annotation) is Literal:
        return " | ".join(map(str, get_args(annotation)))
    if _is_choice(annotation):
        return " | ".join("None" if part is NoneType else _type_name(part) for part in get_args(annotation))
    if isinstance(annotation, type) and not get_args(annotation):
        return annotation.__name__
    return re.sub(r"\b(?:typing|yamelias(?:\.\w+)*)\.(?=\w)", "", str(annotation))


def describe_options(
    settings: type[BaseModel], *, skip: Collection[str] = (), prefix: str = ""
) -> list[dict[str, Any]]:
    """List every option with its full name, type and default value.

    ``models.<name>.class`` belongs to a group with a free name, and ``queries[].question`` to a list.
    """
    options: list[dict[str, Any]] = []
    for name, field in settings.model_fields.items():
        path = f"{prefix}{field.alias or name}"
        if name in skip:
            continue
        nested = nested_settings(field.annotation)
        if nested is not field.annotation:
            default = "(required)" if field.is_required() else field.get_default(call_default_factory=True)
            default = to_jsonable_python(default, by_alias=True)
            options.append({"option": path, "type": _type_name(field.annotation), "default": default})
        if nested:
            inside = {dict: ".<name>", list: "[]"}.get(get_origin(field.annotation), "")
            options += describe_options(nested, prefix=f"{path}{inside}.")
    return options


def validate_settings[S: BaseModel](settings: type[S], data: Any, *, origin: str = "") -> S:
    """Build ``settings`` from ``data``, or explain every problem. ``origin`` is the section's name."""
    try:
        return settings.model_validate(data)
    except ValidationError as exc:
        error = settings_error(settings, exc, origin)
    raise error  # outside the except block: the original error could show a secret value


def settings_error(settings: type[BaseModel], exc: ValidationError, prefix: str = "") -> ConfigError:
    """Describe every problem in ``exc`` without showing any value, which could be a secret."""
    problems: list[tuple[str, str, str]] = []
    for error in exc.errors(include_input=False, include_url=False):
        location, choice = _wrong_choice(settings, error["loc"]) or (error["loc"], "")
        origin = ".".join(map(str, filter(None, [prefix, *map(str, location)]))) or "root"
        if error["type"] == "extra_forbidden":
            problems.append((origin, "Unknown option.", _unknown_option_hint(settings, location)))
        elif choice:
            if not any(where == origin for where, *_ in problems):
                problems.append((origin, f"This value is not valid. It can be: {choice}.", ""))
        else:
            problems.append((origin, error["msg"].removeprefix("Value error, "), ""))
    (origin, cause, hint), *others = problems
    also = "".join(f"\n  also at '{where}': {what} {tip}".rstrip() for where, what, tip in others)
    return ConfigError(code="YAM-CFG-001", origin=origin, cause=cause, hint=(hint + also).strip() or None)
