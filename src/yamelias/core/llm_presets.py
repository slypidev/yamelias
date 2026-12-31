"""Versioned presets of the ``llm`` step: named groups of ordinary settings, with nothing hidden.

A preset only fills the settings that the user did not write. A published version never changes: to improve
a preset, add a new version after the old one. Settings that name the old version keep getting its values.
"""

from __future__ import annotations

from collections.abc import Iterator
from dataclasses import dataclass, field
from typing import Any

from pydantic import BaseModel


@dataclass(frozen=True)
class LLMPreset:
    name: str
    version: str
    description: str
    settings: dict[str, Any]
    # Only used when LoRA trains: they make no sense, or are harmful, for the other methods.
    lora_settings: dict[str, Any] = field(default_factory=dict)


# Within a name, the last version is the one used when the settings do not ask for another.
LLM_PRESETS: tuple[LLMPreset, ...] = (
    LLMPreset(
        "starter",
        "2026-12",
        "A quick first run, to see that everything works.",
        {"elements": 500, "epochs": 1.0, "max_length": 128, "batch_size": 8},
        {"learning_rate": 2e-4, "lora": {"r": 8, "alpha": 16}},
    ),
    LLMPreset(
        "balanced",
        "2026-12",
        "Good quality in a reasonable time, on one ordinary GPU.",
        {"epochs": 3.0, "max_length": 256, "batch_size": 8, "lr_scheduler": "cosine"},
        {"learning_rate": 2e-4, "lora": {"r": 16, "alpha": 32}},
    ),
    LLMPreset(
        "low_vram",
        "2026-12",
        "The least GPU memory, in exchange for time.",
        {
            "max_length": 256,
            "batch_size": 1,
            "eval_batch_size": 2,
            "gradient_accumulation_steps": 8,
            "gradient_checkpointing": True,
        },
        {"learning_rate": 2e-4, "lora": {"r": 8, "alpha": 16}},
    ),
    LLMPreset(
        "max_quality",
        "2026-12",
        "More data, epochs and capacity, stopping when it no longer improves.",
        {
            "elements": 20000,
            "epochs": 8.0,
            "max_length": 512,
            "lr_scheduler": "cosine",
            "early_stopping": {"enabled": True, "patience": 2},
        },
        {"learning_rate": 1e-4, "lora": {"r": 32, "alpha": 16}, "update": {"lora_variant": "rslora"}},
    ),
    LLMPreset(
        "long_text",
        "2026-12",
        "Long documents. The base model must accept 2048 tokens: many encoders stop at 512.",
        {
            "max_length": 2048,
            "batch_size": 1,
            "eval_batch_size": 2,
            "gradient_accumulation_steps": 8,
            "gradient_checkpointing": True,
        },
        {"learning_rate": 2e-4, "lora": {"r": 16, "alpha": 32}},
    ),
)


def find_preset(name: Any, version: Any = None) -> LLMPreset | None:
    """Return one version of a preset, the last one by default, or None when there is no such preset."""
    found = [preset for preset in LLM_PRESETS if preset.name == name and version in (None, preset.version)]
    return found[-1] if found else None


def _written(value: Any) -> Any:
    """Return what the user wrote in a group of settings, also when it is already a settings object."""
    if isinstance(value, BaseModel):
        return {name: getattr(value, name) for name in value.model_fields_set}
    return value


def _trains_lora(data: dict[str, Any]) -> bool:
    update, lora = _written(data.get("update")), _written(data.get("lora"))
    if isinstance(update, dict) and "method" in update:
        return bool(update["method"] == "lora")
    return not (isinstance(lora, dict) and lora.get("enabled") is False)


def _merge(values: dict[str, Any], written: dict[str, Any]) -> dict[str, Any]:
    """Join both, also inside groups. What the user wrote always wins."""
    merged = {**values, **written}
    for name, value in values.items():
        mine = _written(written.get(name))
        if isinstance(value, dict) and isinstance(mine, dict):
            merged[name] = _merge(value, mine)
    return merged


def preset_values(preset: LLMPreset, data: dict[str, Any]) -> dict[str, Any]:
    """Return the settings of ``preset`` that apply to the training that ``data`` asks for."""
    return _merge(preset.settings, preset.lora_settings) if _trains_lora(data) else dict(preset.settings)


def _flat(values: dict[str, Any], prefix: str = "") -> Iterator[tuple[str, Any]]:
    for name, value in values.items():
        if isinstance(value, dict):
            yield from _flat(value, f"{prefix}{name}.")
        else:
            yield f"{prefix}{name}", value


def expand_preset(data: Any) -> Any:
    """Fill ``data`` with the values of its preset. The user's own values, and wrong ones, stay as they are."""
    if not isinstance(data, dict):
        return data
    name, version = data.get("preset"), data.get("preset_version")
    if name is None:
        if version is not None:
            raise ValueError("preset_version needs a preset.")
        return data
    latest = find_preset(name)
    if latest is None:
        return data  # the type of the option explains which presets there are
    preset = find_preset(name, version)
    if preset is None:
        # Settings saved by another release hold every value, so they need nothing from the preset.
        values = preset_values(latest, data)
        if set(dict(_flat(values))) <= set(dict(_flat(_merge({}, {k: _written(v) for k, v in data.items()})))):
            return data
        known = ", ".join(item.version for item in LLM_PRESETS if item.name == name)
        raise ValueError(f"This release has no such version of preset '{name}'. It has: {known}.")
    return {**_merge(preset_values(preset, data), data), "preset_version": preset.version}


def changed_values(name: str, version: str | None, settings: dict[str, Any]) -> list[str]:
    """List the options of a preset for which the full ``settings`` hold another value."""
    preset = find_preset(name, version)
    if preset is None:
        return []
    used = dict(_flat(settings))
    return [path for path, value in _flat(preset_values(preset, settings)) if used.get(path) != value]
