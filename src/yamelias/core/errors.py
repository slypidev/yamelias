"""Structured error hierarchy for yamelias."""

from __future__ import annotations

from typing import Any


class YameliasError(Exception):
    """Base structured exception carrying code, stage, origin, cause, and hint."""

    stage: str = "core"

    def __init__(
        self,
        code: str,
        cause: str,
        *,
        origin: str | None = None,
        hint: str | None = None,
        stage: str | None = None,
    ) -> None:
        self.code = code
        self.cause = cause
        self.origin = origin
        self.hint = hint
        if stage is not None:
            self.stage = stage
        super().__init__(self._format_message())

    def _format_message(self) -> str:
        parts = [f"[{self.code}] ({self.stage})"]
        if self.origin:
            parts.append(f"at '{self.origin}':")
        parts.append(self.cause)
        if self.hint:
            parts.append(f"Hint: {self.hint}")
        return " ".join(parts)

    def to_dict(self) -> dict[str, Any]:
        return {
            "code": self.code,
            "stage": self.stage,
            "origin": self.origin,
            "cause": self.cause,
            "hint": self.hint,
        }


class ConfigError(YameliasError):
    """Configuration syntax, schema, or semantic validation error (YAM-CFG-*)."""

    stage = "config"


class StorageError(YameliasError):
    """Storage backend connection, schema, or identifier error (YAM-STO-*)."""

    stage = "storage"


class DataError(YameliasError):
    """Dataset integrity, label mapping, or column error (YAM-DAT-*)."""

    stage = "data"


class PluginError(YameliasError):
    """Plugin discovery, allowlist, or loading error (YAM-PLG-*)."""

    stage = "plugin"


class StepExecutionError(YameliasError):
    """Runtime step execution error (YAM-RUN-*)."""

    stage = "execution"
