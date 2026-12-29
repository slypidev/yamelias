"""What every step command shares: settings from files and flags, JSON results and clear errors."""

from __future__ import annotations

import json
import sys
import time
import traceback
from collections.abc import Callable
from contextlib import redirect_stdout
from pathlib import Path
from typing import Any

import click
import yaml
from pydantic import BaseModel

from yamelias.core.config import expand_env_vars, read_config_file
from yamelias.core.errors import ConfigError, YameliasError

SETTINGS_FILE = "settings.yml"


def step_options(command: Callable[..., None]) -> Callable[..., None]:
    """Add the flags that every step command has."""
    for option in (
        click.option("--json", "as_json", is_flag=True, help="Print the result as JSON (messages go to stderr)."),
        click.option("--describe", is_flag=True, help="List every option of --set, with its type and default."),
        click.option("--check", is_flag=True, help="Look for problems without running or writing anything."),
        click.option("--set", "options", multiple=True, metavar="OPTION=VALUE", help="Change one option. Repeatable."),
        click.option("--step-config", type=click.Path(), help=f"YAML with this step's section: a saved {SETTINGS_FILE} or a pipeline."),
        click.option("--output-dir", type=click.Path(), help="Folder for the results. An earlier result there is replaced."),
    ):  # fmt: skip
        command = option(command)
    return command


def run_step(step: str, as_json: bool, work: Callable[[], dict[str, Any]]) -> None:
    """Run ``work`` and print its result. Exit code: 0 it worked, 1 it failed."""
    started = time.perf_counter()
    try:
        with redirect_stdout(sys.stderr):  # standard output is only for the result
            result = work()
    except YameliasError as exc:
        _fail(step, as_json, exc.to_dict(), str(exc))
    except Exception as exc:
        traceback.print_exc()
        message = f"{type(exc).__name__}: {exc}"
        _fail(step, as_json, {"code": "YAM-RUN-000", "stage": step, "cause": message}, message)
    else:
        seconds = round(time.perf_counter() - started, 2)
        result = {"step": step, "status": "ok", "seconds": seconds, **result}
        click.echo(json.dumps(result) if as_json else _as_text(result))


def _fail(step: str, as_json: bool, error: dict[str, Any], message: str) -> None:
    if as_json:
        click.echo(json.dumps({"step": step, "status": "error", "error": error}))
    else:
        click.echo(message, err=True)
    sys.exit(1)


def _as_text(result: dict[str, Any]) -> str:
    lines = []
    for key, value in result.items():
        if isinstance(value, dict):
            lines += [f"{key}:", *(f"  {name}: {item}" for name, item in value.items())]
        elif isinstance(value, list):
            lines += [f"{key}:", *("  " + "  ".join(f"{k}={v}" for k, v in item.items()) for item in value)]
        else:
            lines.append(f"{key}: {value}")
    return "\n".join(lines)


def read_section(path: str, section: str) -> dict[str, Any]:
    """Read one step's section from its settings file, or from a whole pipeline."""
    content = read_config_file(path).get(section)
    if not isinstance(content, dict):
        raise ConfigError(
            code="YAM-CFG-001",
            origin=path,
            cause=f"The file has no '{section}' section.",
            hint=f"Put the options under '{section}:', as in a pipeline.",
        )
    return expand_env_vars(content, origin=section)


def parse_options(options: tuple[str, ...]) -> list[tuple[str, Any]]:
    """Split ``a.b=value``. Values are YAML: true, 3, [a, b], {old: new}, null or plain text."""
    parsed = []
    for option in options:
        path, equals, value = option.partition("=")
        try:
            parsed.append((path.strip(), yaml.safe_load(value)))
        except yaml.YAMLError:
            equals = ""
        if not equals or not path.strip():
            raise ConfigError(
                code="YAM-CFG-012",
                origin="--set",
                cause=f"Cannot read '{option}'.",
                hint="Write --set option=value, where the value is valid YAML.",
            )
    return parsed


def set_option(settings: dict[str, Any], path: str, value: Any) -> None:
    *parents, last = path.split(".")
    for depth, name in enumerate(parents, 1):
        settings = settings.setdefault(name, {})
        if not isinstance(settings, dict):
            raise ConfigError(
                code="YAM-CFG-012",
                origin="--set",
                cause=f"'{'.'.join(parents[:depth])}' holds a value, so '{path}' cannot be set.",
                hint="Use --describe to list the options.",
            )
    settings[last] = value


def require_output_dir(output_dir: str | None) -> Path:
    if not output_dir:
        raise ConfigError(
            code="YAM-CFG-012",
            origin="--output-dir",
            cause="Missing --output-dir.",
            hint="Say where to write the results, or use --check to write nothing.",
        )
    folder = Path(output_dir)
    folder.mkdir(parents=True, exist_ok=True)
    return folder


def save_settings(folder: Path, section: str, settings: BaseModel) -> Path:
    """Save the exact settings used: valid for --step-config, and as a pipeline."""
    path = folder / SETTINGS_FILE
    content = {section: settings.model_dump(mode="json", by_alias=True)}
    path.write_text(yaml.safe_dump(content, sort_keys=False, allow_unicode=True), encoding="utf-8")
    return path
