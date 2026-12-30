"""What every step command shares: settings from files and flags, JSON results and clear errors."""

from __future__ import annotations

import json
import logging
import sys
import time
import traceback
from collections.abc import Callable, Iterable
from contextlib import redirect_stdout
from dataclasses import dataclass
from pathlib import Path
from typing import Any, NoReturn

import click
import yaml
from pydantic import BaseModel
from pydantic_core import to_json

from yamelias.core.config import RuntimeConfig, expand_env_vars, read_config_file
from yamelias.core.errors import ConfigError, StepExecutionError, YameliasError
from yamelias.core.options import describe_options, validate_settings

SETTINGS_FILE = "settings.yml"


class StepCommand(click.Command):
    """A command whose wrong flags are reported like any other error, also as JSON."""

    def __init__(self, *args: Any, step: str, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        self.step = step

    def parse_args(self, ctx: click.Context, args: list[str]) -> list[str]:
        as_json = "--json" in args
        try:
            return super().parse_args(ctx, args)
        except click.UsageError as exc:
            hint = (
                f"Use {self.name} --help to list the flags. "
                f"To run this step of a pipeline: yamelias run PIPELINE.yml --only {self.step}"
            )
            error = ConfigError(code="YAM-CFG-012", cause=exc.format_message(), hint=hint)
        _fail(self.step, as_json, error)


def step_options(command: Callable[..., None]) -> Callable[..., None]:
    """Add the flags that every step command has."""
    for option in (
        click.option("--json", "as_json", is_flag=True, help="Print the result as JSON (messages go to stderr)."),
        click.option("--describe", is_flag=True, help="List every option of --set, with its type and default."),
        click.option("--check", is_flag=True, help="Look for problems without running the step or writing results."),
        click.option("--set", "options", multiple=True, metavar="OPTION=VALUE", help="Change one option. Repeatable."),
        click.option("--step-config", type=click.Path(), help=f"YAML with this step's section: a saved {SETTINGS_FILE} or a pipeline."),
        click.option("--output-dir", type=click.Path(), help="Folder for the results. Files with the same name are replaced."),
    ):  # fmt: skip
        command = option(command)
    return command


class _Warnings(logging.Handler):
    """Show the warnings of the step on stderr, and keep them for the JSON result."""

    def __init__(self) -> None:
        super().__init__(logging.WARNING)
        self.seen: dict[str, None] = {}  # in order, without repetitions

    def emit(self, record: logging.LogRecord) -> None:
        message = record.getMessage()
        if message not in self.seen:
            self.seen[message] = None
            click.echo(f"Warning: {message}", err=True)


def run_step(step: str, as_json: bool, work: Callable[[], dict[str, Any]]) -> None:
    """Run ``work`` and print its result. Exit code: 0 it worked, 1 it failed."""
    started = time.perf_counter()
    logger, warnings = logging.getLogger("yamelias"), _Warnings()
    logger.addHandler(warnings)
    try:
        with redirect_stdout(sys.stderr):  # standard output is only for the result
            result = work()
    except YameliasError as exc:
        _fail(step, as_json, exc, warnings.seen)
    except ModuleNotFoundError as exc:
        hint = 'Install the libraries of the steps: pip install -e ".[all]" -c requirements.txt'
        _fail(step, as_json, StepExecutionError(code="YAM-RUN-000", stage=step, cause=str(exc), hint=hint), warnings.seen)
    except Exception as exc:
        traceback.print_exc()
        cause = f"{type(exc).__name__}: {exc}"
        _fail(step, as_json, StepExecutionError(code="YAM-RUN-000", stage=step, cause=cause), warnings.seen)
    else:
        seconds = round(time.perf_counter() - started, 2)
        result = {"step": step, "status": "ok", "seconds": seconds, **result}
        if as_json and warnings.seen:
            result["warnings"] = list(warnings.seen)
        text = json_text(result) if as_json else _as_text(result)
        # Windows consoles and pipes may not support emojis: show their code instead of failing.
        encoding = sys.stdout.encoding or "utf-8"
        click.echo(text.encode(encoding, "backslashreplace").decode(encoding))
    finally:
        logger.removeHandler(warnings)


def _fail(step: str, as_json: bool, error: YameliasError, warnings: Iterable[str] = ()) -> NoReturn:
    if as_json:
        result = {"step": step, "status": "error", "error": error.to_dict()}
        click.echo(json.dumps(result | ({"warnings": list(warnings)} if warnings else {})))
    else:
        click.echo(str(error), err=True)
    sys.exit(1)


def json_text(result: Any) -> str:
    """Write one JSON document. JSON has no NaN, so it becomes null."""
    return json.dumps(json.loads(to_json(result, inf_nan_mode="null")))


def _as_text(result: dict[str, Any]) -> str:
    lines = []
    for key, value in result.items():
        if isinstance(value, dict):
            lines += [f"{key}:", *(f"  {name}: {item}" for name, item in value.items())]
        elif isinstance(value, list):
            lines += [f"{key}:", *(f"  {_as_row(item)}" for item in value)]
        else:
            lines.append(f"{key}: {value}")
    return "\n".join(lines)


def _as_row(item: Any) -> str:
    return "  ".join(f"{k}={v}" for k, v in item.items()) if isinstance(item, dict) else str(item)


def read_section(path: str, section: str, *, required: bool = True) -> dict[str, Any]:
    """Read one step's section from its settings file, or from a whole pipeline."""
    content = read_config_file(path).get(section)
    if content is None and not required:
        return {}
    if not isinstance(content, dict):
        raise ConfigError(
            code="YAM-CFG-001",
            origin=path,
            cause=f"The file has no '{section}' section.",
            hint=f"Put the options under '{section}:', as in a pipeline.",
        )
    return expand_env_vars(content, origin=section)


def parse_options(options: tuple[str, ...], *, fixed: set[str]) -> list[tuple[str, Any]]:
    """Split ``a.b=value``. Values are YAML: true, 3, [a, b], {old: new}, null or plain text.

    ``fixed`` names the options that cannot be changed: they have no effect here, or a flag decides them.
    """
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
                cause="Cannot read the option" + (f" '{path}'." if "=" in option else ": it has no '='."),
                hint="Write --set option=value, where the value is valid YAML.",
            )
        if any(f"{path.strip()}.".startswith(f"{name}.") for name in fixed):
            raise ConfigError(
                code="YAM-CFG-012",
                origin="--set",
                cause=f"'{path}' cannot be set for this command.",
                hint="Use --describe to list the options, and --input to choose the data.",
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


@dataclass(frozen=True)
class StepSettings[S: BaseModel]:
    """Settings of a step that also uses options of the ``runtime`` section."""

    step: str
    model: type[S]
    runtime: frozenset[str]  # the only options of the runtime section that change this step
    no_effect: frozenset[str] = frozenset()  # accepted in a pipeline, but they change nothing

    @property
    def _hidden(self) -> set[str]:
        others = set(RuntimeConfig.model_fields) - self.runtime
        return {"enabled", *self.no_effect, *(f"runtime.{name}" for name in others)}

    def describe(self) -> list[dict[str, Any]]:
        options = [*describe_options(self.model), *describe_options(RuntimeConfig, prefix="runtime.")]
        return [option for option in options if option["option"] not in self._hidden]

    def build(
        self, step_config: str | None, options: tuple[str, ...], *, starter: dict[str, Any] | None = None
    ) -> tuple[S, RuntimeConfig]:
        """Join the file and the options. ``starter`` fills the groups that neither of them mentions."""
        section = read_section(step_config, self.step) if step_config else {}
        runtime = read_section(step_config, "runtime", required=False) if step_config else {}
        section["enabled"] = True
        for path, value in parse_options(options, fixed=self._hidden):
            if path == "runtime":
                raise ConfigError(
                    code="YAM-CFG-012",
                    origin="--set",
                    cause="'runtime' must be set one option at a time.",
                    hint=f"Use --set runtime.OPTION=VALUE with: {', '.join(sorted(self.runtime))}. "
                    "For example: --set runtime.random_state=7",
                )
            in_runtime = path.startswith("runtime.")
            set_option(runtime if in_runtime else section, path.removeprefix("runtime."), value)
        for name, value in (starter or {}).items():
            if section.get(name) in (None, {}):
                section[name] = value
        return (
            validate_settings(self.model, section, origin=self.step),
            validate_settings(RuntimeConfig, runtime, origin="runtime"),
        )

    def save(self, folder: Path, settings: S, runtime: RuntimeConfig) -> Path:
        sections = {
            self.step: settings.model_dump(mode="json", by_alias=True),
            "runtime": runtime.model_dump(mode="json", include=set(self.runtime)),
        }
        return save_settings(folder, sections)


def require_input(input_file: str | None) -> str:
    if not input_file:
        raise ConfigError(code="YAM-CFG-012", origin="--input", cause="Missing --input.", hint="Add --input FILE.")
    return input_file


def check_output_dir(output_dir: str, step: str) -> Path:
    """Return the folder, which may not exist yet, or explain why ``step`` cannot use it."""
    folder = Path(output_dir)
    existing = next((path for path in (folder, *folder.parents) if path.exists()), folder)
    if existing.is_file():
        raise ConfigError(
            code="YAM-CFG-012",
            origin="--output-dir",
            cause=f"'{existing}' is a file, not a folder.",
            hint="Choose another folder.",
        )
    saved = folder / SETTINGS_FILE
    if saved.exists() and not set(read_config_file(str(saved))) <= {step, "runtime"}:
        raise ConfigError(
            code="YAM-CFG-012",
            origin="--output-dir",
            cause=f"'{saved}' is not from {step}, and it would be replaced.",
            hint="Use one folder for each step.",
        )
    return folder


def require_output_dir(output_dir: str | None, step: str) -> Path:
    if not output_dir:
        raise ConfigError(
            code="YAM-CFG-012",
            origin="--output-dir",
            cause="Missing --output-dir.",
            hint="Say where to write the results, or use --check to write nothing.",
        )
    folder = check_output_dir(output_dir, step)
    folder.mkdir(parents=True, exist_ok=True)
    return folder


def protect_inputs(inputs: Iterable[str], results: Iterable[Path]) -> None:
    """Refuse to replace an input with a result, or with a file inside a result folder."""
    resolved = [Path(file).resolve() for file in inputs]
    files = {path for file in resolved for path in (file, *file.parents)}
    for result in (path for path in results if path.resolve() in files):
        raise ConfigError(
            code="YAM-CFG-012",
            origin="--output-dir",
            cause=f"The result would replace the input '{result}'.",
            hint="Choose another folder.",
        )


def protect_run(folder: Path, results: Iterable[str]) -> None:
    """Refuse to write among results that were not made by this command, such as those of a pipeline run."""
    if (folder / SETTINGS_FILE).exists() or not any(any(folder.glob(name)) for name in results):
        return
    raise ConfigError(
        code="YAM-CFG-012",
        origin="--output-dir",
        cause=f"'{folder}' holds results that were not made by this command, such as a pipeline run.",
        hint="Choose another folder.",
    )


def describe_split(split: Any) -> list[dict[str, Any]]:
    """Count the training and test rows of each label in a ``SplitBundle``."""
    return [
        {"label": str(name), "train": int((split.y_train == i).sum()), "test": int((split.y_test == i).sum())}
        for i, name in enumerate(split.label_encoder.classes_)
    ]


def save_settings(folder: Path, sections: dict[str, dict[str, Any]]) -> Path:
    """Save the exact settings used: valid for --step-config, and as a pipeline."""
    path = folder / SETTINGS_FILE
    path.write_text(yaml.safe_dump(sections, sort_keys=False, allow_unicode=True), encoding="utf-8")
    return path
