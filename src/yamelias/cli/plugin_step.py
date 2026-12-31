"""``yamelias step``: run one custom step from an installed plugin, without a workflow YAML."""

from __future__ import annotations

import json
from dataclasses import asdict
from pathlib import Path
from typing import Any

import click

from yamelias.cli.step_command import (
    _fail,
    check_output_dir,
    parse_options,
    protect_run,
    read_section,
    require_output_dir,
    run_step,
    save_settings,
    set_option,
    step_options,
)
from yamelias.core.config import PluginsConfig, RuntimeConfig
from yamelias.core.errors import ConfigError, DataError, PluginError, YameliasError
from yamelias.core.options import describe_options, validate_settings
from yamelias.core.plugins import load_step_plugins, run_step_plugin
from yamelias.core.registry import (
    LIST_PORT_ITEM_KINDS,
    StepDescriptor,
    StepRunContext,
    workflow_steps,
)

RUNTIME_OPTIONS = frozenset({"random_state", "device", "n_jobs"})
# Options of the runtime section that only matter to pipelines and workflows.
_FIXED_OPTIONS = {f"runtime.{name}" for name in set(RuntimeConfig.model_fields) - RUNTIME_OPTIONS}


class PluginStepCommand(click.Command):
    """A command whose wrong flags are reported like any other error, also as JSON."""

    def parse_args(self, ctx: click.Context, args: list[str]) -> list[str]:
        as_json = "--json" in args
        try:
            return super().parse_args(ctx, args)
        except click.UsageError as exc:
            error = _flag_error("step", exc.format_message(), f"Use '{ctx.command_path} --help' to list the flags.")
        _fail("step", as_json, error)


def _flag_error(origin: str, cause: str, hint: str) -> ConfigError:
    return ConfigError(code="YAM-CFG-012", origin=origin, cause=cause, hint=hint)


@click.command("step", cls=PluginStepCommand)
@click.argument("step_name")
@click.option("--enable-plugin", "enabled", multiple=True, metavar="NAME", help="Allow one plugin to load: NAME or PACKAGE:NAME. Repeatable.")
@click.option("--disable-plugin", "disabled", multiple=True, metavar="NAME", help="Never load this plugin, even if it is enabled. Repeatable.")
@click.option("--input", "inputs", multiple=True, metavar="SLOT=PATH", help="File for one input of the step. Repeatable.")
@step_options
def plugin_step_cli(
    step_name: str,
    enabled: tuple[str, ...],
    disabled: tuple[str, ...],
    inputs: tuple[str, ...],
    output_dir: str | None,
    step_config: str | None,
    options: tuple[str, ...],
    check: bool,
    describe: bool,
    as_json: bool,
) -> None:
    """Run a custom step from an installed plugin. Works alone: no workflow YAML needed.

    No plugin is loaded unless --enable-plugin names it, because loading it runs its code.

    \b
    Examples:
      yamelias plugins list
      yamelias step text_stats --enable-plugin text_stats --describe
      yamelias step text_stats --enable-plugin acme:text_stats \\
        --input data=corpus.parquet --set column=content --output-dir stats
    """

    def work() -> dict[str, Any]:
        config = PluginsConfig(enabled=list(enabled), disabled=list(disabled))
        spec, plugins = _load_step(step_name, config)
        if describe:
            return _describe(spec, plugins)
        settings, runtime = _build_settings(spec, step_config, options)
        files = _read_inputs(spec, inputs)
        if output_dir:
            _protect_folder(check_output_dir(output_dir, step_name), files)
        if check:
            ctx = StepRunContext(step_name, Path(output_dir or ".").resolve(), settings, files, runtime)
            return {"plugins": plugins, "inputs": files, "check": _check(spec, ctx)}
        folder = require_output_dir(output_dir, step_name).resolve()
        return _run(spec, StepRunContext(step_name, folder, settings, files, runtime), plugins)

    run_step(step_name, as_json, work)


def _load_step(name: str, config: PluginsConfig) -> tuple[StepDescriptor, dict[str, str]]:
    if name in workflow_steps():
        raise _flag_error(
            "STEP_NAME", f"'{name}' is a built-in step, not a plugin.", "Built-in steps have their own commands, such as yamelias-classify."
        )
    registry, steps = load_step_plugins(config)
    if name not in steps:
        raise PluginError(
            code="YAM-PLG-001",
            origin=f"step:{name}",
            cause=f"Step plugin '{name}' is not enabled or not installed.",
            hint=f"If you trust it, add --enable-plugin {name}. To list the installed plugins: yamelias plugins list",
        )
    return steps[name], registry.active_versions()


def _describe(spec: StepDescriptor, plugins: dict[str, str]) -> dict[str, Any]:
    runtime = [o for o in describe_options(RuntimeConfig, prefix="runtime.") if o["option"] not in _FIXED_OPTIONS]
    return {
        "plugins": plugins,
        "inputs": [asdict(port) for port in spec.inputs],
        "outputs": [asdict(port) for port in spec.outputs],
        "options": [*describe_options(spec.config_model), *runtime],
    }


def _build_settings(spec: StepDescriptor, step_config: str | None, options: tuple[str, ...]) -> tuple[Any, RuntimeConfig]:
    """Join the settings file and the options, and check them with the model of the plugin."""
    section = read_section(step_config, spec.name) if step_config else {}
    runtime = read_section(step_config, "runtime", required=False) if step_config else {}
    for path, value in parse_options(options, fixed=_FIXED_OPTIONS):
        in_runtime = path.startswith("runtime.")
        set_option(runtime if in_runtime else section, path.removeprefix("runtime."), value)
    return (
        validate_settings(spec.config_model, section, origin=spec.name),
        validate_settings(RuntimeConfig, runtime, origin="runtime"),
    )


def _read_inputs(spec: StepDescriptor, inputs: tuple[str, ...]) -> dict[str, Any]:
    """Return the absolute path of each ``slot=path``, or a list of them when the slot takes several files."""
    ports = {port.name: port for port in spec.inputs}
    hint = f"Write --input SLOT=PATH. Inputs of this step: {', '.join(ports) or 'none'}."
    files: dict[str, Any] = {}
    for item in inputs:
        slot, _, path = item.partition("=")
        if slot not in ports or not path:
            raise _flag_error("--input", f"Cannot use '{item}'.", hint)
        if not Path(path).exists():
            raise DataError(code="YAM-CFG-006", origin=f"--input {slot}", cause=f"Input file not found: {path}")
        full = str(Path(path).resolve())
        if ports[slot].kind in LIST_PORT_ITEM_KINDS:
            files.setdefault(slot, []).append(full)
        elif slot in files:
            raise _flag_error("--input", f"Input '{slot}' takes a single file.", hint)
        else:
            files[slot] = full
    missing = [port.name for port in spec.inputs if port.required and port.name not in files]
    if missing:
        raise _flag_error("--input", f"Missing input(s): {', '.join(missing)}.", hint)
    return files


def _protect_folder(folder: Path, files: dict[str, Any]) -> None:
    """Refuse a folder with other results or with an input: nobody knows which files the plugin will write."""
    protect_run(folder, ("manifest.json", "job_manifest.json"))
    target = folder.resolve()
    for file in (Path(f) for value in files.values() for f in (value if isinstance(value, list) else [value])):
        if file.is_relative_to(target):
            raise _flag_error(
                "--output-dir", f"The input '{file}' is inside the output folder, where the step could replace it.", "Choose another folder."
            )


def _check(spec: StepDescriptor, ctx: StepRunContext) -> Any:
    if spec.check_fn is None:
        return None
    try:
        return spec.check_fn(ctx)
    except YameliasError:
        raise
    except SystemExit as exc:
        raise PluginError(
            code="YAM-PLG-005",
            origin=f"step:{spec.name}",
            cause=f"The check of step plugin '{spec.name}' called sys.exit({exc.code!r}).",
        ) from exc
    except Exception as exc:
        raise PluginError(
            code="YAM-PLG-005",
            origin=f"step:{spec.name}",
            cause=f"The check of step plugin '{spec.name}' failed: {type(exc).__name__}: {exc}",
        ) from exc


def _run(spec: StepDescriptor, ctx: StepRunContext, plugins: dict[str, str]) -> dict[str, Any]:
    from yamelias.cli.workflow_worker import write_job_manifest

    folder = ctx.job_dir
    provided = {"settings": str(folder / "settings.yml"), "manifest": str(folder / "job_manifest.json")}
    result = run_step_plugin(spec, ctx, provided=provided)
    settings = save_settings(
        folder,
        {
            spec.name: ctx.config.model_dump(mode="json", by_alias=True),
            "runtime": ctx.runtime.model_dump(mode="json", include=set(RUNTIME_OPTIONS)),
        },
    )
    extra = {"plugins": plugins, "inputs": ctx.inputs, "metrics": result.metrics}
    if result.extra:
        extra["extra"] = result.extra
    manifest = write_job_manifest(
        folder, job_id=ctx.job_id, step=spec.name, run_id=None, attempt=1, outputs=result.outputs, extra=extra
    )
    files = {"settings": str(settings), "manifest": str(manifest)}
    if result.leaderboard_rows:
        rows = folder / "leaderboard_rows.json"
        rows.write_text(json.dumps(result.leaderboard_rows, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        files["leaderboard_rows"] = str(rows)
    return {"plugins": plugins, "outputs": result.outputs, "metrics": result.metrics, "files": files}
