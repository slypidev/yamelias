"""Unified CLI for yamelias."""

from __future__ import annotations

import sys
from collections.abc import Callable, Iterable
from contextlib import redirect_stdout
from typing import NoReturn

import click

from yamelias.cli.plugin_step import plugin_step_cli
from yamelias.cli.step_command import json_text
from yamelias.core.config import load_and_validate_config
from yamelias.core.errors import ConfigError, StepExecutionError, YameliasError
from yamelias.core.registry import BUILTIN_STEPS, list_steps


def _emit_error(exc: YameliasError, as_json: bool) -> NoReturn:
    if as_json:
        click.echo(json_text({"status": "error", "error": exc.to_dict()}))
    else:
        click.echo(str(exc), err=True)
    sys.exit(1)


class _JsonCommand(click.Command):
    """Top-level command that emits structured YAM-CFG-012 JSON on Click usage errors when ``--json`` is set."""

    def parse_args(self, ctx: click.Context, args: list[str]) -> list[str]:
        as_json = "--json" in args
        try:
            return super().parse_args(ctx, args)
        except click.UsageError as exc:
            if not as_json:
                raise
            hint = f"Use '{ctx.command_path} --help' to inspect valid arguments and options."
            _emit_error(ConfigError(code="YAM-CFG-012", cause=exc.format_message(), hint=hint), as_json=True)


def _run_cli_action[T](stage: str, as_json: bool, work: Callable[[], T]) -> T:
    try:
        if as_json:
            with redirect_stdout(sys.stderr):
                return work()
        return work()
    except YameliasError as exc:
        _emit_error(exc, as_json)
    except ModuleNotFoundError as exc:
        hint = 'Install the required libraries: pip install -e ".[all]" -c requirements.txt'
        _emit_error(StepExecutionError(code="YAM-RUN-000", stage=stage, cause=str(exc), hint=hint), as_json)
    except Exception as exc:
        if not as_json:
            raise
        _emit_error(
            StepExecutionError(code="YAM-RUN-000", stage=stage, cause=f"{type(exc).__name__}: {exc}"),
            as_json=True,
        )


_inventory_option = click.option(
    "-i", "--inventory", "inventory_path", default=None, type=click.Path(exists=False),
    help="Private inventory.yml with your machines and storage roots (`jobs:` workflows only).",
)
_limit_option = click.option(
    "--limit", default=None, help="Use only these machines or groups of the inventory, separated by commas."
)


def _reject_inventory_for_legacy(inventory_path: str | None, limit: str | None) -> None:
    if inventory_path is not None or limit is not None:
        raise ConfigError(
            code="YAM-CFG-012",
            origin="--inventory" if inventory_path is not None else "--limit",
            cause="'--inventory' and '--limit' require a 'jobs:' workflow YAML.",
            hint="A pipeline without 'jobs:' always runs on this computer.",
        )


def _echo_warnings(machines: Iterable[tuple[str, dict[str, object]]]) -> None:
    for job_id, info in machines:
        for warning in info.get("warnings") or ():  # type: ignore[attr-defined]
            click.echo(f"Warning: {job_id}: {warning}", err=True)


@click.group()
def cli() -> None:
    """yamelias: YAML-driven NLP experimentation pipeline."""


@cli.command("validate", cls=_JsonCommand)
@click.argument("config_path", type=click.Path(exists=False))
@click.option("--check-files", is_flag=True, help="Verify that configured dataset files exist.")
@_inventory_option
@_limit_option
@click.option("--json", "as_json", is_flag=True, help="Output structured JSON.")
def validate_cmd(
    config_path: str, check_files: bool, inventory_path: str | None, limit: str | None, as_json: bool
) -> None:
    """Validate a pipeline or `jobs:` workflow YAML before executing any stage."""
    from yamelias.cli.workflow_runner import (
        colab_backends,
        load_workflow_for_inventory,
        open_inventory,
    )
    from yamelias.core.config import read_config_file
    from yamelias.core.executor import DispatchRouter
    from yamelias.core.workflow import is_workflow_yaml

    machines: dict[str, dict[str, object]] = {}

    def _validate() -> tuple[str, object]:
        raw = read_config_file(config_path)
        if is_workflow_yaml(raw):
            inventory = open_inventory(inventory_path, limit)
            wf = load_workflow_for_inventory(config_path, inventory, check_files=check_files)
            if inventory is not None:
                plan = DispatchRouter(inventory, limit=limit, backends=colab_backends(inventory)).plan(wf)
                machines.update({job_id: assigned.to_dict() for job_id, assigned in plan.items()})
            return "workflow", wf
        _reject_inventory_for_legacy(inventory_path, limit)
        return "legacy", load_and_validate_config(config_path, check_files=check_files)

    mode, obj = _run_cli_action("validate", as_json, _validate)
    if mode == "workflow":
        wf = obj  # ValidatedWorkflow
        if as_json:
            click.echo(
                json_text(
                    {
                        "status": "ok",
                        "mode": "workflow",
                        "workflow": wf.name,  # type: ignore[attr-defined]
                        "jobs": list(wf.jobs),  # type: ignore[attr-defined]
                        "execution_order": list(wf.execution_order),  # type: ignore[attr-defined]
                        "edges": list(wf.edges),  # type: ignore[attr-defined]
                        "composite_groups": wf.composite_groups,  # type: ignore[attr-defined]
                        "composite_outputs": wf.composite_outputs,  # type: ignore[attr-defined]
                        "inputs": {k: v.model_dump() for k, v in wf.config.inputs.items()},  # type: ignore[attr-defined]
                        "plugins": wf.active_plugins,  # type: ignore[attr-defined]
                        "save_targets": sorted(wf.config.save),  # type: ignore[attr-defined]
                        **({"machines": machines} if machines else {}),
                    }
                )
            )
            return
        click.echo(
            f"Valid workflow '{wf.name}' ({len(wf.jobs)} job(s), "  # type: ignore[attr-defined]
            f"order={list(wf.execution_order)})."  # type: ignore[attr-defined]
        )
        for job_id, info in machines.items():
            click.echo(f"  - {job_id}: {info['target_machine']} ({info['machine_kind']})")
        _echo_warnings(machines.items())
        return

    cfg = obj
    enabled = [spec.name for spec in list_steps() if getattr(cfg, spec.config_section).enabled]
    if as_json:
        click.echo(
            json_text(
                {
                    "status": "ok",
                    "storage": {"backend": cfg.storage.backend, "write_mode": cfg.storage.write_mode},  # type: ignore[attr-defined]
                    "n_jobs": cfg.runtime.n_jobs,  # type: ignore[attr-defined]
                    "enabled": enabled,
                }
            )
        )
        return
    click.echo(
        f"Valid config ({cfg.storage.backend} / write_mode={cfg.storage.write_mode}, "  # type: ignore[attr-defined]
        f"n_jobs={cfg.runtime.n_jobs}, enabled={enabled or ['none']})."  # type: ignore[attr-defined]
    )


def _error_text(error: object) -> str:
    """Write the error of a job in one line, or nothing when it has none."""
    if not isinstance(error, dict):
        return ""
    hint = f" Hint: {error['hint']}" if error.get("hint") else ""
    return f" [{error.get('code')}] {error.get('cause') or ''}{hint}"


def _echo_unfinished_jobs(result: dict[str, object]) -> None:
    """Say why jobs failed, and how to continue those that wait for Colab."""
    for job_id, info in result["jobs"].items():  # type: ignore[attr-defined]
        if info["status"] == "failed":
            click.echo(f"Job '{job_id}' failed:{_error_text(info.get('error'))}", err=True)
    waiting = [(job_id, info) for job_id, info in result["jobs"].items() if info["status"] == "awaiting_handover"]  # type: ignore[attr-defined]
    for job_id, info in waiting:
        click.echo(f"Job '{job_id}' waits for you to run it on Colab: extract {info['notebook']} from {info['bundle']}, and run it there.", err=True)
        click.echo(f'Then: yamelias colab import-results "{result["run_dir"]}" --job "{job_id}" --results colab_results.tar.gz', err=True)
    if waiting:
        click.echo(f"And continue with --resume {result['run_id']}", err=True)


@cli.command("run", cls=_JsonCommand)
@click.argument("config_path", type=click.Path(exists=False))
@click.option(
    "--only",
    "only_stage",
    type=click.Choice([spec.name for spec in list_steps()]),
    default=None,
    help="Run only a single stage (pipelines without `jobs:` only).",
)
@click.option(
    "--benchmark",
    is_flag=True,
    default=False,
    help="Emit hardware & throughput benchmark.json and HTML report (pipelines without `jobs:` only).",
)
@click.option("--resume", "resume_run_id", default=None, help="Resume a `jobs:` workflow run in place by run_id or path.")
@click.option("--no-cache", "no_cache", is_flag=True, default=False, help="Disable cross-run `.cache/` lookup for `jobs:` workflows.")
@click.option("--check", "check_only", is_flag=True, default=False, help="Preview cache hits vs executions without running jobs.")
@_inventory_option
@_limit_option
@click.option("--json", "as_json", is_flag=True, help="Print run summary as JSON (messages go to stderr).")
def run_cmd(
    config_path: str,
    only_stage: str | None,
    benchmark: bool,
    resume_run_id: str | None,
    no_cache: bool,
    check_only: bool,
    inventory_path: str | None,
    limit: str | None,
    as_json: bool,
) -> None:
    """Validate and execute a pipeline or a `jobs:` workflow."""
    from yamelias.cli.runner import run_pipeline
    from yamelias.cli.workflow_runner import plan_workflow_run, run_workflow
    from yamelias.core.config import read_config_file
    from yamelias.core.workflow import is_workflow_yaml

    def _dispatch() -> dict[str, object]:
        raw = read_config_file(config_path)
        if is_workflow_yaml(raw):
            if only_stage is not None:
                raise ConfigError(
                    code="YAM-CFG-012",
                    origin="--only",
                    cause="'--only' is only supported for pipelines, not for 'jobs:' workflows.",
                    hint="Use '--resume' or standalone step CLIs to re-run individual jobs.",
                )
            start = plan_workflow_run if check_only else run_workflow
            return start(
                config_path, resume_run_id=resume_run_id, use_cache=not no_cache, inventory=inventory_path, limit=limit
            )
        _reject_inventory_for_legacy(inventory_path, limit)
        if resume_run_id or no_cache or check_only:
            raise ConfigError(
                code="YAM-CFG-012",
                origin="run",
                cause="'--resume', '--no-cache', and '--check' require a 'jobs:' workflow YAML.",
                hint="Use 'yamelias validate' to check a pipeline, or write a 'jobs:' workflow.",
            )
        return run_pipeline(
            config_path,
            only_stage=only_stage,  # type: ignore[arg-type]
            benchmark=True if benchmark else None,
        )

    result = _run_cli_action("run", as_json, _dispatch)
    if result.get("mode") == "workflow":
        run_ok = result.get("run_status") == "ok"
        if as_json:
            click.echo(json_text({"status": "ok" if run_ok else str(result.get("run_status") or "failed"), **result}))
        else:
            click.echo(
                f"Workflow '{result['workflow']}' {result['run_id']} [{result['run_status']}]. Manifest: {result['manifest']}",
                err=not run_ok,
            )
            _echo_unfinished_jobs(result)
        if not run_ok:
            sys.exit(1)
        return
    if as_json:
        click.echo(json_text({"status": "ok", **result}))
        return
    if result.get("mode") == "check":
        click.echo(f"Workflow '{result['workflow']}' check preview:")
        for j in result.get("jobs") or []:  # type: ignore[union-attr]
            on = f" on {j['target_machine']}" if "target_machine" in j else ""
            click.echo(f"  - {j['job_id']} ({j['step']}): {j['action']}{on} ({j['reason']})")
        _echo_warnings((j["job_id"], j) for j in result.get("jobs") or [])  # type: ignore[union-attr]
        return
    click.echo(
        f"Completed {result['run_id']} ({result['corpus_rows']} corpus rows). "
        f"Manifest: {result['manifest']}"
    )


@cli.command("status", cls=_JsonCommand)
@click.argument("target", type=click.Path(exists=False))
@click.option("--json", "as_json", is_flag=True, help="Output structured run status JSON.")
def status_cmd(target: str, as_json: bool) -> None:
    """Inspect workflow run status, job states, transfers, and errors from events.jsonl."""
    from yamelias.colab.handover import show_handovers
    from yamelias.core.events import summarize_run_events

    summary = _run_cli_action("status", as_json, lambda: show_handovers(summarize_run_events(target)))
    if as_json:
        run_status = summary["status"]
        click.echo(json_text({"status": "ok", "run_status": run_status, **{k: v for k, v in summary.items() if k != "status"}}))
        return
    counts = summary["counts"]
    click.echo(
        f"Run {summary['run_id']} [{summary['status']}] "
        f"(total={counts['total']}, ok={counts['ok']}, cached={counts['cached']}, "
        f"running={counts['running']}, failed={counts['failed']}, cancelled={counts['cancelled']})"
    )
    for job_id, info in summary["jobs"].items():
        click.echo(f"  - {job_id} ({info.get('step') or '?'}): {info['status']}{_error_text(info.get('error'))}")


@cli.command("serve", cls=_JsonCommand)
@click.argument("workflow_path", required=False, type=click.Path(exists=False))
@click.option(
    "--experiments-dir",
    default=None,
    type=click.Path(exists=False),
    help="Folder with the runs to show. By default, the one of the workflow, or `experiments`.",
)
@click.option("--host", default="127.0.0.1", show_default=True, help="Address to listen on. Others than this machine need --allow-lan.")
@click.option("--port", default=8765, show_default=True, type=click.IntRange(0, 65535), help="Port to listen on. 0 picks a free one.")
@click.option("--token", default=None, help="Secret to sign in with. By default, a new random one each time.")
@click.option("--allow-lan", is_flag=True, help="Let other machines connect. Traffic is not encrypted.")
@click.option(
    "-i", "--inventory", "inventory_path", default=None, type=click.Path(exists=False),
    help="Private inventory.yml. With it, `runs_on` sends jobs to the workers paired with this server.",
)
@click.option(
    "--lease-seconds", default=30.0, show_default=True, type=click.FloatRange(0.5, 3600),
    help="A worker that is silent for this long loses its job.",
)
@click.option("--no-browser", is_flag=True, help="Do not open the browser.")
@click.option("--check", "check_only", is_flag=True, help="Check the settings without starting the server.")
@click.option("--json", "as_json", is_flag=True, help="Output structured JSON.")
def serve_cmd(
    workflow_path: str | None,
    experiments_dir: str | None,
    host: str,
    port: int,
    token: str | None,
    allow_lan: bool,
    inventory_path: str | None,
    lease_seconds: float,
    no_browser: bool,
    check_only: bool,
    as_json: bool,
) -> None:
    """Watch workflows and their runs in the browser, and start, cancel or resume them.

    WORKFLOW_PATH is a `jobs:` YAML. Without it, only the runs that already exist are shown.

    This server is also the hub of the machines paired with `yamelias worker pair`.
    """
    import webbrowser

    from yamelias.cli.web_server import MonitorServer, resolve_serve_config

    config = _run_cli_action(
        "serve",
        as_json,
        lambda: resolve_serve_config(
            workflow_path,
            experiments_dir=experiments_dir,
            host=host,
            port=port,
            token=token,
            allow_lan=allow_lan,
            inventory=inventory_path,
            lease_seconds=lease_seconds,
        ),
    )
    if check_only:
        if as_json:
            click.echo(json_text({"status": "ok", "mode": "check", **config.to_dict()}))
        else:
            click.echo("\n".join(["Valid server settings:", *(f"  {name}: {value}" for name, value in config.to_dict().items())]))
        return
    server = _run_cli_action("serve", as_json, lambda: MonitorServer(config, token=token))
    if as_json:
        ready = {"status": "ok", "mode": "serve", **config.to_dict(), "port": server.server_port}
        click.echo(json_text({**ready, "url": server.url, "login_url": server.login_url}))
    else:
        click.echo(f"Web monitor: {server.url}\nSign in with this link: {server.login_url}\nPress Ctrl+C to stop. Runs started here stop too.")
    if not no_browser:
        webbrowser.open(server.login_url)
    try:
        server.serve_forever(poll_interval=0.2)
    except KeyboardInterrupt:
        click.echo("Stopping the server and the runs it started.", err=True)
    finally:
        server.close()


@cli.command("merge-reports")
@click.argument("report_paths", nargs=-1, required=True)
@click.option("--output-dir", default="merged_reports", show_default=True)
def merge_reports_cmd(report_paths: tuple[str, ...], output_dir: str) -> None:
    """Merge standalone HTML reports into a sandboxed unified viewer."""
    from yamelias.report.engine import merge_reports

    try:
        out_path = merge_reports(list(report_paths), output_dir=output_dir)
    except YameliasError as exc:
        click.echo(str(exc), err=True)
        sys.exit(1)
    click.echo(f"Merged report written to {out_path}")


@cli.command("compare-runs", cls=_JsonCommand)
@click.argument("run_a", type=click.Path(exists=False))
@click.argument("run_b", type=click.Path(exists=False))
@click.option("--output-dir", default="merged_reports", show_default=True)
@click.option("--json", "as_json", is_flag=True, help="Output structured JSON.")
def compare_runs_cmd(run_a: str, run_b: str, output_dir: str, as_json: bool) -> None:
    """Compare two experiment runs side by side (metrics, config diff, hashes)."""
    from yamelias.report.comparator import compare_runs

    res = _run_cli_action("compare-runs", as_json, lambda: compare_runs(run_a, run_b, output_dir=output_dir))
    if as_json:
        click.echo(
            json_text(
                {
                    "status": "ok",
                    "html": str(res.html_path),
                    "json": str(res.json_path),
                    "same_input_hash": res.same_input_hash,
                    "config_diffs": len(res.config_diffs),
                    "leaderboard_rows": len(res.leaderboard_rows),
                }
            )
        )
        return
    click.echo(
        f"Comparison written to {res.html_path} (JSON: {res.json_path}; "
        f"same_input_hash={res.same_input_hash}, config_diffs={len(res.config_diffs)})."
    )


@cli.command("predict")
@click.option("--model", "model_path", required=True, type=click.Path(exists=False), help="Path to trained .joblib model (must match trusted manifest SHA-256).")
@click.option("--manifest", "manifest_path", default=None, type=click.Path(exists=False), help="Path to trusted run manifest.json for SHA-256 integrity verification.")
@click.option("--text", "texts", multiple=True, help="One or more texts to classify inline.")
@click.option("--input", "input_path", default=None, type=click.Path(exists=False), help="Input CSV/JSON/Parquet/Excel file.")
@click.option("--text-column", default=None, help="Column of --input with the text. By default, the one used in training.")
@click.option("--title-column", default=None, help='Column of --input with the title. By default, the one used in training; "" for none.')
@click.option("--output", "output_path", default=None, type=click.Path(exists=False), help="Optional output file path.")
@click.option("--cleaning-dataset", default=None, help="Dataset source name whose cleaning rules to use when training datasets differed.")
@click.option("--no-clean", is_flag=True, help="Skip applying the training run's text cleaning config.")
def predict_cmd(
    model_path: str,
    manifest_path: str | None,
    texts: tuple[str, ...],
    input_path: str | None,
    text_column: str | None,
    title_column: str | None,
    output_path: str | None,
    cleaning_dataset: str | None,
    no_clean: bool,
) -> None:
    """Run integrity-verified inference (applies training cleaning config by default)."""
    from pathlib import Path

    from yamelias.classification.predict import (
        load_manifest_plugin_registry,
        predict_file,
        predict_texts,
    )

    if not texts and not input_path:
        click.echo("Provide either --text '...' or --input <file>.", err=True)
        sys.exit(1)
    if texts and input_path:
        click.echo("Pass either --text or --input, not both.", err=True)
        sys.exit(1)
    try:
        plugin_registry = (
            None
            if no_clean
            else load_manifest_plugin_registry(model_path, manifest_path=manifest_path)
        )
        if texts:
            df = predict_texts(
                list(texts),
                model_path=model_path,
                manifest_path=manifest_path,
                apply_cleaning=not no_clean,
                cleaning_dataset=cleaning_dataset,
                plugin_registry=plugin_registry,
            )
            if output_path:
                out = Path(output_path)
                out.parent.mkdir(parents=True, exist_ok=True)
                df.to_csv(out, index=False, encoding="utf-8")
            click.echo(df.to_json(orient="records", force_ascii=False))
        else:
            assert input_path is not None
            df = predict_file(
                input_path,
                model_path=model_path,
                text_column=text_column,
                title_column=title_column,
                manifest_path=manifest_path,
                output_path=output_path,
                apply_cleaning=not no_clean,
                cleaning_dataset=cleaning_dataset,
                plugin_registry=plugin_registry,
            )
            click.echo(f"Predicted {len(df)} rows." + (f" Saved to {output_path}" if output_path else ""))
    except YameliasError as exc:
        click.echo(str(exc), err=True)
        sys.exit(1)


cli.add_command(plugin_step_cli)


@cli.group("plugins")
def plugins_group() -> None:
    """Inspect installed yamelias plugins without executing them."""


@plugins_group.command("list", cls=_JsonCommand)
@click.option("--json", "as_json", is_flag=True, help="Output structured JSON.")
def plugins_list_cmd(as_json: bool) -> None:
    """List installed yamelias.plugins entry points safely (no code loaded)."""
    from yamelias.core.plugins import PluginRegistry

    items = _run_cli_action("plugins list", as_json, PluginRegistry.discover_available)
    if as_json:
        click.echo(json_text({"status": "ok", "plugins": items}))
        return
    if not items:
        click.echo("No external yamelias plugins installed.")
        return
    for item in items:
        dist = item["distribution"] or "unknown"
        click.echo(f"{dist}:{item['name']} (v{item['version']})")


@cli.group("inventory")
def inventory_group() -> None:
    """Check the private inventory.yml with your machines."""


@inventory_group.command("check", cls=_JsonCommand)
@click.option("-i", "--inventory", "inventory_path", required=True, type=click.Path(exists=False), help="Private inventory.yml to check.")
@_limit_option
@click.option("--json", "as_json", is_flag=True, help="Output structured JSON.")
def inventory_check_cmd(inventory_path: str, limit: str | None, as_json: bool) -> None:
    """Check an inventory and show its machines, groups and storage roots. It connects to nothing."""
    from yamelias.core.inventory import describe_inventory, load_inventory

    info = _run_cli_action("inventory check", as_json, lambda: describe_inventory(load_inventory(inventory_path), limit=limit))
    if as_json:
        click.echo(json_text({"status": "ok", "mode": "check", "inventory": inventory_path, **info}))
        return
    click.echo(f"Valid inventory '{inventory_path}' ({len(info['machines'])} machine(s)).")
    for name, machine in info["machines"].items():
        has = machine["capabilities"]
        gpu = (has["gpu_name"] or "yes") if has["gpu"] else "no"
        click.echo(
            f"  {'*' if machine['selected'] else '-'} {name} ({machine['kind']}): allow_private={machine['allow_private']}, "
            f"ephemeral={machine['ephemeral']}, gpu={gpu}, extras={', '.join(has['extras']) or 'not declared'}"
        )
        for root_name, root in machine["storage_roots"].items():
            click.echo(f"      root {root_name}: {root['path']} (allow_private={root['allow_private']}, ephemeral={root['ephemeral']})")
    for group, members in info["groups"].items():
        click.echo(f"  group {group}: {', '.join(members) or 'empty'}")
    for root_name, root in info["storage_roots"].items():
        click.echo(f"  root {root_name}: {root['path']} (allow_private={root['allow_private']}, ephemeral={root['ephemeral']})")
    if limit is not None:
        click.echo(f"Selected by --limit '{limit}' (*): {', '.join(info['selected_machines'])}")


@cli.group("worker")
def worker_group() -> None:
    """Run jobs of a `yamelias serve` hub on this machine, and manage the machines of a hub."""


_hub_option = click.option("--hub", "hub_url", required=True, help="Address of the hub, such as http://192.168.1.10:8765.")
_admin_token_option = click.option(
    "--token", required=True, envvar="YAMELIAS_HUB_TOKEN", help="Token of the server. Also read from YAMELIAS_HUB_TOKEN."
)
_json_option = click.option("--json", "as_json", is_flag=True, help="Output structured JSON.")


@worker_group.command("start", cls=_JsonCommand)
@_hub_option
@click.option(
    "--token", required=True, envvar="YAMELIAS_WORKER_TOKEN",
    help="Token that `worker pair` gave to this machine. Also read from YAMELIAS_WORKER_TOKEN, which hides it from other users.",
)
@click.option("--state-dir", default="~/.yamelias/worker", show_default=True, help="Folder that keeps the files already received.")
@click.option("--work-dir", default=None, help="Folder for the job in progress. By default, `work` inside --state-dir.")
@click.option("--poll-interval", default=2.0, show_default=True, type=click.FloatRange(0.05, 60), help="Seconds between requests for a job.")
@click.option("--check", "check_only", is_flag=True, help="Connect and show what this machine reports, without running jobs.")
@_json_option
def worker_start_cmd(
    hub_url: str, token: str, state_dir: str, work_dir: str | None, poll_interval: float, check_only: bool, as_json: bool
) -> None:
    """Ask the hub for jobs and run them, one at a time, until Ctrl+C. It opens no port."""
    import os

    from yamelias.cli.worker import OutboundWorker

    os.environ.pop("YAMELIAS_WORKER_TOKEN", None)  # the jobs inherit the environment, and do not need it

    def _connect() -> tuple[OutboundWorker, dict[str, object]]:
        worker = OutboundWorker(
            hub_url, token, state_dir=state_dir, work_dir=work_dir, poll_interval=poll_interval,
            say=lambda message: click.echo(message, err=True),
        )
        return worker, worker.register()

    worker, info = _run_cli_action("worker start", as_json, _connect)
    if as_json:
        mode = "check" if check_only else "worker"
        click.echo(json_text({**info, "status": "ok", "mode": mode, "hub": worker.client.url, "capabilities": worker.capabilities}))
    else:
        click.echo(f"Worker '{info['worker_id']}' is connected to {worker.client.url}.")
        for name, value in worker.capabilities.items():
            click.echo(f"  {name}: {value}")
    if check_only:
        return
    try:
        worker.run()
    except KeyboardInterrupt:
        click.echo("Worker stopped.", err=True)
    except YameliasError as exc:
        click.echo(str(exc), err=True)
        sys.exit(1)


@worker_group.command("pair", cls=_JsonCommand)
@_hub_option
@click.option("--pairing-token", required=True, help="One-time token made by `yamelias worker pair-token`.")
@click.option("--name", required=True, help="Name for this machine.")
@_json_option
def worker_pair_cmd(hub_url: str, pairing_token: str, name: str, as_json: bool) -> None:
    """Pair this machine with a hub. The permanent token is shown only once."""
    from yamelias.cli.worker import pair_worker

    info = _run_cli_action("worker pair", as_json, lambda: pair_worker(hub_url, pairing_token, name))
    if as_json:
        click.echo(json_text({"status": "ok", **info}))
        return
    click.echo(f"Paired as '{info['worker_id']}'. Keep this token, it is not shown again: {info['token']}")
    click.echo(f"Start it with: yamelias worker start --hub {hub_url} --token <token>")


@worker_group.command("pair-token", cls=_JsonCommand)
@_hub_option
@_admin_token_option
@click.option("--worker-id", default=None, help="Machine that the token is for, as inventory.yml names it. By default, the machine chooses.")
@click.option("--group", "groups", multiple=True, help="Group of the machine, if inventory.yml does not name it. Repeatable.")
@click.option("--allow-private/--no-allow-private", default=None, help="Let it receive private data. By default, as inventory.yml says, or no.")
@click.option("--ttl-seconds", default=None, type=int, help="How long the token works. By default, 600.")
@_json_option
def worker_pair_token_cmd(
    hub_url: str,
    token: str,
    worker_id: str | None,
    groups: tuple[str, ...],
    allow_private: bool | None,
    ttl_seconds: int | None,
    as_json: bool,
) -> None:
    """Make a token that pairs one machine, once."""
    from yamelias.cli.worker import manage_worker

    body = {"worker_id": worker_id, "groups": list(groups) or None, "allow_private": allow_private, "ttl_seconds": ttl_seconds}
    info = _run_cli_action("worker pair-token", as_json, lambda: manage_worker(hub_url, token, "pair-token", body=body))
    if as_json:
        click.echo(json_text(info))
        return
    click.echo(f"Pairing token, for one machine and {info['expires_in_seconds']} s: {info['pairing_token']}")


@worker_group.command("list", cls=_JsonCommand)
@_hub_option
@_admin_token_option
@_json_option
def worker_list_cmd(hub_url: str, token: str, as_json: bool) -> None:
    """List the machines of a hub, whether they are connected, and what they are doing."""
    from yamelias.cli.worker import manage_worker

    info = _run_cli_action("worker list", as_json, lambda: manage_worker(hub_url, token, "list"))
    if as_json:
        click.echo(json_text(info))
        return
    if not info["workers"]:
        click.echo("No machine is paired with this hub.")
    for item in info["workers"]:
        state = "revoked" if item["revoked"] else ("online" if item["online"] else "offline")
        job = f", running {item['active_job']['job_id']}" if item["active_job"] else ""
        click.echo(f"{item['worker_id']} ({item['name']}): {state}, allow_private={item['allow_private']}{job}")


@worker_group.command("rename", cls=_JsonCommand)
@click.argument("worker_id")
@click.argument("name")
@_hub_option
@_admin_token_option
@_json_option
def worker_rename_cmd(worker_id: str, name: str, hub_url: str, token: str, as_json: bool) -> None:
    """Change the visible name of a machine. Its id, used by `runs_on`, stays."""
    from yamelias.cli.worker import manage_worker

    info = _run_cli_action("worker rename", as_json, lambda: manage_worker(hub_url, token, "rename", worker_id, body={"name": name}))
    click.echo(json_text(info) if as_json else f"Machine '{worker_id}' is now shown as '{info['worker']['name']}'.")


@worker_group.command("revoke", cls=_JsonCommand)
@click.argument("worker_id")
@_hub_option
@_admin_token_option
@_json_option
def worker_revoke_cmd(worker_id: str, hub_url: str, token: str, as_json: bool) -> None:
    """Disconnect a machine for good. Its token stops working and its job is lost."""
    from yamelias.cli.worker import manage_worker

    info = _run_cli_action("worker revoke", as_json, lambda: manage_worker(hub_url, token, "revoke", worker_id))
    click.echo(json_text(info) if as_json else f"Machine '{worker_id}' was revoked.")


@cli.group("colab")
def colab_group() -> None:
    """Pack pipeline stages into private Google Colab notebooks, and import the results of workflow jobs."""


@colab_group.command("pack", cls=_JsonCommand)
@click.argument("config_path", type=click.Path(exists=False))
@click.option(
    "--stage",
    type=click.Choice([name for name, spec in BUILTIN_STEPS.items() if spec.supports_colab]),
    required=True,
    help="Pipeline stage to pack for Colab execution.",
)
@click.option("--output-dir", default="colab_bundle", show_default=True)
@click.option("--json", "as_json", is_flag=True, help="Output structured JSON.")
def colab_pack_cmd(config_path: str, stage: str, output_dir: str, as_json: bool) -> None:
    """Pack redacted config, data snapshot, and nbformat v4.5 notebook for private Colab / colab-mcp."""
    from yamelias.colab.runner import ColabStepRunner

    bundle = _run_cli_action(
        "colab pack",
        as_json,
        lambda: ColabStepRunner().pack_step_bundle(config_path, stage=stage, output_dir=output_dir),  # type: ignore[arg-type]
    )
    if as_json:
        click.echo(
            json_text(
                {
                    "status": "ok",
                    "stage": bundle.stage,
                    "bundle_dir": str(bundle.bundle_dir),
                    "notebook": str(bundle.notebook_path),
                    "config": str(bundle.config_path),
                    "manifest": str(bundle.manifest_path),
                    "snapshot": str(bundle.snapshot_path) if bundle.snapshot_path else None,
                }
            )
        )
        return
    click.echo(
        f"Packed Colab bundle for '{bundle.stage}' at {bundle.bundle_dir} "
        f"(notebook: {bundle.notebook_path.name}). Open/run it via colab-mcp or Google Colab UI."
    )


@colab_group.command("import-results", cls=_JsonCommand)
@click.argument("run_dir", type=click.Path(exists=False))
@click.option("--job", "job_id", required=True, help="Job of the workflow that ran on Colab.")
@click.option("--results", "archive", required=True, type=click.Path(exists=False), help="The colab_results.tar.gz (or .zip) of the notebook.")
@click.option("--json", "as_json", is_flag=True, help="Output structured JSON.")
def colab_import_results_cmd(run_dir: str, job_id: str, archive: str, as_json: bool) -> None:
    """Check the results of a job that you ran on Colab free, and add them to its run.

    RUN_DIR is experiments/<workflow>/runs/<run_id>. Continue afterwards with `yamelias run <workflow.yml> --resume <run_id>`.
    """
    from pathlib import Path

    from yamelias.colab.handover import import_colab_results

    done = _run_cli_action("colab import-results", as_json, lambda: import_colab_results(run_dir, job_id, archive))
    run_id = Path(run_dir).resolve().name
    if as_json:
        info = {"job_id": job_id, "run_id": run_id, "outputs": done.outputs, "metrics": done.metrics, "error": done.error}
        click.echo(json_text({"status": done.status, **info}))
    elif done.status == "ok":
        click.echo(f"Imported the results of job '{job_id}'. Continue with --resume {run_id}")
    else:
        click.echo(f"Job '{job_id}' failed on Colab: [{done.error['code']}] {done.error['cause']}", err=True)  # type: ignore[index]
    if done.status != "ok":
        sys.exit(1)


@cli.group("rag")
def rag_group() -> None:
    """Query a persisted yamelias RAG vector index from disk."""


@rag_group.command("query")
@click.option("--index", "index_dir", required=True, type=click.Path(exists=False), help="Path to persisted rag/index directory.")
@click.option("--question", required=True, help="Question to retrieve context and answer for.")
@click.option("--top-k", default=5, show_default=True, type=int, help="Number of chunks to retrieve.")
@click.option(
    "--mode",
    "retrieval_mode",
    default="dense",
    show_default=True,
    type=click.Choice(["dense", "lexical", "hybrid"]),
    help="Retrieval strategy.",
)
@click.option(
    "--device",
    default="auto",
    show_default=True,
    type=click.Choice(["auto", "cpu", "cuda"]),
    help="Compute device for dense embeddings/reranking.",
)
@click.option("--json", "as_json", is_flag=True, help="Output structured JSON.")
def rag_query_cmd(
    index_dir: str,
    question: str,
    top_k: int,
    retrieval_mode: str,
    device: str,
    as_json: bool,
) -> None:
    """Query a persisted local RAG vector index."""
    import json

    from yamelias.rag.pipeline import query_rag_index

    if top_k < 1:
        click.echo("--top-k must be >= 1.", err=True)
        sys.exit(1)
    try:
        res = query_rag_index(
            index_dir,
            question,
            top_k=top_k,
            retrieval_mode=retrieval_mode,  # type: ignore[arg-type]
            requested_device=device,  # type: ignore[arg-type]
        )
    except YameliasError as exc:
        click.echo(str(exc), err=True)
        sys.exit(1)

    if as_json:
        click.echo(json.dumps(res.to_dict(), indent=2, ensure_ascii=False))
    else:
        click.echo(f"Answer: {res.answer}")
        click.echo(
            f"Citations: {res.citations} | Groundedness: {res.groundedness:.3f} | "
            f"Retrieval: {res.retrieval_ms:.2f} ms | Generation: {res.generation_ms:.2f} ms"
        )
        for ch in res.retrieved_chunks:
            click.echo(f"  [{ch['rank']}] {ch['chunk_id']} (score={ch['score']:.4f}): {ch['text'][:120]}")


@cli.group("llm")
def llm_group() -> None:
    """Run standalone Base-vs-Tuned LLM prompt & code benchmarks."""


@llm_group.command("benchmark")
@click.option("--base-model", required=True, help="HuggingFace model ID or local path (e.g. Qwen/Qwen3.5-4B).")
@click.option("--adapter", "adapter_dir", default=None, type=click.Path(exists=False), help="Optional LoRA/QLoRA adapter directory for Base-vs-Tuned comparison.")
@click.option("--prompts", "prompts_file", default=None, type=click.Path(exists=False), help="YAML/JSON file with benchmark prompt specs.")
@click.option("--prompt", "inline_prompts", multiple=True, help="One or more inline prompts to benchmark.")
@click.option("--load-in-4bit", is_flag=True, help="Load base model in 4-bit NF4 quantization (QLoRA/CUDA).")
@click.option(
    "--device",
    default="auto",
    show_default=True,
    type=click.Choice(["auto", "cpu", "cuda"]),
    help="Target compute device.",
)
@click.option("--hf-token-env", default=None, help="Environment variable name holding a HuggingFace token (e.g. HF_TOKEN).")
@click.option("--max-new-tokens", default=None, type=int, help="Override max_new_tokens for generation.")
@click.option("--max-length", default=2048, show_default=True, type=int, help="Total context + generation token budget.")
@click.option("--output-dir", default="llm_prompt_benchmark", show_default=True, type=click.Path(exists=False))
@click.option("--json", "as_json", is_flag=True, help="Print summary metrics as JSON.")
def llm_benchmark_cmd(
    base_model: str,
    adapter_dir: str | None,
    prompts_file: str | None,
    inline_prompts: tuple[str, ...],
    load_in_4bit: bool,
    device: str,
    hf_token_env: str | None,
    max_new_tokens: int | None,
    max_length: int,
    output_dir: str,
    as_json: bool,
) -> None:
    """Benchmark a base CausalLM (and optional LoRA/QLoRA adapter) on coding/reasoning prompts."""
    import json

    from yamelias.core.config import LLMBenchmarkPrompt, LLMPromptBenchmarkConfig
    from yamelias.llm.benchmark import load_benchmark_prompts_file, run_standalone_prompt_benchmark
    from yamelias.report.llm import render_prompt_benchmark_report

    if not prompts_file and not inline_prompts:
        click.echo("Provide either --prompts <file.yml> or at least one --prompt '...'.", err=True)
        sys.exit(1)
    if prompts_file and inline_prompts:
        click.echo("Pass either --prompts or --prompt, not both.", err=True)
        sys.exit(1)

    try:
        if prompts_file:
            bench_cfg = load_benchmark_prompts_file(prompts_file)
        else:
            bench_cfg = LLMPromptBenchmarkConfig(
                enabled=True,
                prompts=[LLMBenchmarkPrompt(prompt=p) for p in inline_prompts],
            )
        if max_length < 64:
            click.echo("--max-length must be >= 64.", err=True)
            sys.exit(1)
        if max_new_tokens is not None:
            if not (16 <= max_new_tokens <= 4096):
                click.echo("--max-new-tokens must be between 16 and 4096.", err=True)
                sys.exit(1)
            bench_cfg = bench_cfg.model_copy(update={"max_new_tokens": max_new_tokens})

        res = run_standalone_prompt_benchmark(
            base_model=base_model,
            bench_cfg=bench_cfg,
            output_dir=output_dir,
            adapter_dir=adapter_dir,
            load_in_4bit=load_in_4bit,
            requested_device=device,  # type: ignore[arg-type]
            hf_token_env=hf_token_env,
            max_length=max_length,
            render_report_fn=render_prompt_benchmark_report,
        )
    except YameliasError as exc:
        click.echo(str(exc), err=True)
        sys.exit(1)
    except ValueError as exc:
        click.echo(str(exc), err=True)
        sys.exit(1)

    if as_json:
        click.echo(json.dumps(res.summary_metrics, indent=2))
    else:
        m = res.summary_metrics
        click.echo(
            f"Benchmarked {m['prompts_evaluated']} prompt(s) on {m['base_model']} "
            f"({', '.join(m['variants_evaluated'])}). Report: {res.report_path}"
        )


@cli.command("benchmark")
@click.option("--n-docs", default=1000, show_default=True, type=int, help="Synthetic documents for the probe.")
@click.option(
    "--device",
    default="auto",
    show_default=True,
    type=click.Choice(["auto", "cpu", "cuda"]),
    help="Target compute device for hardware probe.",
)
@click.option("--n-jobs", default=1, show_default=True, type=int, help="Worker budget reported in probe.")
@click.option(
    "--output-dir",
    default=None,
    type=click.Path(exists=False),
    help="Optional directory to write benchmark_probe.json and HTML report.",
)
def benchmark_cmd(n_docs: int, device: str, n_jobs: int, output_dir: str | None) -> None:
    """Run a quick hardware & NLP throughput probe on this machine."""
    import json

    from yamelias.cli.benchmark import run_hardware_benchmark_probe

    result = run_hardware_benchmark_probe(
        n_docs=n_docs,
        requested_device=device,  # type: ignore[arg-type]
        n_jobs=max(1, n_jobs),
        output_dir=output_dir,
    )
    click.echo(json.dumps(result, indent=2))


if __name__ == "__main__":
    cli()
