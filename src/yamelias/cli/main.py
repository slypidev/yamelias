"""Unified CLI for yamelias."""

from __future__ import annotations

import sys

import click

from yamelias.core.config import load_and_validate_config
from yamelias.core.errors import YameliasError


@click.group()
def cli() -> None:
    """yamelias: YAML-driven NLP experimentation pipeline."""


@cli.command("validate")
@click.argument("config_path", type=click.Path(exists=False))
@click.option("--check-files", is_flag=True, help="Verify that configured dataset files exist.")
def validate_cmd(config_path: str, check_files: bool) -> None:
    """Validate a pipeline YAML before executing any stage."""
    try:
        cfg = load_and_validate_config(config_path, check_files=check_files)
    except YameliasError as exc:
        click.echo(str(exc), err=True)
        sys.exit(1)

    enabled = [
        name
        for name, flag in (
            ("preprocessing", cfg.preprocessing.enabled),
            ("topic_modeling", cfg.topic_modeling.enabled),
            ("classification", cfg.classification.enabled),
        )
        if flag
    ]
    click.echo(
        f"Valid config ({cfg.storage.backend} / write_mode={cfg.storage.write_mode}, "
        f"n_jobs={cfg.runtime.n_jobs}, enabled={enabled or ['none']})."
    )


@cli.command("run")
@click.argument("config_path", type=click.Path(exists=False))
def run_cmd(config_path: str) -> None:
    """Validate and execute all enabled pipeline stages."""
    from yamelias.cli.runner import run_pipeline

    try:
        result = run_pipeline(config_path)
    except YameliasError as exc:
        click.echo(str(exc), err=True)
        sys.exit(1)

    click.echo(
        f"Completed {result['run_id']} ({result['corpus_rows']} corpus rows). "
        f"Manifest: {result['manifest']}"
    )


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


@cli.group("plugins")
def plugins_group() -> None:
    """Inspect installed yamelias plugins without executing them."""


@plugins_group.command("list")
def plugins_list_cmd() -> None:
    """List installed yamelias.plugins entry points safely (no code loaded)."""
    from yamelias.core.plugins import PluginRegistry

    items = PluginRegistry.discover_available()
    if not items:
        click.echo("No external yamelias plugins installed.")
        return
    for item in items:
        dist = item["distribution"] or "unknown"
        click.echo(f"{dist}:{item['name']} (v{item['version']})")


if __name__ == "__main__":
    cli()
