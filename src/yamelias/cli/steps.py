"""Standalone per-step CLI entry points (yamelias-preprocess, -topic, -classify, -llm, -rag, -report)."""

from __future__ import annotations

import sys

import click

from yamelias.cli.runner import StageName, run_pipeline
from yamelias.core.errors import YameliasError


def _run_single_stage(config_path: str, stage: StageName) -> None:
    try:
        result = run_pipeline(config_path, only_stage=stage)
    except YameliasError as exc:
        click.echo(str(exc), err=True)
        sys.exit(1)
    click.echo(
        f"[{stage}] Completed {result['run_id']} ({result['corpus_rows']} corpus rows). "
        f"Manifest: {result['manifest']}"
    )


@click.command("yamelias-preprocess")
@click.argument("config_path", type=click.Path(exists=False))
def preprocess_cli(config_path: str) -> None:
    """Run ONLY the preprocessing stage for CONFIG_PATH."""
    _run_single_stage(config_path, "preprocessing")


@click.command("yamelias-topic")
@click.argument("config_path", type=click.Path(exists=False))
def topic_cli(config_path: str) -> None:
    """Run ONLY the topic modeling stage for CONFIG_PATH."""
    _run_single_stage(config_path, "topic_modeling")


@click.command("yamelias-classify")
@click.argument("config_path", type=click.Path(exists=False))
def classify_cli(config_path: str) -> None:
    """Run ONLY the classification stage for CONFIG_PATH."""
    _run_single_stage(config_path, "classification")


@click.command("yamelias-llm")
@click.argument("config_path", type=click.Path(exists=False))
def llm_cli(config_path: str) -> None:
    """Run ONLY the LLM fine-tuning stage for CONFIG_PATH."""
    _run_single_stage(config_path, "llm")


@click.command("yamelias-rag")
@click.argument("config_path", type=click.Path(exists=False))
def rag_cli(config_path: str) -> None:
    """Run ONLY the RAG indexing & evaluation stage for CONFIG_PATH."""
    _run_single_stage(config_path, "rag")


@click.group("yamelias-report")
def report_cli() -> None:
    """Merge standalone HTML reports or compare two experiment runs."""


@report_cli.command("merge")
@click.argument("report_paths", nargs=-1, required=True)
@click.option("--output-dir", default="merged_reports", show_default=True)
def report_merge_cmd(report_paths: tuple[str, ...], output_dir: str) -> None:
    """Merge standalone HTML reports into a sandboxed unified viewer."""
    from yamelias.report.engine import merge_reports

    try:
        out_path = merge_reports(list(report_paths), output_dir=output_dir)
    except YameliasError as exc:
        click.echo(str(exc), err=True)
        sys.exit(1)
    click.echo(f"Merged report written to {out_path}")


@report_cli.command("compare")
@click.argument("run_a", type=click.Path(exists=False))
@click.argument("run_b", type=click.Path(exists=False))
@click.option("--output-dir", default="merged_reports", show_default=True)
def report_compare_cmd(run_a: str, run_b: str, output_dir: str) -> None:
    """Compare two experiment run directories (metrics, config diff, input hashes)."""
    from yamelias.report.comparator import compare_runs

    try:
        res = compare_runs(run_a, run_b, output_dir=output_dir)
    except YameliasError as exc:
        click.echo(str(exc), err=True)
        sys.exit(1)
    click.echo(
        f"Comparison written to {res.html_path} (JSON: {res.json_path}; "
        f"same_input_hash={res.same_input_hash}, config_diffs={len(res.config_diffs)})."
    )
