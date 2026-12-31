"""Standalone per-step CLI entry points (yamelias-preprocess, -topic, -classify, -llm, -dl, -rag, -wordclouds, -report)."""

from __future__ import annotations

import sys

import click

from yamelias.cli.classify import classify_cli
from yamelias.cli.dl import dl_cli
from yamelias.cli.llm import llm_cli
from yamelias.cli.preprocess import preprocess_cli
from yamelias.cli.rag import rag_cli
from yamelias.cli.topic import topic_cli
from yamelias.cli.wordclouds import wordclouds_cli
from yamelias.core.errors import YameliasError

__all__ = [
    "classify_cli",
    "dl_cli",
    "llm_cli",
    "preprocess_cli",
    "rag_cli",
    "report_cli",
    "topic_cli",
    "wordclouds_cli",
]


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
