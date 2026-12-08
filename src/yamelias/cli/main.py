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
@click.option(
    "--only",
    "only_stage",
    type=click.Choice(["preprocessing", "topic_modeling", "classification"]),
    default=None,
    help="Run only a single pipeline stage.",
)
def run_cmd(config_path: str, only_stage: str | None) -> None:
    """Validate and execute all enabled pipeline stages (or one stage with --only)."""
    from yamelias.cli.runner import run_pipeline

    try:
        result = run_pipeline(config_path, only_stage=only_stage)  # type: ignore[arg-type]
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


@cli.command("predict")
@click.option("--model", "model_path", required=True, type=click.Path(exists=False), help="Path to trained .joblib model (must match trusted manifest SHA-256).")
@click.option("--manifest", "manifest_path", default=None, type=click.Path(exists=False), help="Path to trusted run manifest.json for SHA-256 integrity verification.")
@click.option("--text", "texts", multiple=True, help="One or more texts to classify inline.")
@click.option("--input", "input_path", default=None, type=click.Path(exists=False), help="Input CSV/JSON/Parquet/Excel file.")
@click.option("--text-column", default="content", show_default=True)
@click.option("--title-column", default=None)
@click.option("--output", "output_path", default=None, type=click.Path(exists=False), help="Optional output file path.")
@click.option("--no-clean", is_flag=True, help="Skip applying the training run's text cleaning config.")
def predict_cmd(
    model_path: str,
    manifest_path: str | None,
    texts: tuple[str, ...],
    input_path: str | None,
    text_column: str,
    title_column: str | None,
    output_path: str | None,
    no_clean: bool,
) -> None:
    """Run integrity-verified inference (applies training cleaning config by default)."""
    from pathlib import Path
    from yamelias.classification.predict import predict_file, predict_texts

    if not texts and not input_path:
        click.echo("Provide either --text '...' or --input <file>.", err=True)
        sys.exit(1)
    if texts and input_path:
        click.echo("Pass either --text or --input, not both.", err=True)
        sys.exit(1)
    try:
        if texts:
            df = predict_texts(
                list(texts),
                model_path=model_path,
                manifest_path=manifest_path,
                apply_cleaning=not no_clean,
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
            )
            click.echo(f"Predicted {len(df)} rows." + (f" Saved to {output_path}" if output_path else ""))
    except YameliasError as exc:
        click.echo(str(exc), err=True)
        sys.exit(1)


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


@cli.group("colab")
def colab_group() -> None:
    """Pack and run pipeline stages on private Google Colab."""


@colab_group.command("pack")
@click.argument("config_path", type=click.Path(exists=False))
@click.option(
    "--stage",
    type=click.Choice(["preprocessing", "topic_modeling", "classification"]),
    required=True,
    help="Pipeline stage to pack for Colab execution.",
)
@click.option("--output-dir", default="colab_bundle", show_default=True)
def colab_pack_cmd(config_path: str, stage: str, output_dir: str) -> None:
    """Pack redacted config, data snapshot, and nbformat v4 notebook for private Colab / colab-mcp."""
    from yamelias.colab.runner import ColabStepRunner

    try:
        cfg = load_and_validate_config(config_path, check_files=False)
        runner = ColabStepRunner(cfg.colab)
        bundle = runner.pack_step_bundle(config_path, stage=stage, output_dir=output_dir)  # type: ignore[arg-type]
    except YameliasError as exc:
        click.echo(str(exc), err=True)
        sys.exit(1)
    click.echo(
        f"Packed Colab bundle for '{bundle.stage}' at {bundle.bundle_dir} "
        f"(notebook: {bundle.notebook_path.name})."
    )


@colab_group.command("run")
@click.argument("config_path", type=click.Path(exists=False))
@click.option(
    "--stage",
    type=click.Choice(["preprocessing", "topic_modeling", "classification"]),
    required=True,
    help="Pipeline stage to run on Colab.",
)
@click.option("--output-dir", default="colab_bundle", show_default=True)
@click.option("--dry-run", is_flag=True, help="Pack bundle and print CLI commands without executing.")
def colab_run_cmd(config_path: str, stage: str, output_dir: str, dry_run: bool) -> None:
    """Pack and execute a stage via google-colab-cli (or --dry-run to inspect commands)."""
    from yamelias.colab.runner import ColabStepRunner

    try:
        cfg = load_and_validate_config(config_path, check_files=False)
        runner = ColabStepRunner(cfg.colab)
        bundle = runner.pack_step_bundle(config_path, stage=stage, output_dir=output_dir)  # type: ignore[arg-type]
        result = runner.run_via_cli(bundle, dry_run=dry_run)
    except YameliasError as exc:
        click.echo(str(exc), err=True)
        sys.exit(1)
    if dry_run:
        for cmd in result.commands:
            click.echo("DRY-RUN: " + " ".join(cmd))
    else:
        click.echo(f"Colab stage '{result.stage}' completed cleanly from {result.bundle_dir}.")


if __name__ == "__main__":
    cli()
