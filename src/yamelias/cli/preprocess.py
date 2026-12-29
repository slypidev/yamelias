"""``yamelias-preprocess``: clean and label text files, without a pipeline."""

from __future__ import annotations

import copy
from pathlib import Path
from typing import Any

import click

from yamelias.cli.step_command import (
    StepCommand,
    check_output_dir,
    parse_options,
    read_section,
    require_output_dir,
    run_step,
    save_settings,
    set_option,
    step_options,
)
from yamelias.core.config import DatasetEntryConfig, PreprocessingConfig, StorageConfig
from yamelias.core.errors import ConfigError
from yamelias.core.options import describe_options, validate_settings

STEP = "preprocessing"
PER_FILE = set(DatasetEntryConfig.model_fields) - {"file"}


@click.command("yamelias-preprocess", cls=StepCommand, step=STEP)
@click.argument("unexpected", nargs=-1, metavar="")
@click.option("--input", "inputs", multiple=True, type=click.Path(), help="CSV, Excel, JSON or Parquet file. Repeatable.")
@click.option("--format", "file_format", type=click.Choice(["parquet", "csv"]), default="parquet", show_default=True, help="Format of the cleaned file. Not part of the saved settings.")
@step_options
def preprocess_cli(
    unexpected: tuple[str, ...],
    inputs: tuple[str, ...],
    file_format: str,
    output_dir: str | None,
    step_config: str | None,
    options: tuple[str, ...],
    check: bool,
    describe: bool,
    as_json: bool,
) -> None:
    """Clean and label text files. Works alone: no pipeline YAML needed.

    \b
    Example:
      yamelias-preprocess --input posts.csv --output-dir out \\
        --set variables.content_text_column=text --set config.lowercase=false

    Options given with --set apply to every input file. With --step-config, --input
    replaces its files and keeps its options.
    """

    def work() -> dict[str, Any]:
        if unexpected:
            raise ConfigError(
                code="YAM-CFG-012",
                origin=unexpected[0],
                cause="Files need a flag: --input for data, --step-config for settings.",
                hint=f"To run this step of a pipeline: yamelias run {unexpected[0]} --only {STEP}",
            )
        if describe:
            return {"options": list_options()}
        settings = build_settings(inputs, step_config, options)
        if output_dir:
            protect_inputs(settings, check_output_dir(output_dir) / f"corpus.{file_format}")
        return check_inputs(settings) if check else preprocess(settings, output_dir, file_format)

    run_step(STEP, as_json, work)


def list_options() -> list[dict[str, Any]]:
    """List the names that --set accepts: options of the step and of each input file."""
    return [
        *describe_options(PreprocessingConfig, skip={"enabled", "datasets"}),
        *describe_options(DatasetEntryConfig, skip={"file"}),
    ]


def build_settings(
    inputs: tuple[str, ...], step_config: str | None, options: tuple[str, ...]
) -> PreprocessingConfig:
    section = read_section(step_config, STEP) if step_config else {}
    if inputs and isinstance(section.get("datasets"), list):
        for dataset in section["datasets"]:
            if isinstance(dataset, dict):
                dataset["file"] = inputs[0]  # replaced below, so the settings may leave it out
    validate_settings(PreprocessingConfig, section, origin=STEP)
    datasets = section.get("datasets") or []
    if inputs:
        if len(datasets) > 1:
            raise ConfigError(
                code="YAM-CFG-012",
                origin="--input",
                cause="The settings file has several datasets, so its options for --input are not clear.",
                hint="Leave one dataset in the file, or leave out --input.",
            )
        template = datasets[0] if datasets else {}
        template.pop("source_name", None)  # it named the replaced file
        datasets = [{**copy.deepcopy(template), "file": file} for file in inputs]
    if not datasets:
        raise ConfigError(
            code="YAM-CFG-012",
            origin="--input",
            cause="There is nothing to clean.",
            hint="Add --input FILE, or --step-config with a file that lists datasets.",
        )
    section |= {"enabled": True, "datasets": datasets}
    for path, value in parse_options(options):
        if path.split(".")[0] in {"enabled", "datasets"}:
            raise ConfigError(
                code="YAM-CFG-012",
                origin="--set",
                cause=f"'{path}' cannot be set here: this command always runs, on the files of --input.",
                hint="Use --describe to list the options.",
            )
        for target in datasets if path.split(".")[0] in PER_FILE else [section]:
            set_option(target, path, copy.deepcopy(value))
    return validate_settings(PreprocessingConfig, section, origin=STEP)


def protect_inputs(settings: PreprocessingConfig, corpus_path: Path) -> None:
    if corpus_path.resolve() in {Path(entry.file).resolve() for entry in settings.datasets}:
        raise ConfigError(
            code="YAM-CFG-012",
            origin="--output-dir",
            cause=f"The result would replace the input file '{corpus_path}'.",
            hint="Choose another folder.",
        )


def check_inputs(settings: PreprocessingConfig) -> dict[str, Any]:
    from yamelias.preprocessing.io import read_input_file
    from yamelias.preprocessing.pipeline import check_cleaning, select_rows

    for entry in settings.datasets:
        check_cleaning(entry)
    return {
        "datasets": [
            {"file": entry.file, "rows_to_clean": len(select_rows(read_input_file(entry.file), entry))}
            for entry in settings.datasets
        ]
    }


def preprocess(settings: PreprocessingConfig, output_dir: str | None, file_format: str) -> dict[str, Any]:
    from yamelias.core.storage import StorageAdapter, filter_canonical_columns
    from yamelias.preprocessing.pipeline import run_preprocessing

    folder = require_output_dir(output_dir)
    corpus, profiles = run_preprocessing(settings)
    corpus_path = folder / f"corpus.{file_format}"
    if file_format == "csv":
        filter_canonical_columns(corpus).to_csv(corpus_path, index=False, encoding="utf-8")
    else:
        StorageAdapter(StorageConfig(backend="parquet", path=str(corpus_path))).write(corpus)
    files = {"corpus": str(corpus_path), "settings": str(save_settings(folder, STEP, settings))}
    if profiles:
        from yamelias.report.preprocessing import render_preprocessing_report

        files["report"] = str(render_preprocessing_report(profiles, folder))
    return {
        "rows": len(corpus),
        "labels": corpus["label"].value_counts().sort_index().to_dict(),
        "sources": corpus["source_dataset"].value_counts(sort=False).to_dict(),
        "files": files,
    }
