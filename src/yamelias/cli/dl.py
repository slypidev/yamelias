"""``yamelias-dl``: train a neural text classifier on a labelled file, without a pipeline."""

from __future__ import annotations

from typing import Any

import click

from yamelias.cli.classify import _read_cleaning
from yamelias.cli.step_command import (
    StepCommand,
    StepSettings,
    check_output_dir,
    describe_split,
    protect_inputs,
    protect_run,
    require_input,
    require_output_dir,
    run_step,
    step_options,
)
from yamelias.core.config import DeepLearningConfig, PipelineConfig, PluginsConfig, RuntimeConfig

STEP = "deep_learning"
SETTINGS = StepSettings(STEP, DeepLearningConfig, runtime=frozenset({"random_state", "device"}))
MANIFEST_FILE = "manifest.json"
RESULTS = ("dl_metrics.csv", "dl_meta.json", "checkpoint")
# Speeds and times change in every run: they are in dl_metrics.csv and in the report.
QUALITY = (
    "test_f1_macro", "test_f1_weighted", "test_accuracy", "f1_gap", "val_f1_macro", "best_epoch", "epochs_run",
)  # fmt: skip


@click.command("yamelias-dl", cls=StepCommand, step=STEP)
@click.option("--input", "input_file", type=click.Path(), help="CSV, Excel, JSON or Parquet file, such as the corpus of yamelias-preprocess.")
@click.option("--cleaned-with", type=click.Path(), help="settings.yml of the yamelias-preprocess run that cleaned the input: manifest.json will say how new texts must be cleaned.")
@step_options
def dl_cli(
    input_file: str | None,
    cleaned_with: str | None,
    output_dir: str | None,
    step_config: str | None,
    options: tuple[str, ...],
    check: bool,
    describe: bool,
    as_json: bool,
) -> None:
    """Train a neural text classifier on a labelled file. Works alone: no pipeline YAML needed.

    \b
    Examples:
      yamelias-dl --input corpus.parquet --output-dir cnn
      yamelias-dl --input corpus.parquet --output-dir gru --set architecture=bigru --set pooling=mean
      yamelias-dl --input corpus.parquet --output-dir mlp --set architecture=mlp --set hidden_dims=[256,64]

    Architectures: textcnn (the default), bilstm, bigru, and mlp on TF-IDF or on sentence embeddings.
    It needs PyTorch: pip install -e ".[dl]". It uses the GPU when there is one.
    """

    def work() -> dict[str, Any]:
        if describe:
            return {"options": SETTINGS.describe()}
        settings, runtime = SETTINGS.build(step_config, options)
        file = require_input(input_file)
        cleaning, plugins = _read_cleaning(cleaned_with) if cleaned_with else ({}, PluginsConfig())
        if output_dir:
            folder = check_output_dir(output_dir, STEP)
            protect_run(folder, (MANIFEST_FILE, *RESULTS))
            read = [file, *([settings.sentence_model] if settings.representation == "sentence_transformer" else [])]
            protect_inputs(read, [folder / name for name in (MANIFEST_FILE, *RESULTS)])
        if check:
            return check_input(file, settings, runtime)
        return train(file, settings, runtime, output_dir, cleaning, plugins)

    run_step(STEP, as_json, work)


def check_input(input_file: str, settings: DeepLearningConfig, runtime: RuntimeConfig) -> dict[str, Any]:
    from yamelias.core.io import read_input_file
    from yamelias.deep_learning.pipeline import plan_deep_learning

    data = read_input_file(input_file)
    plan = plan_deep_learning(data, settings, runtime)
    return {
        "architecture": settings.architecture,
        "representation": settings.representation,
        "device": plan.device,
        "train_rows": len(plan.fit_rows),
        "validation_rows": len(plan.val_rows),
        "test_rows": len(plan.split.x_test),
        "labels": describe_split(plan.split),
        "too_small": plan.split.dropped_classes,
        "text_from": [name for name in (settings.title_column, settings.content_column) if name in data],
        "rows_without_label": int(data[settings.label_column].isna().sum()),
    }


def train(
    input_file: str,
    settings: DeepLearningConfig,
    runtime: RuntimeConfig,
    output_dir: str | None,
    cleaning: dict[str, Any],
    plugins: PluginsConfig,
) -> dict[str, Any]:
    from yamelias.core.io import read_input_file
    from yamelias.core.manifest import sha256_file, write_manifest
    from yamelias.deep_learning.pipeline import run_deep_learning
    from yamelias.report.deep_learning import render_deep_learning_report

    folder = require_output_dir(output_dir, STEP)
    data = read_input_file(input_file)
    result = run_deep_learning(data, settings, runtime, output_dir=folder)
    title = settings.title_column if settings.title_column in data.columns else None
    manifest = write_manifest(
        folder,
        config=PipelineConfig(deep_learning=settings, runtime=runtime, plugins=plugins),
        input_hash=sha256_file(input_file),
        artifacts={name: info["sha256"] for name, info in result.artifacts.items()},
        model_metadata={"label_classes": result.label_classes, "title_column": title} | cleaning,
    )
    return {
        "architecture": settings.architecture,
        "representation": settings.representation,
        "device": result.metrics["device_used"],
        "labels": result.label_classes,
        "too_small": result.dropped_classes,
        "scores": {name: result.metrics[name] for name in QUALITY},
        "files": {
            "settings": str(SETTINGS.save(folder, settings, runtime)),
            "manifest": str(manifest),
            "report": str(render_deep_learning_report(result, settings, folder)),
            **{name: info["path"] for name, info in result.artifacts.items()},
        },
    }
