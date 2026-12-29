"""``yamelias-classify``: train and compare text classifiers on a labelled file, without a pipeline."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import click

from yamelias.cli.step_command import (
    SETTINGS_FILE,
    StepCommand,
    StepSettings,
    check_output_dir,
    protect_inputs,
    read_section,
    require_input,
    require_output_dir,
    run_step,
    step_options,
)
from yamelias.core.config import (
    ClassificationConfig,
    PipelineConfig,
    PluginsConfig,
    PreprocessingConfig,
    RuntimeConfig,
)
from yamelias.core.errors import ConfigError
from yamelias.core.options import validate_settings

STEP = "classification"
SETTINGS = StepSettings(
    STEP, ClassificationConfig, runtime=frozenset({"n_jobs", "random_state", "device", "cache_pipelines"})
)
RESULT_FILE = "results.csv"
MANIFEST_FILE = "manifest.json"
# What to try when nobody says: fast, and hard to beat on short texts.
STARTER = {
    "models": {
        "lr": {
            "name": "Logistic Regression",
            "class": "LogisticRegression",
            "parameters": {"clf__C": [0.1, 0.3, 1.0, 3.0, 10.0]},
        },
        "nb": {
            "name": "Complement Naive Bayes",
            "class": "ComplementNB",
            "parameters": {"clf__alpha": [0.03, 0.1, 0.3, 1.0, 3.0]},
        },
    },
    "vectorizers": {
        "TfidfVectorizer": {"parameters": {"TfidfVectorizer__ngram_range": [[1, 1], [1, 2]]}},
    },
}


@click.command("yamelias-classify", cls=StepCommand, step=STEP)
@click.option("--input", "input_file", type=click.Path(), help="CSV, Excel, JSON or Parquet file, such as the corpus of yamelias-preprocess.")
@click.option("--cleaned-with", type=click.Path(), help="settings.yml of the yamelias-preprocess run that cleaned the input: yamelias predict will clean new texts the same way.")
@step_options
def classify_cli(
    input_file: str | None,
    cleaned_with: str | None,
    output_dir: str | None,
    step_config: str | None,
    options: tuple[str, ...],
    check: bool,
    describe: bool,
    as_json: bool,
) -> None:
    """Train and compare text classifiers on a labelled file. Works alone: no pipeline YAML needed.

    \b
    Examples:
      yamelias-classify --input corpus.parquet --output-dir models
      yamelias-classify --input corpus.parquet --output-dir models \\
        --set "models.svm={name: SVM, class: LinearSVC, parameters: {clf__C: [0.1, 1]}}"

    Without models or vectorizers of your own, it tries Logistic Regression and Naive Bayes on TF-IDF.
    Classify new texts with: yamelias predict --model models/<model>.joblib --text "..."
    """

    def work() -> dict[str, Any]:
        if describe:
            return {"options": SETTINGS.describe(), "used_when_not_set": STARTER}
        settings, runtime = SETTINGS.build(step_config, options, starter=STARTER)
        file = require_input(input_file)
        cleaning, plugins = _read_cleaning(cleaned_with) if cleaned_with else ({}, PluginsConfig())
        if output_dir:
            folder = check_output_dir(output_dir, STEP)
            protect_inputs([file], [folder / RESULT_FILE, folder / MANIFEST_FILE])
            _protect_run(folder)
        if check:
            return check_input(file, settings, runtime)
        return classify(file, settings, runtime, output_dir, cleaning, plugins)

    run_step(STEP, as_json, work)


def check_input(input_file: str, settings: ClassificationConfig, runtime: RuntimeConfig) -> dict[str, Any]:
    from yamelias.classification.pipeline import plan_classification
    from yamelias.core.io import read_input_file

    data = read_input_file(input_file)
    plan = plan_classification(data, settings, runtime)
    names = plan.split.label_encoder.classes_
    train, test = ([int((part == i).sum()) for i in range(len(names))] for part in (plan.split.y_train, plan.split.y_test))
    return {
        "labels": [
            {"label": str(name), "train": train[i], "test": test[i]} for i, name in enumerate(names)
        ],
        "too_small": plan.split.dropped_classes,
        "text_from": [name for name in (settings.title_column, settings.content_column) if name in data],
        "rows_without_label": int(data[settings.label_column].isna().sum()),
        "models": [{"model": spec.slug, "class": settings.models[spec.model_id].class_name} for spec in plan.specs],
    }


def classify(
    input_file: str,
    settings: ClassificationConfig,
    runtime: RuntimeConfig,
    output_dir: str | None,
    cleaning: dict[str, Any],
    plugins: PluginsConfig,
) -> dict[str, Any]:
    from yamelias.classification.pipeline import run_classification
    from yamelias.core.io import read_input_file
    from yamelias.core.manifest import sha256_file, write_manifest
    from yamelias.report.classification import render_classification_report

    folder = require_output_dir(output_dir, STEP)
    result = run_classification(read_input_file(input_file), settings, runtime, output_dir=folder)
    models = result.saved_models()
    manifest = write_manifest(  # yamelias predict needs it: it holds the labels and the SHA-256 of each model
        folder,
        config=PipelineConfig(classification=settings, runtime=runtime, plugins=plugins),
        input_hash=sha256_file(input_file),
        artifacts={name: info["sha256"] for name, info in models.items()},
        model_metadata={"label_classes": result.label_classes, **cleaning},
    )
    scores = ["cv_best_score", "test_f1_macro", "test_accuracy"]
    rows = result.results_df
    rows = rows.assign(model=(rows["vectorizer"] + "_" + rows["model_id"]).str.replace(" ", "_"))
    ensembles = result.ensemble_result.results_df if result.ensemble_result else None
    return {
        "best_model": result.best_model_slug,
        "labels": result.label_classes,
        "too_small": result.dropped_classes,
        "models": rows[["model", *scores]].to_dict("records"),
        **({} if ensembles is None else {"ensembles": ensembles.filter(["ensemble_id", *scores]).to_dict("records")}),
        "files": {
            "results": str(folder / RESULT_FILE),
            "settings": str(SETTINGS.save(folder, settings, runtime)),
            "manifest": str(manifest),
            "report": str(render_classification_report(result, settings, runtime.random_state, folder)),
            **{name: info["path"] for name, info in models.items()},
        },
    }


def _read_cleaning(path: str) -> tuple[dict[str, Any], PluginsConfig]:
    from yamelias.preprocessing.registry import cleaning_metadata

    cleaned = validate_settings(PreprocessingConfig, read_section(path, "preprocessing"), origin="preprocessing")
    plugins = validate_settings(PluginsConfig, read_section(path, "plugins", required=False), origin="plugins")
    first, *others = [cleaning_metadata(dataset) for dataset in cleaned.datasets] or [None]
    if first is None or any(other != first for other in others):
        raise ConfigError(
            code="YAM-CFG-012",
            origin="--cleaned-with",
            cause="Its datasets were cleaned in different ways." if first else "It lists no datasets.",
            hint="Use the settings.yml that yamelias-preprocess saved next to the corpus.",
        )
    return first, plugins


def _protect_run(folder: Path) -> None:
    """Refuse to write among the models of a pipeline run: they could not be verified any more."""
    found = any((folder / name).exists() for name in (MANIFEST_FILE, RESULT_FILE)) or any(folder.glob("*.joblib"))
    if found and not (folder / SETTINGS_FILE).exists():
        raise ConfigError(
            code="YAM-CFG-012",
            origin="--output-dir",
            cause=f"'{folder}' holds the results of a pipeline run.",
            hint="Choose another folder.",
        )
