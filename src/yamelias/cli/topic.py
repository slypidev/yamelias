"""``yamelias-topic``: find the topics of each label in a text file, without a pipeline."""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any

import click

from yamelias.cli.step_command import (
    StepCommand,
    check_output_dir,
    json_text,
    parse_options,
    protect_inputs,
    read_section,
    require_output_dir,
    run_step,
    save_settings,
    set_option,
    step_options,
)
from yamelias.core.config import RuntimeConfig, TopicModelingConfig
from yamelias.core.errors import ConfigError, DataError
from yamelias.core.options import describe_options, validate_settings

STEP = "topic_modeling"
RUNTIME = {"n_jobs", "random_state"}  # the only options of the runtime section that change this step
# Accepted in a pipeline, but they change nothing in this step.
NO_EFFECT = {
    "title_column",
    "options.lda_model_rush",
    *(f"runtime.{name}" for name in set(RuntimeConfig.model_fields) - RUNTIME),
}
RESULT_FILE = "topics.json"


@click.command("yamelias-topic", cls=StepCommand, step=STEP)
@click.option("--input", "input_file", type=click.Path(), help="CSV, Excel, JSON or Parquet file, such as the corpus of yamelias-preprocess.")
@step_options
def topic_cli(
    input_file: str | None,
    output_dir: str | None,
    step_config: str | None,
    options: tuple[str, ...],
    check: bool,
    describe: bool,
    as_json: bool,
) -> None:
    """Find the topics of each label in a text file. Works alone: no pipeline YAML needed.

    \b
    Example:
      yamelias-topic --input corpus.parquet --output-dir topics \\
        --set engine=nmf --set options.lda_model_rush_topic_range=[3,5,8]

    The text should be clean already, for example with yamelias-preprocess.
    """

    def work() -> dict[str, Any]:
        if describe:
            return {"options": list_options()}
        settings, runtime = build_settings(step_config, options)
        if not input_file:
            raise ConfigError(
                code="YAM-CFG-012", origin="--input", cause="Missing --input.", hint="Add --input FILE."
            )
        if output_dir:
            protect_inputs([input_file], check_output_dir(output_dir) / RESULT_FILE)
        if check:
            return check_input(input_file, settings, runtime)
        return find_topics(input_file, settings, runtime, output_dir)

    run_step(STEP, as_json, work)


def list_options() -> list[dict[str, Any]]:
    options = [
        *describe_options(TopicModelingConfig, skip={"enabled"}),
        *describe_options(RuntimeConfig, prefix="runtime."),
    ]
    return [option for option in options if option["option"] not in NO_EFFECT]


def build_settings(
    step_config: str | None, options: tuple[str, ...]
) -> tuple[TopicModelingConfig, RuntimeConfig]:
    section = read_section(step_config, STEP) if step_config else {}
    runtime = read_section(step_config, "runtime", required=False) if step_config else {}
    section["enabled"] = True
    for path, value in parse_options(options, fixed={"enabled", *NO_EFFECT}):
        in_runtime = path.startswith("runtime.")
        set_option(runtime if in_runtime else section, path.removeprefix("runtime."), value)
    return (
        validate_settings(TopicModelingConfig, section, origin=STEP),
        validate_settings(RuntimeConfig, runtime, origin="runtime"),
    )


def check_input(input_file: str, settings: TopicModelingConfig, runtime: RuntimeConfig) -> dict[str, Any]:
    from yamelias.core.io import read_input_file
    from yamelias.topic.pipeline import check_tokenizer, select_documents

    data = read_input_file(input_file)
    documents, too_small = select_documents(data, settings, runtime.random_state)
    check_tokenizer()
    has_text = documents[settings.content_column].fillna("").astype(str).str.strip().ne("")
    sizes = documents.loc[has_text, settings.label_column].astype(str).value_counts().sort_index()
    # NMF cannot find more topics than documents; LDA can.
    needed = min(settings.options.lda_model_rush_topic_range) if settings.engine == "nmf" else 1
    if sizes.empty or sizes.max() < needed:
        found = {**sizes.to_dict(), **too_small}
        raise _nothing_to_model(f"no label has enough documents with text. Found: {found or 'none'}.")
    return {
        "labels": [{"label": str(label), "documents": int(size)} for label, size in sizes.items()],
        "too_small": too_small,
        "rows_without_label": int(data[settings.label_column].isna().sum()),
    }


def find_topics(
    input_file: str, settings: TopicModelingConfig, runtime: RuntimeConfig, output_dir: str | None
) -> dict[str, Any]:
    from yamelias.core.io import read_input_file
    from yamelias.report.topic import render_topic_report
    from yamelias.topic.pipeline import run_topic_modeling

    folder = require_output_dir(output_dir)
    summaries = run_topic_modeling(read_input_file(input_file), settings, runtime)
    if all(summary.skipped_reason for summary in summaries):
        reasons = "; ".join(f"{summary.label}: {summary.skipped_reason}" for summary in summaries)
        raise _nothing_to_model(reasons or "the file has no labelled documents.")
    labels = [_describe_label(summary) for summary in summaries]
    topics_path = folder / RESULT_FILE
    topics_path.write_text(json_text(labels), encoding="utf-8")
    sections = {
        STEP: settings.model_dump(mode="json"),
        "runtime": runtime.model_dump(mode="json", include=RUNTIME),
    }
    return {
        "labels": [
            {key: label[key] for key in ("label", "best_num_topics", "coherence", "warning", "skipped")}
            for label in labels
        ],
        "topics": [
            {"label": label["label"], "topic": number, "words": " ".join(words)}
            for label in labels
            for number, words in enumerate(label["topics"])
        ],
        "files": _paths(
            topics=topics_path,
            settings=save_settings(folder, sections),
            report=render_topic_report(summaries, folder),
        ),
    }


def _paths(**files: Path) -> dict[str, str]:
    return {name: str(path) for name, path in files.items()}


def _describe_label(summary: Any) -> dict[str, Any]:
    """Turn the result of one label into plain values. Terms look like ``0.12*"word" + 0.08*"other"``."""
    return {
        "label": summary.label,
        "engine": summary.engine,
        "best_num_topics": summary.best_num_topics,
        "coherence": summary.best_coherence,
        "topics": [re.findall(r'\*"(.*?)"(?= \+ |$)', terms) for _, terms in summary.top_terms],
        "trials": summary.trials,
        "warning": summary.warning_note,
        "skipped": summary.skipped_reason,
    }


def _nothing_to_model(cause: str) -> DataError:
    return DataError(
        code="YAM-DAT-010",
        origin=STEP,
        cause=f"There is nothing to model: {cause}",
        hint="Check content_column, label_column and min_class_samples, or add more documents.",
    )
