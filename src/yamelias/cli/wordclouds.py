"""``yamelias-wordclouds``: draw the most used words of a file, without a pipeline."""

from __future__ import annotations

from typing import Any

import click

from yamelias.cli.step_command import (
    StepCommand,
    StepSettings,
    check_output_dir,
    protect_run,
    require_input,
    require_output_dir,
    run_step,
    step_options,
)
from yamelias.core.config import RuntimeConfig, WordcloudConfig
from yamelias.core.errors import DataError

STEP = "wordclouds"
SETTINGS = StepSettings(STEP, WordcloudConfig, runtime=frozenset({"random_state"}))


@click.command("yamelias-wordclouds", cls=StepCommand, step=STEP)
@click.option("--input", "input_file", type=click.Path(), help="CSV, Excel, JSON or Parquet file, such as the corpus of yamelias-preprocess.")
@step_options
def wordclouds_cli(
    input_file: str | None,
    output_dir: str | None,
    step_config: str | None,
    options: tuple[str, ...],
    check: bool,
    describe: bool,
    as_json: bool,
) -> None:
    """Draw the most used words of a file and of each label. Works alone: no pipeline YAML needed.

    \b
    Examples:
      yamelias-wordclouds --input corpus.parquet --output-dir clouds
      yamelias-wordclouds --input posts.csv --output-dir clouds \\
        --set text_column=text --set per_label=false

    It counts every word, so remove words like "the" first with yamelias-preprocess.
    """

    def work() -> dict[str, Any]:
        if describe:
            return {"options": SETTINGS.describe()}
        settings, runtime = SETTINGS.build(step_config, options)
        file = require_input(input_file)
        if output_dir:
            protect_run(check_output_dir(output_dir, STEP), ("manifest.json", "wordcloud_*.png"))
        if check:
            return check_input(file, settings, runtime)
        return draw(file, settings, runtime, output_dir)

    run_step(STEP, as_json, work)


def check_input(input_file: str, settings: WordcloudConfig, runtime: RuntimeConfig) -> dict[str, Any]:
    from yamelias.core.io import read_input_file
    from yamelias.report.wordclouds import check_drawing, count_words

    data = read_input_file(input_file)
    clouds = count_words(data, settings)
    if not clouds:
        raise _nothing_to_draw()
    check_drawing(clouds, settings, random_state=runtime.random_state)
    missing = int(data[settings.label_column].isna().sum()) if settings.per_label else 0
    return {
        "clouds": [_describe(cloud.name, cloud.label, cloud.frequencies.most_common(10)) for cloud in clouds],
        "rows_without_label": missing,
    }


def draw(
    input_file: str, settings: WordcloudConfig, runtime: RuntimeConfig, output_dir: str | None
) -> dict[str, Any]:
    from yamelias.core.io import read_input_file
    from yamelias.report.wordclouds import generate_wordclouds, render_wordclouds_report

    folder = require_output_dir(output_dir, STEP)
    data = read_input_file(input_file)
    clouds = generate_wordclouds(data, settings, output_dir=folder, random_state=runtime.random_state)
    if not clouds:
        raise _nothing_to_draw()
    return {
        "clouds": [_describe(cloud.name, cloud.label, cloud.top_terms) for cloud in clouds],
        "files": {
            "settings": str(SETTINGS.save(folder, settings, runtime)),
            "report": str(render_wordclouds_report(clouds, folder)),
            **{cloud.name: str(cloud.image_path) for cloud in clouds},
        },
    }


def _describe(name: str, label: str, top_words: list[tuple[str, int]]) -> dict[str, Any]:
    return {"name": name, "label": label, "top_words": dict(top_words)}


def _nothing_to_draw() -> DataError:
    return DataError(
        code="YAM-DAT-010",
        origin=STEP,
        cause="There is nothing to draw: no words were found.",
        hint="Check text_column, and that corpus_wide or per_label is true.",
    )
