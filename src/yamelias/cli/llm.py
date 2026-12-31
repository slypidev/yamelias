"""``yamelias-llm``: fine-tune a language model on a file, without a pipeline."""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import click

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
from yamelias.core.config import LLMConfig, RuntimeConfig

STEP = "llm"
SETTINGS = StepSettings(
    STEP,
    LLMConfig,
    runtime=frozenset({"random_state", "device"}),
    no_effect=frozenset({"qlora.load_in_4bit"}),  # false is always refused
)
RESULTS = ("llm_metrics.csv", "llm_meta.json", "adapter", "prompt_benchmark")
# Speeds and times change in every run: they are in llm_metrics.csv and in the report.
QUALITY = (
    "test_f1_macro", "test_accuracy", "f1_gap", "unparsed_predictions", "eval_loss", "eval_perplexity",
    "prompt_bench_base_pass_rate", "prompt_bench_tuned_pass_rate", "prompt_bench_score_delta",
)  # fmt: skip


@click.command("yamelias-llm", cls=StepCommand, step=STEP)
@click.option("--input", "input_file", type=click.Path(), help="CSV, Excel, JSON or Parquet file, such as the corpus of yamelias-preprocess.")
@step_options
def llm_cli(
    input_file: str | None,
    output_dir: str | None,
    step_config: str | None,
    options: tuple[str, ...],
    check: bool,
    describe: bool,
    as_json: bool,
) -> None:
    """Fine-tune a language model on a file. Works alone: no pipeline YAML needed.

    \b
    Learn to classify texts (needs a text column and a label column):
      yamelias-llm --input corpus.parquet --output-dir tuned
    Learn to answer (needs a question column and an answer column):
      yamelias-llm --input qa.csv --output-dir tuned --set task=instruction_sft \\
        --set mode=causal_lora --set base_model=Qwen/Qwen2.5-0.5B-Instruct \\
        --set content_column=question --set target_column=answer

    A pipeline with llm.data needs no --input. With both, --input is read, using the columns of llm.data.

    The first run downloads the base model from Hugging Face. Without a GPU, use a small model and few rows.
    """

    def work() -> dict[str, Any]:
        if describe:
            return {"options": SETTINGS.describe()}
        settings, runtime = SETTINGS.build(step_config, options)
        if settings.data is None:
            file = require_input(input_file)
        else:
            file = input_file or settings.data.file
            # The saved settings must name the file that was really used.
            settings = settings.model_copy(update={"data": settings.data.model_copy(update={"file": file})})
        if output_dir:
            folder = check_output_dir(output_dir, STEP)
            protect_run(folder, ("manifest.json", *RESULTS))
            protect_inputs([file, settings.base_model], [folder / name for name in RESULTS])
        if check:
            return check_input(file, settings, runtime)
        return fine_tune(file, settings, runtime, output_dir)

    run_step(STEP, as_json, work)


def describe_training(settings: LLMConfig) -> dict[str, Any]:
    return {**settings.preset_info(), "update": settings.update_method, "lora_variant": settings.lora_variant}


def check_input(input_file: str, settings: LLMConfig, runtime: RuntimeConfig) -> dict[str, Any]:
    from yamelias.core.io import read_input_file
    from yamelias.llm.pipeline import plan_llm

    data = read_input_file(input_file)
    settings = settings.with_data_columns()
    plan = plan_llm(data, settings, runtime)
    if plan.split is None:
        train, test = len(plan.train_pairs), len(plan.eval_pairs)
        found: dict[str, Any] = {}
    else:
        train, test = len(plan.split.x_train), len(plan.split.x_test)
        found = {
            "labels": describe_split(plan.split),
            "too_small": plan.split.dropped_classes,
            "text_from": [name for name in (settings.title_column, settings.content_column) if name in data],
            "rows_without_label": int(data[settings.label_column].isna().sum()),
        }
    batch = settings.batch_size * settings.gradient_accumulation_steps
    train -= plan.validation_samples
    if plan.validation_samples:  # with early stopping, training_steps is the most that can be needed
        found["validation_rows"] = plan.validation_samples
    return {
        "base_model": settings.base_model,
        **describe_training(settings),
        "device": plan.device,
        "train_rows": train,
        "test_rows": test,
        "training_steps": math.ceil(math.ceil(train / batch) * settings.epochs),
        **found,
    }


def fine_tune(
    input_file: str, settings: LLMConfig, runtime: RuntimeConfig, output_dir: str | None
) -> dict[str, Any]:
    from yamelias.core.io import read_input_file
    from yamelias.llm.pipeline import run_llm_finetuning
    from yamelias.report.llm import render_llm_report

    folder = require_output_dir(output_dir, STEP)
    result = run_llm_finetuning(read_input_file(input_file), settings, runtime, output_dir=folder)
    return {
        "base_model": settings.base_model,
        **describe_training(settings),
        "device": result.metrics["device_used"],
        "labels": result.label_classes,
        "too_small": result.dropped_classes,
        "scores": {name: result.metrics[name] for name in QUALITY if name in result.metrics},
        "files": {
            "settings": str(SETTINGS.save(folder, settings, runtime)),
            "report": str(render_llm_report(result, settings, folder)),
            **{name: str(Path(info["path"])) for name, info in result.artifacts.items()},
        },
    }
