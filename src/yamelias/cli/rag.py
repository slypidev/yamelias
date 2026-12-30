"""``yamelias-rag``: build a searchable index from a file and test it, without a pipeline."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import click

from yamelias.cli.step_command import (
    StepCommand,
    StepSettings,
    check_output_dir,
    protect_inputs,
    protect_run,
    require_input,
    require_output_dir,
    run_step,
    step_options,
)
from yamelias.core.config import RAGConfig, RuntimeConfig

STEP = "rag"
SETTINGS = StepSettings(STEP, RAGConfig, runtime=frozenset({"random_state", "device"}))
RESULTS = ("rag_eval_results.csv", "rag_meta.json", "index")
# Times change in every run: they are in rag_meta.json and in the report.
QUALITY = (
    "mean_recall_at_k", "mean_hit_at_1", "mean_mrr", "mean_keyword_hit_rate", "mean_reference_f1", "mean_groundedness",
)  # fmt: skip


@click.command("yamelias-rag", cls=StepCommand, step=STEP)
@click.option("--input", "input_file", type=click.Path(), help="CSV, Excel, JSON or Parquet file, such as the corpus of yamelias-preprocess.")
@step_options
def rag_cli(
    input_file: str | None,
    output_dir: str | None,
    step_config: str | None,
    options: tuple[str, ...],
    check: bool,
    describe: bool,
    as_json: bool,
) -> None:
    """Build a searchable index from a file and test it. Works alone: no pipeline YAML needed.

    \b
    Build the index (needs a text column):
      yamelias-rag --input corpus.parquet --output-dir search --set retrieval.mode=hybrid
    Then ask it:
      yamelias rag query --index search/index --mode hybrid --question "What happened?"

    Without questions of your own (evaluation.queries), it tests itself with titles from the file.
    """

    def work() -> dict[str, Any]:
        if describe:
            return {"options": SETTINGS.describe()}
        settings, runtime = SETTINGS.build(step_config, options)
        file = require_input(input_file)
        if output_dir:
            folder = check_output_dir(output_dir, STEP)
            protect_run(folder, ("manifest.json", *RESULTS))
            protect_inputs([file, *_models_in_use(settings)], [folder / name for name in RESULTS])
        if check:
            return check_input(file, settings, runtime)
        return build_index(file, settings, runtime, output_dir)

    run_step(STEP, as_json, work)


def _models_in_use(settings: RAGConfig) -> list[str]:
    embedding, reranker, generator = settings.embedding, settings.retrieval.reranker, settings.generator
    used = (
        (embedding.model_name, embedding.backend == "sentence_transformers"),
        (reranker.model_name, reranker.enabled),
        (generator.model_name, generator.backend == "hf_local"),
    )
    return [name for name, in_use in used if in_use]


def check_input(input_file: str, settings: RAGConfig, runtime: RuntimeConfig) -> dict[str, Any]:
    from yamelias.core.io import read_input_file
    from yamelias.rag.plan import plan_rag

    data = read_input_file(input_file)
    plan = plan_rag(data, settings, runtime)
    documents = {chunk.doc_id for chunk in plan.chunks}
    expected = {name for query in plan.queries for name in query.expected_doc_ids}
    return {
        **_describe_index(plan.chunk_stats),
        "text_from": [name for name in (settings.title_column, settings.content_column) if name in data],
        "questions": len(plan.queries),
        "questions_from": plan.eval_source,
        "expected_but_not_found": sorted(expected - documents),
    }


def build_index(
    input_file: str, settings: RAGConfig, runtime: RuntimeConfig, output_dir: str | None
) -> dict[str, Any]:
    from yamelias.core.io import read_input_file
    from yamelias.rag.pipeline import run_rag_pipeline
    from yamelias.report.rag import render_rag_report

    folder = require_output_dir(output_dir, STEP)
    result = run_rag_pipeline(read_input_file(input_file), settings, runtime, output_dir=folder)
    return {
        **_describe_index(result.chunk_stats),
        "device": result.metrics["device_used"],
        "questions": result.metrics["evaluated_queries"],
        "questions_from": result.eval_source,
        "scores": {name: result.metrics[name] for name in QUALITY if result.metrics[name] is not None},
        "files": {
            "settings": str(SETTINGS.save(folder, settings, runtime)),
            "report": str(render_rag_report(result, folder)),
            **{name: str(Path(info["path"])) for name, info in result.artifacts.items()},
        },
    }


def _describe_index(stats: dict[str, Any]) -> dict[str, Any]:
    return {
        "documents": stats["indexed_documents"],
        "without_text": stats["skipped_empty_documents"],
        "pieces": stats["total_chunks"],
    }
