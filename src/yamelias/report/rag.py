"""Report of the RAG step, for the YAML runner and the step command."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from yamelias.report.charts import (
    build_rag_latency_breakdown_chart,
    build_rag_retrieval_scores_chart,
)
from yamelias.report.engine import ReportEngine

LABEL = "RAG Evaluation"
OVERVIEW = "Index & Retrieval Overview"
QUESTION_COLUMNS = (
    "query_id", "question", "top_doc_id", "top_score", "recall_at_k", "mrr", "groundedness",
    "retrieval_ms", "generation_ms", "answer",
)  # fmt: skip


def render_rag_report(result: Any, output_dir: str | Path, *, redact_samples: bool = False) -> Path:
    """Write one HTML report from a ``RAGRunResult``."""
    m = result.metrics
    report = ReportEngine(title="RAG Evaluation Report", output_dir=output_dir)
    report.add_label(LABEL, hide_label_badge=True)
    report.add_section(
        LABEL,
        OVERVIEW,
        description=(
            f"Embedder: {m['embedding_backend']} ({m['embedding_model']}) · "
            f"Store: {m['vector_store_backend']} · Retrieval: {m['retrieval_mode']} (top_k={m['top_k']}) · "
            f"Generator: {m['generator_backend']}"
        ),
    )
    report.add_metrics(LABEL, OVERVIEW, _cards(m))
    if result.eval_source == "auto_self_retrieval":
        report.add_text(
            LABEL,
            OVERVIEW,
            "Evaluation used automatic self-retrieval probes sampled from corpus titles/excerpts "
            "(provide rag.evaluation.queries in YAML for human-curated QA evaluation).",
        )
    elif result.eval_source == "none":
        report.add_text(LABEL, OVERVIEW, "RAG index built successfully with evaluation disabled (0 queries evaluated).")
    _add_questions(report, result.query_results_df, redact_samples=redact_samples)
    details = "Full Metrics & Chunking Summary"
    report.add_section(LABEL, details, collapsed=True)
    rows = [{"metric": name, "value": str(value)} for name, value in m.items()]
    report.add_table(LABEL, details, columns=["metric", "value"], rows=rows)
    return report.render()[0]


def _cards(m: dict[str, Any]) -> list[dict[str, Any]]:
    def show(name: str, spec: str = ".3f", unit: str = "") -> str:
        return "n/a" if m.get(name) is None else f"{float(m[name]):{spec}}{unit}"

    def tone(name: str) -> str:
        return "pos" if (m.get(name) or 0.0) >= 0.7 else "neutral"

    cards = [
        {
            "label": "Indexed Chunks",
            "value": f"{int(m['total_chunks']):,}",
            "delta": f"{int(m['indexed_documents']):,} docs · {float(m['chunks_per_sec']):,.1f} chunks/s",
        },
        {
            "label": "Mean Recall@K",
            "value": show("mean_recall_at_k"),
            "delta": f"MRR: {show('mean_mrr')}",
            "tone": tone("mean_recall_at_k"),
        },
        {
            "label": "Groundedness",
            "value": show("mean_groundedness"),
            "delta": f"{int(m['evaluated_queries'])} queries ({m['eval_source']})",
            "tone": tone("mean_groundedness"),
        },
        {
            "label": "Mean Latency",
            "value": f"{show('mean_retrieval_ms', '.2f', ' ms')} / {show('mean_generation_ms', '.2f', ' ms')}",
            "delta": "Retrieval / Generation",
        },
    ]
    if m.get("mean_decode_tokens_per_sec") is not None:
        speed = show("mean_decode_tokens_per_sec", ",.1f", " tok/s")
        cards.append({"label": "Decode Throughput", "value": speed, "delta": str(m["generator_model"])})
    return cards


def _add_questions(report: ReportEngine, questions: Any, *, redact_samples: bool = False) -> None:
    if questions.empty:
        return
    chart_df = (
        questions.drop(columns=[c for c in ("question", "answer") if c in questions.columns])
        if redact_samples
        else questions
    )
    for section, build in (
        ("Retrieval Quality & Groundedness", build_rag_retrieval_scores_chart),
        ("Latency Breakdown", build_rag_latency_breakdown_chart),
    ):
        figure = build(chart_df)
        if figure is not None:
            report.add_section(LABEL, section)
            report.add_plotly(LABEL, section, figure)
    diagnostics, section = "Query Diagnostics", "Per-Query Results & Generated Answers"
    report.add_label(diagnostics, hide_label_badge=True)
    report.add_section(diagnostics, section)
    if redact_samples:
        redacted_cols = [
            name for name in QUESTION_COLUMNS if name in questions.columns and name not in {"question", "answer"}
        ]
        report.add_text(diagnostics, section, "Query text and generated answers redacted (redact_samples=true).")
        if redacted_cols:
            report.add_df_as_table(diagnostics, section, questions[redacted_cols], max_rows=100)
        return
    columns = [name for name in QUESTION_COLUMNS if name in questions.columns]
    report.add_df_as_table(diagnostics, section, questions[columns], max_rows=100)
