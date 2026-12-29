"""Report of the LLM fine-tuning step, for the YAML runner and the step command."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pandas as pd

from yamelias.core.config import LLMConfig
from yamelias.report.charts import (
    build_interactive_confusion_matrix_chart,
    build_llm_prompt_benchmark_score_chart,
    build_llm_prompt_benchmark_speed_chart,
    build_llm_training_curve_chart,
)
from yamelias.report.engine import ReportEngine

LABEL = "LLM Evaluation"


def render_llm_report(result: Any, config: LLMConfig, output_dir: str | Path) -> Path:
    """Write one HTML report from an ``LLMRunResult``."""
    report = ReportEngine(title="LLM Fine-Tuning Report", output_dir=output_dir)
    report.add_label(LABEL, hide_label_badge=True)
    _add_headline(report, result, config)
    if result.epoch_history:
        report.add_section(LABEL, "Training Loss Curve")
        curve = build_llm_training_curve_chart(result.epoch_history, model_name=config.base_model)
        report.add_plotly(LABEL, "Training Loss Curve", curve)
    if result.confusion_matrix and result.label_classes:
        matrices = {f"llm_{config.mode}": result.confusion_matrix}
        chart = build_interactive_confusion_matrix_chart(matrices, result.label_classes)
        report.add_section(LABEL, "Confusion Matrix")
        report.add_plotly(LABEL, "Confusion Matrix", chart, height=390, title="Held-out Test Confusion Matrix")
    report.add_section(LABEL, "Full Metrics & Config Summary", collapsed=True)
    report.add_table(
        LABEL,
        "Full Metrics & Config Summary",
        columns=["metric", "value"],
        rows=[{"metric": name, "value": str(value)} for name, value in result.metrics.items()],
    )
    if result.prompt_benchmark is not None:
        _add_prompt_benchmark(report, result.prompt_benchmark)
    if result.metrics.get("task") != "instruction_sft":
        _add_failures(report, result.failures_df)
    html_path, _ = report.render()
    return html_path


def _add_headline(report: ReportEngine, result: Any, config: LLMConfig) -> None:
    title, metrics = "Headline Metrics & Efficiency", result.metrics
    report.add_section(
        LABEL,
        title,
        description=f"Task: {metrics.get('task', 'classification')} · Mode: {metrics['mode']} · "
        f"Base model: {metrics['base_model']} · Device: {metrics['device_used']}",
    )
    report.add_metrics(LABEL, title, [*_quality_cards(metrics), *_efficiency_cards(metrics)])
    if result.dropped_classes:
        dropped = ", ".join(f"{name} ({rows})" for name, rows in sorted(result.dropped_classes.items()))
        note = f"Dropped rare class(es) below min_class_samples={config.min_class_samples}: {dropped}."
        report.add_text(LABEL, title, note)
    unparsed = int(metrics.get("unparsed_predictions", 0))
    if unparsed > 0:
        note = f"Unparsed generative predictions: {unparsed} / {int(metrics['test_samples'])} "
        report.add_text(LABEL, title, note + "(counted as misses in macro F1).")


def _quality_cards(metrics: dict[str, Any]) -> list[dict[str, Any]]:
    if metrics.get("task") == "instruction_sft":
        loss, perplexity = metrics.get("eval_loss"), metrics.get("eval_perplexity")
        return [
            {
                "label": "Held-Out Eval Loss",
                "value": f"{float(loss):.4f}" if loss is not None else "n/a",
                "delta": f"Perplexity: {float(perplexity):.2f}" if perplexity is not None else "",
                "tone": "pos",
            }
        ]
    gap = float(metrics.get("f1_gap", 0.0))
    return [
        {"label": "Test F1 Macro", "value": f"{float(metrics['test_f1_macro']):.4f}", "tone": "pos"},
        {
            "label": "Test − Train F1 Gap",
            "value": f"{gap:+.4f}",
            "delta": "Overfit warning" if gap < -0.05 else "Healthy generalization",
            "tone": "neg" if gap < -0.05 else "pos",
        },
    ]


def _efficiency_cards(metrics: dict[str, Any]) -> list[dict[str, Any]]:
    speed = "n/a"
    if metrics.get("decode_tokens_per_sec") is not None:
        speed = f"{metrics['decode_tokens_per_sec']:,.1f} decode tok/s"
    elif metrics.get("eval_subword_tokens_per_sec") is not None:
        speed = f"{metrics['eval_subword_tokens_per_sec']:,.1f} eval tok/s"
    cards = [
        {
            "label": "Trainable Params",
            "value": f"{float(metrics['trainable_pct']):.2f}%",
            "delta": f"{int(metrics['trainable_params']):,} / {int(metrics['total_params']):,}",
        },
        {
            "label": "Subword Throughput",
            "value": speed,
            "delta": f"{float(metrics['predict_ms_per_doc']):.2f} ms/doc",
        },
    ]
    if metrics.get("peak_vram_mb") is not None:
        cards.append({"label": "Peak GPU VRAM", "value": f"{float(metrics['peak_vram_mb']):.1f} MB"})
    return cards


def _add_prompt_benchmark(report: ReportEngine, benchmark: Any) -> None:
    label, title = "Prompt Benchmark", "Base vs. Fine-Tuned Prompt Comparison"
    summary = benchmark.summary_metrics
    variants = " vs ".join(str(name) for name in summary.get("variants_evaluated", []))
    report.add_label(label, hide_label_badge=True)
    report.add_section(
        label, title, description=f"Prompts: {summary.get('prompts_evaluated', 0)} · Variants: {variants}"
    )
    cards = []
    if (rates := _base_and_tuned(summary, "pass_rate")) is not None:
        delta = float(summary.get("pass_rate_delta", 0.0))
        cards.append(
            {
                "label": "Pass Rate (Base → Tuned)",
                "value": f"{rates[0] * 100:.1f}% → {rates[1] * 100:.1f}%",
                "delta": f"{delta * 100:+.1f} pp",
                "tone": "pos" if delta >= 0 else "neg",
            }
        )
    if (scores := _base_and_tuned(summary, "mean_score")) is not None:
        delta = float(summary.get("score_delta", 0.0))
        cards.append(
            {
                "label": "Mean Prompt Score",
                "value": f"{scores[0]:.3f} → {scores[1]:.3f}",
                "delta": f"{delta:+.3f}",
                "tone": "pos" if delta >= 0 else "neg",
            }
        )
    if (speeds := _base_and_tuned(summary, "mean_decode_tok_s")) is not None:
        value = f"{speeds[0]:.1f} → {speeds[1]:.1f}"
        cards.append({"label": "Decode Speed (tok/s)", "value": value, "delta": "Base → Tuned"})
    if cards:
        report.add_metrics(label, title, cards)
    comparison = benchmark.comparison_df
    report.add_plotly(label, title, build_llm_prompt_benchmark_score_chart(comparison))
    report.add_plotly(label, title, build_llm_prompt_benchmark_speed_chart(comparison))
    report.add_section(label, "Side-by-Side Prompt Outputs")
    report.add_df_as_table(label, "Side-by-Side Prompt Outputs", comparison, max_rows=100)


def _base_and_tuned(summary: dict[str, Any], name: str) -> tuple[float, float] | None:
    base, tuned = summary.get(f"base_{name}"), summary.get(f"tuned_{name}")
    return None if base is None or tuned is None else (float(base), float(tuned))


def _add_failures(report: ReportEngine, failures: pd.DataFrame) -> None:
    label = "Failure Analysis"
    report.add_label(label, hide_label_badge=True)
    if failures.empty:
        report.add_section(label, "Error Summary")
        report.add_text(label, "Error Summary", "Zero misclassifications recorded on the held-out test set.")
    else:
        report.add_section(label, "Misclassified Examples")
        report.add_df_as_table(label, "Misclassified Examples", failures, max_rows=100)
