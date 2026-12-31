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


def render_llm_report(
    result: Any,
    config: LLMConfig,
    output_dir: str | Path,
    *,
    redact_samples: bool = False,
) -> Path:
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
    _add_training_setup(report, config)
    report.add_section(LABEL, "Full Metrics & Config Summary", collapsed=True)
    report.add_table(
        LABEL,
        "Full Metrics & Config Summary",
        columns=["metric", "value"],
        rows=[{"metric": name, "value": str(value)} for name, value in result.metrics.items()],
    )
    if result.prompt_benchmark is not None:
        _add_prompt_benchmark(report, result.prompt_benchmark, redact_samples=redact_samples)
    if result.metrics.get("task") != "instruction_sft":
        _add_failures(report, result.failures_df, redact_samples=redact_samples)
    html_path, _ = report.render()
    return html_path


def _add_training_setup(report: ReportEngine, config: LLMConfig) -> None:
    """Show the preset, the weights that were trained and the switches, with their final values."""
    title, preset = "Training Setup", config.preset_info()
    note = "Preset: none"
    if preset:
        changed = ", ".join(preset["preset_overrides"])
        note = f"Preset: {preset['preset']} ({preset['preset_version']})" + (f" · Changed: {changed}" if changed else "")
    report.add_section(LABEL, title, description=note, collapsed=True)
    saved = config.model_dump(mode="json")
    names = (
        "epochs", "batch_size", "gradient_accumulation_steps", "learning_rate", "max_length", "optimizer", "lr_scheduler",
        "neftune_noise_alpha", "label_smoothing", "gradient_checkpointing", "use_liger_kernel", "torch_compile",
    )  # fmt: skip
    values = {name: saved[name] for name in names}
    groups = {"update": {"method": config.update_method} | saved.get("update", {}), "early_stopping": saved["early_stopping"]}
    if config.update_method == "lora":
        groups["lora"] = saved["lora"]
    values |= {f"{group}.{name}": value for group, options in groups.items() for name, value in options.items()}
    report.add_table(
        LABEL,
        title,
        columns=["setting", "value"],
        rows=[{"setting": name, "value": str(value)} for name, value in values.items()],
    )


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


def _add_prompt_benchmark(report: ReportEngine, benchmark: Any, *, redact_samples: bool = False) -> None:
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
    chart_df = (
        comparison.drop(
            columns=[
                c
                for c in comparison.columns
                if c == "prompt" or "response" in c or "output" in c or "text" in c
            ]
        )
        if redact_samples
        else comparison
    )
    report.add_plotly(label, title, build_llm_prompt_benchmark_score_chart(chart_df))
    report.add_plotly(label, title, build_llm_prompt_benchmark_speed_chart(chart_df))
    report.add_section(label, "Side-by-Side Prompt Outputs")
    if redact_samples:
        report.add_text(label, "Side-by-Side Prompt Outputs", "Prompt text and outputs redacted (redact_samples=true).")
    else:
        report.add_df_as_table(label, "Side-by-Side Prompt Outputs", comparison, max_rows=100)


def _base_and_tuned(summary: dict[str, Any], name: str) -> tuple[float, float] | None:
    base, tuned = summary.get(f"base_{name}"), summary.get(f"tuned_{name}")
    return None if base is None or tuned is None else (float(base), float(tuned))


def _add_failures(report: ReportEngine, failures: pd.DataFrame, *, redact_samples: bool = False) -> None:
    label = "Failure Analysis"
    report.add_label(label, hide_label_badge=True)
    if failures.empty:
        report.add_section(label, "Error Summary")
        report.add_text(label, "Error Summary", "Zero misclassifications recorded on the held-out test set.")
    elif redact_samples:
        report.add_section(label, "Misclassified Examples")
        report.add_text(
            label,
            "Misclassified Examples",
            f"Raw misclassified sample texts redacted ({len(failures)} row(s), redact_samples=true).",
        )
    else:
        report.add_section(label, "Misclassified Examples")
        report.add_df_as_table(label, "Misclassified Examples", failures, max_rows=100)


def _standalone_prompt_cards(metrics: dict[str, Any]) -> list[dict[str, Any]]:
    cards: list[dict[str, Any]] = []
    if (rates := _base_and_tuned(metrics, "pass_rate")) is not None:
        delta_pr = float(metrics.get("pass_rate_delta", 0.0))
        cards.append(
            {
                "label": "Pass Rate (Base → Tuned)",
                "value": f"{rates[0] * 100:.1f}% → {rates[1] * 100:.1f}%",
                "delta": f"{delta_pr * 100:+.1f} pp",
                "tone": "pos" if delta_pr >= 0 else "neg",
            }
        )
    elif (pr := metrics.get("tuned_pass_rate", metrics.get("base_pass_rate"))) is not None:
        cards.append({"label": "Pass Rate", "value": f"{float(pr) * 100:.1f}%", "tone": "pos"})

    if (scores := _base_and_tuned(metrics, "mean_score")) is not None:
        delta_s = float(metrics.get("score_delta", 0.0))
        cards.append(
            {
                "label": "Mean Quality Score",
                "value": f"{scores[0]:.3f} → {scores[1]:.3f}",
                "delta": f"{delta_s:+.3f}",
                "tone": "pos" if delta_s >= 0 else "neg",
            }
        )
    elif (sc := metrics.get("tuned_mean_score", metrics.get("base_mean_score"))) is not None:
        cards.append({"label": "Mean Quality Score", "value": f"{float(sc):.3f}"})

    if (speeds := _base_and_tuned(metrics, "mean_decode_tok_s")) is not None:
        cards.append({"label": "Decode Speed (tok/s)", "value": f"{speeds[0]:.1f} → {speeds[1]:.1f}", "delta": "Base → Tuned"})
    elif (tps := metrics.get("tuned_mean_decode_tok_s", metrics.get("base_mean_decode_tok_s"))) is not None:
        cards.append({"label": "Decode Speed", "value": f"{float(tps):.1f} tok/s"})

    peak_vram = metrics.get("tuned_peak_vram_mb", metrics.get("base_peak_vram_mb"))
    if peak_vram is not None:
        cards.append({"label": "Peak GPU VRAM", "value": f"{float(peak_vram):.1f} MB"})
    return cards


def render_prompt_benchmark_report(
    bench_summary: Any,
    *,
    output_dir: str | Path,
    title: str = "LLM Prompt & Code Benchmark Report",
) -> tuple[Path, Path]:
    """Render standalone autoescaped HTML + JSON report for Base-vs-Tuned prompt benchmarks."""
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    m = bench_summary.summary_metrics
    rep = ReportEngine(title=title, output_dir=out_dir)
    rep.add_label("Prompt Benchmark", hide_label_badge=True)

    variants_str = " vs ".join(str(v) for v in m.get("variants_evaluated", []))
    rep.add_section(
        "Prompt Benchmark",
        "Base vs. Fine-Tuned Summary",
        description=f"Model: {m.get('base_model') or 'n/a'} · Variants: {variants_str} · Prompts: {m.get('prompts_evaluated', 0)}",
    )
    if cards := _standalone_prompt_cards(m):
        rep.add_metrics("Prompt Benchmark", "Base vs. Fine-Tuned Summary", cards)

    comp_df = bench_summary.comparison_df
    if not comp_df.empty:
        if (score_fig := build_llm_prompt_benchmark_score_chart(comp_df)) is not None:
            rep.add_section("Prompt Benchmark", "Quality Score Comparison")
            rep.add_plotly("Prompt Benchmark", "Quality Score Comparison", score_fig)
        if (speed_fig := build_llm_prompt_benchmark_speed_chart(comp_df)) is not None:
            rep.add_section("Prompt Benchmark", "Decode Throughput Comparison")
            rep.add_plotly("Prompt Benchmark", "Decode Throughput Comparison", speed_fig)
        rep.add_label("Prompt Outputs", hide_label_badge=True)
        rep.add_section("Prompt Outputs", "Side-by-Side Responses & Checks")
        rep.add_df_as_table("Prompt Outputs", "Side-by-Side Responses & Checks", comp_df, max_rows=100)
    return rep.render()
