"""Report of the classification step, for the YAML runner and the step command."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pandas as pd

from yamelias.core.config import ClassificationConfig
from yamelias.report.charts import (
    build_classification_comparison_chart,
    build_efficiency_scatter_chart,
    build_ensemble_tournament_chart,
    build_fails_per_model_chart,
    build_failures_per_text_dist_chart,
    build_interactive_confusion_matrix_chart,
    build_overfitting_gap_chart,
    build_train_vs_test_f1_chart,
    summarize_hardest_texts,
)
from yamelias.report.engine import ReportEngine


def render_classification_report(
    result: Any,
    config: ClassificationConfig,
    random_state: int,
    output_dir: str | Path,
    *,
    redact_samples: bool = False,
) -> Path:
    """Write one HTML report from a ``ClassificationRunResult``."""
    report = ReportEngine(title="Classification Report", output_dir=output_dir)
    report.add_label("Model Performance", hide_label_badge=True)
    if not result.results_df.empty:
        _add_overview(report, result, config)
        _add_training_checks(report, result.results_df)
        _add_options(report, config, random_state)
    if result.ensemble_result is not None:
        _add_ensembles(report, result.ensemble_result)
    _add_confusion_matrices(report, result)
    _add_failures(report, result.failures_df, redact_samples=redact_samples)
    report.add_label("Metrics Table", hide_label_badge=True)
    report.add_section("Metrics Table", "Full Classification Metrics")
    report.add_df_as_table("Metrics Table", "Full Classification Metrics", result.results_df)
    html_path, _ = report.render()
    return html_path


def _add_overview(report: ReportEngine, result: Any, config: ClassificationConfig) -> None:
    label, title = "Model Performance", "Overview & Score Comparison"
    top = result.results_df.iloc[0]
    gap = float(top["f1_gap"]) if "f1_gap" in top and pd.notna(top["f1_gap"]) else 0.0
    metrics = [
        {"label": "Best Model", "value": f"{top['vectorizer']} · {top['model_name']}"},
        {"label": "Best Test F1", "value": f"{float(top['test_f1_macro']):.4f}", "tone": "pos"},
        {
            "label": "Test − Train F1 Gap",
            "value": f"{gap:+.4f}",
            "delta": "Overfit warning" if gap < -0.05 else "Healthy generalization",
            "tone": "neg" if gap < -0.05 else "pos",
        },
        {"label": "Pipelines Evaluated", "value": str(len(result.results_df))},
    ]
    report.add_section(label, title)
    report.add_metrics(label, title, metrics)
    if result.dropped_classes:
        dropped = ", ".join(f"{name} ({rows})" for name, rows in sorted(result.dropped_classes.items()))
        note = f"Dropped rare class(es) below min_class_samples={config.min_class_samples}: {dropped}."
        report.add_text(label, title, note)
    report.add_plotly(label, title, build_classification_comparison_chart(result.results_df), height=430)


def _add_training_checks(report: ReportEngine, results: pd.DataFrame) -> None:
    label, title = "Model Performance", "Train vs Test & Overfitting Pitfalls"
    report.add_section(
        label,
        title,
        description="Compare in-sample vs held-out F1 to detect overfitting beyond -0.05 (moderate) or -0.12 (severe).",
    )
    report.add_plotly(label, title, build_train_vs_test_f1_chart(results))
    report.add_plotly(label, title, build_overfitting_gap_chart(results))
    if len(results) >= 2:
        report.add_section(label, "Execution Efficiency")
        report.add_plotly(label, "Execution Efficiency", build_efficiency_scatter_chart(results))


def _add_options(report: ReportEngine, config: ClassificationConfig, random_state: int) -> None:
    options = {
        "split.strategy": config.split.strategy,
        "test_size": config.test_size,
        "elements": config.elements,
        "balance_scope": config.balance_scope,
        "balance_strategy": config.balance_strategy,
        "min_class_samples": config.min_class_samples,
        "cv.method": f"{config.cv.method} ({config.cv.parameters})",
        "search.method": f"{config.search.method} ({config.search.parameters})",
        "random_state": random_state,
    }
    report.add_section("Model Performance", "Run Options Summary", collapsed=True)
    report.add_table(
        "Model Performance",
        "Run Options Summary",
        columns=["option", "value"],
        rows=[{"option": name, "value": str(value)} for name, value in options.items()],
    )


def _add_ensembles(report: ReportEngine, ensembles: Any) -> None:
    label, title = "Ensemble Tournament", "Tournament Champion & Comparison"
    report.add_label(label, hide_label_badge=True)
    results = ensembles.results_df
    if results.empty:
        report.add_section(label, "Tournament Diagnostics")
        report.add_text(label, "Tournament Diagnostics", "No ensemble contenders completed evaluation.")
    else:
        champion = results.iloc[0]
        delta = float(champion.get("delta_vs_best_base", 0.0))
        metrics = [
            {"label": "Tournament Champion", "value": str(champion["ensemble_id"]).removeprefix("ensemble_")},
            {"label": "Champion Test F1", "value": f"{float(champion['test_f1_macro']):.4f}", "tone": "pos"},
            {
                "label": "Delta vs Best Base",
                "value": f"{delta:+.4f}",
                "delta": f"Base: {ensembles.best_base_slug} ({ensembles.best_base_test_f1:.4f})",
                "tone": "pos" if delta > 0 else ("neg" if delta < 0 else ""),
            },
            {"label": "Ensembles Evaluated", "value": str(len(results))},
        ]
        chart = build_ensemble_tournament_chart(
            results, best_base_f1=ensembles.best_base_test_f1, best_base_slug=ensembles.best_base_slug
        )
        report.add_section(
            label,
            title,
            description=(
                "Base members selected strictly by train-CV score (zero test leakage) "
                "and compared head-to-head against the best individual base model."
            ),
        )
        report.add_metrics(label, title, metrics)
        report.add_plotly(label, title, chart)
        report.add_section(label, "Tournament Leaderboard")
        report.add_df_as_table(label, "Tournament Leaderboard", results)
    if ensembles.skipped_notes:
        report.add_section(label, "Skipped Contenders & Notes", collapsed=True)
        report.add_text(label, "Skipped Contenders & Notes", "\n".join(ensembles.skipped_notes))


def _add_confusion_matrices(report: ReportEngine, result: Any) -> None:
    ensembles = result.ensemble_result
    matrices = {**result.confusion_matrices, **(ensembles.confusion_matrices if ensembles else {})}
    if not matrices or not result.label_classes:
        return
    label, title = "Confusion Matrix", "Interactive Per-Model Confusion Matrix"
    report.add_label(label, hide_label_badge=True)
    report.add_section(
        label,
        title,
        description="Use the dropdown inside the chart to inspect any evaluated vectorizer × model pipeline or ensemble.",
    )
    chart = build_interactive_confusion_matrix_chart(matrices, result.label_classes)
    report.add_plotly(label, title, chart, height=440 if len(matrices) > 1 else 390)


def _add_failures(report: ReportEngine, failures: pd.DataFrame, *, redact_samples: bool = False) -> None:
    label, charts, hard = "Failure Analysis", "Error Charts & Consensus", "Hardest Texts (Most Models Failed)"
    report.add_label(label, hide_label_badge=True)
    if failures.empty:
        report.add_section(label, "Error Summary")
        report.add_text(label, "Error Summary", "Zero misclassifications recorded on the held-out test set.")
        return
    report.add_section(label, charts)
    report.add_plotly(label, charts, build_fails_per_model_chart(failures))
    report.add_plotly(label, charts, build_failures_per_text_dist_chart(failures), height=340)
    if redact_samples:
        report.add_section(label, "Misclassified Sample Texts")
        report.add_text(
            label,
            "Misclassified Sample Texts",
            f"Raw misclassified sample texts redacted ({len(failures)} row(s), redact_samples=true).",
        )
        return
    hardest = summarize_hardest_texts(failures, max_rows=50)
    if not hardest.empty:
        report.add_section(
            label,
            hard,
            description="Test examples missed by multiple models — inspect for noisy or mislabeled ground truth.",
        )
        report.add_df_as_table(label, hard, hardest, max_rows=50)
    report.add_section(label, "All Misclassified Examples", collapsed=True)
    report.add_df_as_table(label, "All Misclassified Examples", failures, max_rows=100)
