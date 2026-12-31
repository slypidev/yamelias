"""Report of the deep learning step, for the YAML runner, the workflows and the step command.

No chart receives a text of the dataset, so ``redact_samples`` only has to leave out the table of wrong answers.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pandas as pd
import plotly.graph_objects as go

from yamelias.core.config import DeepLearningConfig
from yamelias.report.charts import _PALETTE, _base_layout, build_interactive_confusion_matrix_chart
from yamelias.report.engine import ReportEngine

LABEL = "Model Performance"
ERRORS = "Failure Analysis"
NAMES = {"mlp": "MLP", "textcnn": "TextCNN", "bilstm": "BiLSTM", "bigru": "BiGRU"}


def render_deep_learning_report(
    result: Any,
    config: DeepLearningConfig,
    output_dir: str | Path,
    *,
    redact_samples: bool = False,
) -> Path:
    """Write one HTML report from a ``DeepLearningRunResult``."""
    report = ReportEngine(title="Deep Learning Report", output_dir=output_dir)
    report.add_label(LABEL, hide_label_badge=True)
    _add_headline(report, result, config)
    if result.epoch_history:
        title = "Training Curves"
        best = result.metrics["best_epoch"]
        report.add_section(LABEL, title, description=f"The scores of this report use the weights of epoch {best}.")
        report.add_plotly(LABEL, title, build_loss_curve_chart(result.epoch_history, best))
        report.add_plotly(LABEL, title, build_f1_curve_chart(result.epoch_history, best))
    if result.confusion_matrix and result.label_classes:
        chart = build_interactive_confusion_matrix_chart(
            {NAMES[config.architecture]: result.confusion_matrix}, result.label_classes
        )
        report.add_section(LABEL, "Confusion Matrix")
        report.add_plotly(LABEL, "Confusion Matrix", chart, height=390, title="Held-out Test Confusion Matrix")
    if result.per_class:
        report.add_section(LABEL, "Scores by Label")
        report.add_plotly(LABEL, "Scores by Label", build_per_class_chart(result.per_class))
        report.add_df_as_table(LABEL, "Scores by Label", pd.DataFrame(result.per_class), max_rows=500)
    _add_errors(report, result.failures_df, config.report_max_error_samples, redact_samples=redact_samples)
    _add_table(report, "Full Metrics", result.metrics)
    _add_table(report, "Run Options", config.model_dump(mode="json", exclude={"enabled"}))
    html_path, _ = report.render()
    return html_path


def _add_headline(report: ReportEngine, result: Any, config: DeepLearningConfig) -> None:
    title, metrics = "Headline Metrics & Efficiency", result.metrics
    gap = float(metrics["f1_gap"])
    report.add_section(
        LABEL,
        title,
        description=f"Architecture: {NAMES[config.architecture]} · Representation: {config.representation} · "
        f"Device: {metrics['device_used']} ({metrics['precision_used']})",
    )
    cards = [
        {"label": "Test F1 Macro", "value": f"{float(metrics['test_f1_macro']):.4f}", "tone": "pos"},
        {"label": "Test F1 Weighted", "value": f"{float(metrics['test_f1_weighted']):.4f}"},
        {"label": "Test Accuracy", "value": f"{float(metrics['test_accuracy']):.4f}"},
        {
            "label": "Test − Train F1 Gap",
            "value": f"{gap:+.4f}",
            "delta": "Overfit warning" if gap < -0.05 else "Healthy generalization",
            "tone": "neg" if gap < -0.05 else "pos",
        },
        {
            "label": "Epochs",
            "value": str(metrics["epochs_run"]),
            "delta": "Stopped early" if metrics["stopped_early"] else f"Limit: {config.epochs}",
        },
        {"label": "Parameters", "value": f"{int(metrics['total_params']):,}"},
        {
            "label": "Training Time",
            "value": f"{float(metrics['fit_seconds']):.1f} s",
            "delta": f"{float(metrics['predict_ms_per_doc']):.2f} ms/doc to predict",
        },
    ]
    if metrics.get("peak_vram_mb") is not None:
        cards.append({"label": "Peak GPU VRAM", "value": f"{float(metrics['peak_vram_mb']):.1f} MB"})
    report.add_metrics(LABEL, title, cards)
    if result.dropped_classes:
        dropped = ", ".join(f"{name} ({rows})" for name, rows in sorted(result.dropped_classes.items()))
        note = f"Dropped rare class(es) below min_class_samples={config.min_class_samples}: {dropped}."
        report.add_text(LABEL, title, note)


def _add_errors(report: ReportEngine, failures: pd.DataFrame, limit: int, *, redact_samples: bool) -> None:
    report.add_label(ERRORS, hide_label_badge=True)
    title = "Misclassified Examples"
    report.add_section(ERRORS, title)
    if failures.empty:
        report.add_text(ERRORS, title, "Zero misclassifications recorded on the held-out test set.")
    elif redact_samples:
        note = f"Raw misclassified sample texts redacted ({len(failures)} row(s), redact_samples=true)."
        report.add_text(ERRORS, title, note)
    else:
        shown = min(limit, len(failures))
        note = f"{shown} of {len(failures)} wrong answers, starting with those the network was most sure of."
        report.add_text(ERRORS, title, note)
        if shown:
            report.add_df_as_table(ERRORS, title, failures, max_rows=shown)


def _add_table(report: ReportEngine, title: str, values: dict[str, Any]) -> None:
    report.add_section(LABEL, title, collapsed=True)
    rows = [{"name": name, "value": str(value)} for name, value in values.items()]
    report.add_table(LABEL, title, columns=["name", "value"], rows=rows)


def _curve(history: list[dict[str, Any]], key: str, name: str, color: str, *, dash: str = "solid") -> go.Scatter:
    return go.Scatter(
        x=[int(entry["epoch"]) for entry in history],
        y=[float(entry[key]) for entry in history],
        mode="lines+markers",
        name=name,
        line={"color": color, "width": 2.4, "dash": dash},
        marker={"size": 7},
        hovertemplate=f"Epoch %{{x}}<br>{name}: %{{y:.4f}}<extra></extra>",
    )


def _finish_curves(figure: go.Figure, title: str, y_title: str, best_epoch: int) -> go.Figure:
    figure.add_vline(x=best_epoch, line={"color": "#94a3b8", "width": 1.5, "dash": "dot"})
    figure.update_layout(
        **_base_layout(title=title, height=360), xaxis_title="Epoch", yaxis_title=y_title, hovermode="x unified"
    )
    return figure


def build_loss_curve_chart(history: list[dict[str, Any]], best_epoch: int) -> go.Figure:
    """Training and validation loss of each epoch. The dotted line marks the epoch whose weights were kept."""
    curves = [
        _curve(history, "train_loss", "Train Loss", _PALETTE[0]),
        _curve(history, "val_loss", "Validation Loss", _PALETTE[2], dash="dash"),
    ]
    return _finish_curves(go.Figure(curves), "Loss by Epoch", "Loss (lower is better)", best_epoch)


def build_f1_curve_chart(history: list[dict[str, Any]], best_epoch: int) -> go.Figure:
    curve = _curve(history, "val_f1_macro", "Validation F1 Macro", _PALETTE[1])
    figure = _finish_curves(go.Figure([curve]), "Validation F1 by Epoch", "F1 Macro", best_epoch)
    figure.update_yaxes(range=[0, 1.05])
    return figure


def build_per_class_chart(per_class: list[dict[str, Any]]) -> go.Figure:
    labels = [entry["label"] for entry in per_class]
    figure = go.Figure(
        [
            go.Bar(
                name=name.capitalize() if name != "f1" else "F1",
                x=labels,
                y=[entry[name] for entry in per_class],
                marker_color=color,
                hovertemplate="%{x}: %{y:.4f}<extra>%{fullData.name}</extra>",
            )
            for name, color in zip(("precision", "recall", "f1"), _PALETTE)
        ]
    )
    figure.update_layout(
        **_base_layout(title="Precision, Recall and F1 by Label", height=360),
        barmode="group",
        xaxis={"type": "category"},
        yaxis={"title": "Score", "range": [0, 1.05]},
    )
    return figure
