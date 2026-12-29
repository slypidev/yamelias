"""Report of the topic modeling step, for the YAML runner and the step command."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from yamelias.report.charts import build_topic_trials_chart
from yamelias.report.engine import ReportEngine


def render_topic_report(summaries: list[Any], output_dir: str | Path) -> Path:
    """Write one HTML report from the ``TopicLabelSummary`` of every label."""
    report = ReportEngine(title="Topic Modeling Report", output_dir=output_dir)
    if not summaries:
        report.add_label("Diagnostics", hide_label_badge=True)
        report.add_section("Diagnostics", "Topic Modeling Status")
        report.add_text(
            "Diagnostics",
            "Topic Modeling Status",
            "No documents were available for topic modeling after preprocessing/balancing.",
        )
    for summary in summaries:
        report.add_label(summary.label, hide_label_badge=False)
        if summary.skipped_reason:
            title = f"{summary.engine.upper()} Skipped (Diagnostic)"
            report.add_section(summary.label, title)
            report.add_text(summary.label, title, summary.skipped_reason)
        else:
            _add_best_model(report, summary)
    html_path, _ = report.render()
    return html_path


def _add_best_model(report: ReportEngine, summary: Any) -> None:
    label, title = summary.label, f"Best {summary.engine.upper()} Summary"
    report.add_section(label, title)
    if summary.warning_note:
        report.add_text(label, title, f"Warning: {summary.warning_note}")
    best = f"Best K={summary.best_num_topics} | Coherence={summary.best_coherence:.4f} | "
    if summary.engine == "nmf" and summary.reconstruction_error is not None:
        report.add_text(label, title, f"{best}Reconstruction Error={summary.reconstruction_error:.4f}")
        rows = [{"topic_id": topic, "top_terms": terms} for topic, terms in summary.top_terms]
        report.add_table(label, title, columns=["topic_id", "top_terms"], rows=rows)
    else:
        perplexity = f"Log-Perplexity={summary.best_log_perplexity:.4f} (Perplexity={summary.best_perplexity:.2f})"
        report.add_text(label, title, best + perplexity)
    if summary.trials:
        chart = build_topic_trials_chart(summary.trials, label=label, engine=summary.engine)
        report.add_plotly(label, title, chart, height=360, title=f"Topic sweep - {label}")
    if summary.pyldavis_html:
        report.add_html(label, title, summary.pyldavis_html, use_iframe=True, title=f"pyLDAvis - {label}")
