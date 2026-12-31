"""Before/after report of the preprocessing step, for the YAML runner and the step command."""

from __future__ import annotations

from collections import Counter
from pathlib import Path
from typing import Any

from yamelias.report.charts import (
    build_label_distribution_chart,
    build_pos_distribution_chart,
    build_word_count_histogram_chart,
)
from yamelias.report.engine import ReportEngine

CLEANING = "Before vs After Cleaning"
CHARACTERS = "Languages, Emojis & Special Characters"
POS_TAGS = "POS Tag Distribution"


def render_preprocessing_report(
    profiles: list[dict[str, Any]],
    output_dir: str | Path,
    *,
    redact_samples: bool = False,
) -> Path:
    """Write one HTML report covering every profiled dataset."""
    report = ReportEngine(title="Preprocessing Report", output_dir=output_dir)
    names: Counter[str] = Counter()
    for profile in profiles:
        source, before, after = profile["source"], profile["before"] or {}, profile["after"] or {}
        names[source] += 1
        if names[source] > 1:  # a repeated name would replace the earlier section
            source = f"{source} ({names[source]})"
        report.add_label(source, hide_label_badge=False)
        _add_cleaning(report, source, before, after)
        _add_characters(report, source, before, after)
        _add_pos_tags(report, source, after)
        _add_data_preview(report, source, before, after, redact_samples=redact_samples)
    html_path, _ = report.render()
    return html_path


def _add_cleaning(report: ReportEngine, source: str, before: dict[str, Any], after: dict[str, Any]) -> None:
    def change(key: str) -> str:
        return f"{before.get(key, 0)} → {after.get(key, 0)}"

    def is_sampled(phase: dict[str, Any]) -> bool:
        return int(phase.get("sampled_rows", 0)) < int(phase.get("total_rows", 0))

    report.add_section(source, CLEANING)
    report.add_metrics(
        source,
        CLEANING,
        [
            {"label": "Rows Before", "value": str(before.get("total_rows", 0))},
            {"label": "Rows After", "value": str(after.get("total_rows", 0))},
            {"label": "Avg Words (Before → After)", "value": change("avg_word_count")},
            {"label": "Null Texts (Before → After)", "value": change("null_text_rows")},
        ],
    )
    labels = build_label_distribution_chart(
        before.get("label_distribution"),
        after.get("label_distribution"),
        source_name=source,
        sampled=is_sampled(before) or is_sampled(after),
    )
    report.add_plotly(source, CLEANING, labels, height=360)
    words = build_word_count_histogram_chart(
        before.get("word_counts"), after.get("word_counts"), source_name=source
    )
    report.add_plotly(source, CLEANING, words, height=350)
    columns = {"total_rows": 0, "sampled_rows": 0, "null_text_rows": 0, "avg_word_count": 0.0}
    report.add_table(
        source,
        CLEANING,
        columns=["phase", *columns],
        rows=[
            {"phase": name, **{key: phase.get(key, default) for key, default in columns.items()}}
            for name, phase in (("before", before), ("after", after))
        ],
    )


def _add_characters(report: ReportEngine, source: str, before: dict[str, Any], after: dict[str, Any]) -> None:
    def row(name: str, key: str) -> dict[str, str]:
        found = (" ".join(phase.get(key) or []) or "None" for phase in (before, after))
        return dict(zip(("diagnostic", "before_cleaning", "after_cleaning"), (name, *found), strict=True))

    languages = ", ".join(f"{code} ({count})" for code, count in (before.get("languages") or {}).items())
    report.add_section(source, CHARACTERS)
    report.add_table(
        source,
        CHARACTERS,
        columns=["diagnostic", "before_cleaning", "after_cleaning"],
        rows=[
            {
                "diagnostic": "Detected Languages (sampled)",
                "before_cleaning": languages or "Not sampled / disabled",
                "after_cleaning": "—",
            },
            row("Unique Emojis", "unique_emojis"),
            row("Special Characters", "special_chars"),
        ],
    )


def _add_pos_tags(report: ReportEngine, source: str, after: dict[str, Any]) -> None:
    # Only available when spaCy and its model for the language are installed.
    distribution = after.get("pos_distribution")
    if not distribution:
        return
    report.add_section(
        source,
        POS_TAGS,
        description=(
            "Universal POS tags: NOUN=Noun · PROPN=Proper noun · VERB=Verb · ADJ=Adjective · "
            "ADV=Adverb · NUM=Number · ADP=Preposition · AUX=Auxiliary · PRON=Pronoun · DET=Determiner."
        ),
    )
    chart = build_pos_distribution_chart(distribution, source_name=source)
    report.add_plotly(source, POS_TAGS, chart)


def _add_data_preview(
    report: ReportEngine,
    source: str,
    before: dict[str, Any],
    after: dict[str, Any],
    *,
    redact_samples: bool = False,
) -> None:
    columns = before.get("column_info") or after.get("column_info")
    if columns:
        title = "Columns & Unique Values"
        report.add_section(source, title, collapsed=True)
        report.add_table(
            source, title, columns=["column", "dtype", "non_null", "unique_values"], rows=columns
        )
    rows = after.get("sample_rows") or before.get("sample_rows")
    if rows:
        title = "Dataset Sample Preview"
        report.add_section(source, title, collapsed=True)
        if redact_samples:
            report.add_text(source, title, "Sample text rows redacted (redact_samples=true).")
        else:
            report.add_table(source, title, columns=list(rows[0]), rows=rows)
