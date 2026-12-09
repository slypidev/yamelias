"""Interactive Plotly chart builders for yamelias standalone HTML reports."""

from __future__ import annotations

from statistics import median
from typing import Any

import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots

_PALETTE = ("#1f6f50", "#2563eb", "#d97706", "#7c3aed", "#0891b2", "#dc2626")


def _base_layout(*, title: str, height: int = 400) -> dict[str, Any]:
    return {
        "title": {"text": title, "x": 0.01, "xanchor": "left", "font": {"size": 15}},
        "height": height,
        "paper_bgcolor": "rgba(0,0,0,0)",
        "plot_bgcolor": "rgba(0,0,0,0)",
        "margin": {"l": 60, "r": 28, "t": 56, "b": 60},
        "legend": {
            "orientation": "h",
            "yanchor": "bottom",
            "y": 1.02,
            "xanchor": "right",
            "x": 1.0,
        },
    }


def build_label_distribution_chart(
    before_dist: dict[str, int] | None,
    after_dist: dict[str, int] | None,
    *,
    source_name: str,
    sampled: bool = False,
) -> go.Figure | None:
    """Grouped bar chart comparing class label counts before and after cleaning."""
    before = before_dist or {}
    after = after_dist or {}
    labels = sorted(set(before) | set(after))
    if not labels:
        return None

    fig = go.Figure()
    fig.add_trace(
        go.Bar(
            name="Before Cleaning",
            x=labels,
            y=[int(before.get(lbl, 0)) for lbl in labels],
            marker_color=_PALETTE[1],
            text=[int(before.get(lbl, 0)) for lbl in labels],
            textposition="auto",
        )
    )
    fig.add_trace(
        go.Bar(
            name="After Cleaning",
            x=labels,
            y=[int(after.get(lbl, 0)) for lbl in labels],
            marker_color=_PALETTE[0],
            text=[int(after.get(lbl, 0)) for lbl in labels],
            textposition="auto",
        )
    )
    suffix = " (Sampled)" if sampled else ""
    fig.update_layout(
        **_base_layout(title=f"Label Distribution — {source_name}{suffix}", height=360),
        barmode="group",
        xaxis_title="Label",
        yaxis_title="Sample Count",
        xaxis={"type": "category", "automargin": True},
    )
    return fig


def build_word_count_histogram_chart(
    before_counts: list[int] | None,
    after_counts: list[int] | None,
    *,
    source_name: str,
) -> go.Figure | None:
    """Overlaid interactive histogram of document word counts before vs after cleaning."""
    b_vals = [int(v) for v in (before_counts or []) if v is not None]
    a_vals = [int(v) for v in (after_counts or []) if v is not None]
    if not b_vals and not a_vals:
        return None

    fig = go.Figure()
    if b_vals:
        fig.add_trace(
            go.Histogram(
                x=b_vals,
                name="Before Cleaning",
                marker_color=_PALETTE[1],
                opacity=0.58,
                nbinsx=30,
            )
        )
    if a_vals:
        fig.add_trace(
            go.Histogram(
                x=a_vals,
                name="After Cleaning",
                marker_color=_PALETTE[0],
                opacity=0.68,
                nbinsx=30,
            )
        )
    fig.update_layout(
        **_base_layout(title=f"Word-Count Distribution — {source_name}", height=350),
        barmode="overlay",
        xaxis_title="Words per Document",
        yaxis_title="Documents",
    )
    return fig


def build_pos_distribution_chart(
    pos_dist: dict[str, int] | None,
    *,
    source_name: str,
) -> go.Figure | None:
    """Horizontal bar chart of sampled Part-of-Speech (POS) tag counts."""
    if not pos_dist:
        return None
    items = sorted(pos_dist.items(), key=lambda kv: int(kv[1]))
    tags = [str(k) for k, _ in items]
    counts = [int(v) for _, v in items]

    fig = go.Figure(
        data=go.Bar(
            x=counts,
            y=tags,
            orientation="h",
            marker_color=_PALETTE[4],
            text=counts,
            textposition="auto",
        )
    )
    height = max(320, min(580, 120 + len(tags) * 26))
    fig.update_layout(
        **_base_layout(title=f"POS Tag Distribution (Sampled) — {source_name}", height=height),
        xaxis_title="Token Count",
        yaxis_title="POS Tag",
        yaxis={"type": "category", "automargin": True},
    )
    return fig


def build_topic_trials_chart(
    trials: list[dict[str, Any]],
    *,
    label: str,
    engine: str = "lda",
) -> go.Figure | None:
    """Interactive K-sweep chart plotting Coherence alongside Perplexity or Reconstruction Error."""
    if not trials:
        return None

    ordered = sorted(trials, key=lambda t: int(t.get("num_topics", 0)))
    ks = [int(t["num_topics"]) for t in ordered]
    coherences = [float(t["coherence"]) for t in ordered]

    secondary_label = "Reconstruction Error" if engine == "nmf" else "Perplexity"
    secondary_vals: list[float | None] = []
    for t in ordered:
        val = t.get("reconstruction_error") if engine == "nmf" else t.get("perplexity")
        secondary_vals.append(float(val) if val is not None else None)

    has_secondary = any(v is not None for v in secondary_vals)
    fig = make_subplots(specs=[[{"secondary_y": has_secondary}]])
    fig.add_trace(
        go.Scatter(
            x=ks,
            y=coherences,
            mode="lines+markers",
            name="Coherence (c_v)",
            line={"color": _PALETTE[0], "width": 2.5},
            marker={"size": 8},
        ),
        secondary_y=False,
    )
    if has_secondary:
        fig.add_trace(
            go.Scatter(
                x=ks,
                y=secondary_vals,
                mode="lines+markers",
                name=secondary_label,
                line={"color": _PALETTE[2], "width": 2.2, "dash": "dot"},
                marker={"size": 7, "symbol": "diamond"},
            ),
            secondary_y=True,
        )

    fig.update_layout(
        **_base_layout(title=f"{engine.upper()} Topic Sweep ({label})", height=360),
        hovermode="x unified",
    )
    fig.update_xaxes(title_text="Number of Topics (K)", dtick=1)
    fig.update_yaxes(title_text="Coherence (higher is better)", secondary_y=False)
    if has_secondary:
        fig.update_yaxes(title_text=f"{secondary_label} (lower is better)", secondary_y=True)
    return fig


def build_classification_comparison_chart(results_df: pd.DataFrame) -> go.Figure | None:
    """Interactive grouped bar chart of Test F1, Test Accuracy, and CV Score per pipeline."""
    if results_df.empty:
        return None

    df = results_df.sort_values(by="test_f1_macro", ascending=False).reset_index(drop=True)
    pipeline_labels = [
        f"{row['vectorizer']} · {row.get('model_name', row['model_id'])}"
        for _, row in df.iterrows()
    ]
    custom_hover = [
        f"Fit: {row.get('fit_seconds', 'n/a')}s<br>Params: {row.get('best_params', '')}"
        for _, row in df.iterrows()
    ]

    fig = go.Figure()
    for col, name, color in (
        ("test_f1_macro", "Test F1 (Macro)", _PALETTE[0]),
        ("test_accuracy", "Test Accuracy", _PALETTE[1]),
        ("cv_best_score", "CV Best Score", _PALETTE[2]),
    ):
        if col not in df.columns:
            continue
        vals = [round(float(v), 4) for v in df[col].tolist()]
        fig.add_trace(
            go.Bar(
                name=name,
                x=pipeline_labels,
                y=vals,
                marker_color=color,
                text=[f"{v:.3f}" for v in vals],
                textposition="auto",
                customdata=custom_hover,
                hovertemplate="%{x}<br>" + name + ": %{y:.4f}<br>%{customdata}<extra></extra>",
            )
        )

    fig.update_layout(
        **_base_layout(title="Classification Model Performance Comparison", height=430),
        barmode="group",
        xaxis_title="Pipeline (Vectorizer · Model)",
        yaxis_title="Score",
        xaxis={"type": "category", "automargin": True},
        yaxis={"range": [0, 1.08]},
    )
    return fig


def build_train_vs_test_f1_chart(results_df: pd.DataFrame) -> go.Figure | None:
    """Horizontal grouped bar chart comparing Train F1 vs Test F1 per pipeline."""
    if results_df.empty or "train_f1_macro" not in results_df.columns or "test_f1_macro" not in results_df.columns:
        return None

    df = results_df.sort_values(by="test_f1_macro", ascending=True).reset_index(drop=True)
    labels = [
        f"{row['vectorizer']} · {row.get('model_name', row['model_id'])}"
        for _, row in df.iterrows()
    ]
    train_vals = [round(float(v), 4) for v in df["train_f1_macro"].tolist()]
    test_vals = [round(float(v), 4) for v in df["test_f1_macro"].tolist()]

    fig = go.Figure()
    fig.add_trace(
        go.Bar(
            name="Train F1 (Macro)",
            y=labels,
            x=train_vals,
            orientation="h",
            marker_color=_PALETTE[1],
            text=[f"{v:.3f}" for v in train_vals],
            textposition="auto",
        )
    )
    fig.add_trace(
        go.Bar(
            name="Test F1 (Macro)",
            y=labels,
            x=test_vals,
            orientation="h",
            marker_color=_PALETTE[0],
            text=[f"{v:.3f}" for v in test_vals],
            textposition="auto",
        )
    )
    height = max(340, min(720, 140 + len(labels) * 44))
    fig.update_layout(
        **_base_layout(title="Train vs Test F1 Score by Pipeline", height=height),
        barmode="group",
        xaxis_title="F1 Score (Macro)",
        xaxis={"range": [0, 1.1]},
        yaxis={"type": "category", "automargin": True},
    )
    return fig


def build_overfitting_gap_chart(results_df: pd.DataFrame) -> go.Figure | None:
    """Bar chart of Test - Train F1 gap with -0.05 / -0.12 overfitting warning thresholds."""
    if results_df.empty:
        return None
    if "f1_gap" in results_df.columns:
        gaps = [round(float(v), 4) for v in results_df["f1_gap"].tolist()]
    elif "train_f1_macro" in results_df.columns and "test_f1_macro" in results_df.columns:
        gaps = [
            round(float(te) - float(tr), 4)
            for te, tr in zip(results_df["test_f1_macro"].tolist(), results_df["train_f1_macro"].tolist())
        ]
    else:
        return None

    labels = [
        f"{row['vectorizer']} · {row.get('model_name', row['model_id'])}"
        for _, row in results_df.iterrows()
    ]
    colors = [
        _PALETTE[5] if g < -0.12 else (_PALETTE[2] if g < -0.05 else _PALETTE[0])
        for g in gaps
    ]
    med_gap = round(float(median(gaps)), 4)

    fig = go.Figure(
        data=go.Bar(
            x=labels,
            y=gaps,
            marker_color=colors,
            text=[f"{g:+.3f}" for g in gaps],
            textposition="outside",
            hovertemplate="%{x}<br>Test - Train F1 Gap: %{y:+.4f}<extra></extra>",
        )
    )
    fig.add_hline(
        y=-0.05,
        line_dash="dash",
        line_color=_PALETTE[2],
        annotation_text="Moderate Overfit (-0.05)",
        annotation_position="bottom right",
    )
    fig.add_hline(
        y=-0.12,
        line_dash="dash",
        line_color=_PALETTE[5],
        annotation_text="Severe Overfit (-0.12)",
        annotation_position="bottom right",
    )
    fig.add_hline(
        y=med_gap,
        line_dash="dot",
        line_color=_PALETTE[3],
        annotation_text=f"Median ({med_gap:+.3f})",
        annotation_position="top left",
    )
    y_min = min(-0.16, min(gaps) - 0.05)
    y_max = max(0.06, max(gaps) + 0.05)
    fig.update_layout(
        **_base_layout(title="Overfitting Pitfall Check (Test F1 − Train F1)", height=400),
        xaxis_title="Pipeline",
        yaxis_title="F1 Gap (Test − Train)",
        xaxis={"type": "category", "automargin": True},
        yaxis={"range": [y_min, y_max]},
    )
    return fig


def build_interactive_confusion_matrix_chart(
    confusion_matrices: dict[str, list[list[int]]],
    labels: list[str],
) -> go.Figure | None:
    """Interactive Plotly confusion matrix heatmap with per-model selector dropdown."""
    if not confusion_matrices or not labels:
        return None

    slugs = list(confusion_matrices.keys())
    fig = go.Figure()
    for idx, slug in enumerate(slugs):
        mat = confusion_matrices[slug]
        text_grid = [[str(int(v)) for v in row] for row in mat]
        fig.add_trace(
            go.Heatmap(
                z=mat,
                x=labels,
                y=labels,
                text=text_grid,
                texttemplate="%{text}",
                textfont={"size": 14},
                colorscale="Greens",
                showscale=True,
                visible=(idx == 0),
                name=slug,
                hovertemplate=f"{slug}<br>True: %{{y}}<br>Predicted: %{{x}}<br>Count: %{{z}}<extra></extra>",
            )
        )

    layout_kwargs = _base_layout(
        title=f"Interactive Confusion Matrix — {slugs[0]}",
        height=440 if len(slugs) > 1 else 390,
    )
    if len(slugs) > 1:
        layout_kwargs["margin"] = {"l": 60, "r": 28, "t": 96, "b": 60}
        buttons = []
        for idx, slug in enumerate(slugs):
            vis = [i == idx for i in range(len(slugs))]
            buttons.append(
                {
                    "label": slug,
                    "method": "update",
                    "args": [
                        {"visible": vis},
                        {"title": {"text": f"Interactive Confusion Matrix — {slug}", "x": 0.01, "xanchor": "left"}},
                    ],
                }
            )
        layout_kwargs["updatemenus"] = [
            {
                "buttons": buttons,
                "direction": "down",
                "showactive": True,
                "x": 0.01,
                "xanchor": "left",
                "y": 1.15,
                "yanchor": "top",
                "pad": {"r": 8, "t": 4},
            }
        ]

    fig.update_layout(
        **layout_kwargs,
        xaxis_title="Predicted Label",
        yaxis_title="True Label",
        xaxis={"type": "category", "automargin": True},
        yaxis={"type": "category", "autorange": "reversed", "automargin": True},
    )
    return fig


def build_confusion_matrix_chart(
    matrix: list[list[int]],
    labels: list[str],
    *,
    model_slug: str,
) -> go.Figure | None:
    """Interactive annotated confusion matrix heatmap for a single classifier."""
    if not matrix or not labels:
        return None
    return build_interactive_confusion_matrix_chart({model_slug: matrix}, labels)


def build_efficiency_scatter_chart(results_df: pd.DataFrame) -> go.Figure | None:
    """Interactive scatter plot of Test F1 Macro vs Fit Time (seconds) across pipelines."""
    if results_df.empty or len(results_df) < 2:
        return None
    if "fit_seconds" not in results_df.columns or "test_f1_macro" not in results_df.columns:
        return None

    names = [
        f"{row['vectorizer']} · {row.get('model_name', row['model_id'])}"
        for _, row in results_df.iterrows()
    ]
    fig = go.Figure(
        data=go.Scatter(
            x=results_df["fit_seconds"].astype(float).tolist(),
            y=results_df["test_f1_macro"].astype(float).tolist(),
            mode="markers+text",
            text=names,
            textposition="top center",
            marker={
                "size": 12,
                "color": results_df["test_f1_macro"].astype(float).tolist(),
                "colorscale": "Viridis",
                "showscale": False,
                "line": {"width": 1, "color": "#ffffff"},
            },
            hovertemplate="%{text}<br>Fit time: %{x:.3f}s<br>Test F1: %{y:.4f}<extra></extra>",
        )
    )
    fig.update_layout(
        **_base_layout(title="Accuracy vs Speed Trade-off (Test F1 vs Fit Seconds)", height=380),
        xaxis_title="Fit Time (seconds, lower is faster)",
        yaxis_title="Test F1 Macro (higher is better)",
        yaxis={"range": [0, 1.08]},
    )
    return fig


def build_fails_per_model_chart(failures_df: pd.DataFrame) -> go.Figure | None:
    """Horizontal bar chart of total misclassifications per evaluated model."""
    if failures_df.empty or "model" not in failures_df.columns:
        return None
    counts = failures_df["model"].astype(str).value_counts().sort_values(ascending=True)
    if counts.empty:
        return None

    fig = go.Figure(
        data=go.Bar(
            x=[int(v) for v in counts.values],
            y=counts.index.tolist(),
            orientation="h",
            marker_color=_PALETTE[5],
            text=[int(v) for v in counts.values],
            textposition="auto",
        )
    )
    height = max(300, min(620, 120 + len(counts) * 34))
    fig.update_layout(
        **_base_layout(title="Misclassifications per Model", height=height),
        xaxis_title="Number of Errors",
        yaxis_title="Pipeline",
        yaxis={"type": "category", "automargin": True},
    )
    return fig


def build_failures_per_text_dist_chart(failures_df: pd.DataFrame) -> go.Figure | None:
    """Bar chart showing how many test texts were misclassified by k models."""
    if failures_df.empty or "text" not in failures_df.columns or "model" not in failures_df.columns:
        return None
    per_text = failures_df.groupby("text")["model"].nunique()
    dist = per_text.value_counts().sort_index()
    if dist.empty:
        return None

    x_vals = [f"{int(k)} model{'s' if int(k) != 1 else ''}" for k in dist.index]
    y_vals = [int(v) for v in dist.values]
    fig = go.Figure(
        data=go.Bar(
            x=x_vals,
            y=y_vals,
            marker_color=_PALETTE[3],
            text=y_vals,
            textposition="auto",
            hovertemplate="Missed by %{x}<br>Unique Test Texts: %{y}<extra></extra>",
        )
    )
    fig.update_layout(
        **_base_layout(title="Error Consensus (Texts Misclassified by Multiple Models)", height=340),
        xaxis_title="Number of Models That Failed on Same Text",
        yaxis_title="Unique Test Texts",
        xaxis={"type": "category"},
    )
    return fig


def summarize_hardest_texts(failures_df: pd.DataFrame, *, max_rows: int = 50) -> pd.DataFrame:
    """Rank test texts by how many distinct models misclassified them."""
    if failures_df.empty or not {"text", "model", "true_label"}.issubset(failures_df.columns):
        return pd.DataFrame(columns=["models_failed_count", "true_label", "models_failed", "text"])

    grouped = (
        failures_df.groupby(["text", "true_label"], as_index=False)
        .agg(
            models_failed_count=("model", "nunique"),
            models_failed=("model", lambda s: ", ".join(sorted(set(s.astype(str))))),
        )
        .sort_values(by=["models_failed_count", "text"], ascending=[False, True])
        .head(max_rows)
        .reset_index(drop=True)
    )
    return grouped[["models_failed_count", "true_label", "models_failed", "text"]]


def build_run_comparison_chart(
    metric_rows: list[dict[str, Any]],
    *,
    run_a_name: str,
    run_b_name: str,
) -> go.Figure | None:
    """Grouped bar chart comparing Test F1 Macro between Run A and Run B."""
    if not metric_rows:
        return None

    labels = [f"{r['vectorizer']} · {r['model_id']}" for r in metric_rows]

    def _parse(val: Any) -> float | None:
        if val in (None, "", "n/a", "—"):
            return None
        try:
            return float(val)
        except (TypeError, ValueError):
            return None

    vals_a = [_parse(r.get("f1_run_a", r.get("f1_a"))) for r in metric_rows]
    vals_b = [_parse(r.get("f1_run_b", r.get("f1_b"))) for r in metric_rows]
    if not any(v is not None for v in vals_a + vals_b):
        return None

    fig = go.Figure()
    fig.add_trace(
        go.Bar(
            name=f"Run A ({run_a_name})",
            x=labels,
            y=vals_a,
            marker_color=_PALETTE[1],
        )
    )
    fig.add_trace(
        go.Bar(
            name=f"Run B ({run_b_name})",
            x=labels,
            y=vals_b,
            marker_color=_PALETTE[0],
        )
    )
    fig.update_layout(
        **_base_layout(title="Side-by-Side Test F1 Comparison (Run A vs Run B)", height=400),
        barmode="group",
        xaxis_title="Pipeline (Vectorizer · Model)",
        yaxis_title="Test F1 Macro",
        xaxis={"type": "category", "automargin": True},
        yaxis={"range": [0, 1.08]},
    )
    return fig
