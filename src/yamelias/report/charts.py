"""Interactive Plotly chart builders for yamelias standalone HTML reports."""

from __future__ import annotations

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
        "margin": {"l": 56, "r": 28, "t": 52, "b": 56},
        "legend": {"orientation": "h", "yanchor": "bottom", "y": 1.02, "xanchor": "right", "x": 1.0},
    }


def build_label_distribution_chart(
    before_dist: dict[str, int] | None,
    after_dist: dict[str, int] | None,
    *,
    source_name: str,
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
    fig.update_layout(
        **_base_layout(title=f"Label Distribution — {source_name}", height=360),
        barmode="group",
        xaxis_title="Label",
        yaxis_title="Sample Count",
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
        if engine == "nmf":
            val = t.get("reconstruction_error")
        else:
            val = t.get("perplexity")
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
        **_base_layout(title="Classification Model Performance Comparison", height=420),
        barmode="group",
        xaxis_title="Pipeline (Vectorizer · Model)",
        yaxis_title="Score",
        yaxis={"range": [0, 1.08]},
    )
    return fig


def build_confusion_matrix_chart(
    matrix: list[list[int]],
    labels: list[str],
    *,
    model_slug: str,
) -> go.Figure | None:
    """Interactive annotated confusion matrix heatmap for the top-performing classifier."""
    if not matrix or not labels:
        return None

    text_grid = [[str(int(v)) for v in row] for row in matrix]
    fig = go.Figure(
        data=go.Heatmap(
            z=matrix,
            x=labels,
            y=labels,
            text=text_grid,
            texttemplate="%{text}",
            textfont={"size": 14},
            colorscale="Greens",
            showscale=True,
            hovertemplate="True: %{y}<br>Predicted: %{x}<br>Count: %{z}<extra></extra>",
        )
    )
    fig.update_layout(
        **_base_layout(title=f"Confusion Matrix — Best Model ({model_slug})", height=380),
        xaxis_title="Predicted Label",
        yaxis_title="True Label",
        yaxis={"autorange": "reversed"},
    )
    return fig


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
        if val in (None, "", "n/a"):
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
        yaxis={"range": [0, 1.08]},
    )
    return fig
