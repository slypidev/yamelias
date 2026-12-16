"""Interactive Plotly chart builders for yamelias standalone HTML reports."""

from __future__ import annotations

from statistics import median
from typing import Any

import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots

_PALETTE = ("#1f6f50", "#2563eb", "#d97706", "#7c3aed", "#0891b2", "#dc2626", "#db2777", "#65a30d")
_MARKER_SYMBOLS = ("circle", "diamond", "square", "triangle-up", "cross", "star", "hexagon")

_VEC_SHORT_NAMES: dict[str, str] = {
    "tfidfvectorizer": "TFIDF",
    "countvectorizer": "Count",
    "hashingvectorizer": "Hash",
    "sentencetransformervectorizer": "Embed",
}

_MODEL_SHORT_NAMES: dict[str, str] = {
    "logistic regression": "LogReg",
    "logisticregression": "LogReg",
    "linear svc": "LinearSVC",
    "linearsvc": "LinearSVC",
    "multinomial nb": "MNB",
    "multinomialnb": "MNB",
    "complement nb": "CompNB",
    "complementnb": "CompNB",
    "bernoulli nb": "BernNB",
    "bernoullinb": "BernNB",
    "gaussian nb": "GaussNB",
    "gaussiannb": "GaussNB",
    "random forest": "RF",
    "randomforestclassifier": "RF",
    "extra trees": "ExtraTrees",
    "extratreesclassifier": "ExtraTrees",
    "gradient boosting": "GBM",
    "gradientboostingclassifier": "GBM",
    "decision tree": "DT",
    "decisiontreeclassifier": "DT",
    "kneighborsclassifier": "KNN",
    "ridgeclassifier": "Ridge",
    "sgdclassifier": "SGD",
    "mlpclassifier": "MLP",
    "xgbclassifier": "XGB",
    "lgbmclassifier": "LGBM",
    "calibratedclassifiercv": "CalSVC",
    "adaboostclassifier": "AdaBoost",
    "dummyclassifier": "Dummy",
}


def short_vectorizer_name(name: str) -> str:
    cleaned = str(name).strip()
    mapped = _VEC_SHORT_NAMES.get(cleaned.lower())
    if mapped:
        return mapped
    return cleaned.replace("Vectorizer", "").strip() or cleaned


def short_model_name(name: str) -> str:
    cleaned = str(name).strip()
    mapped = _MODEL_SHORT_NAMES.get(cleaned.lower())
    if mapped:
        return mapped
    return cleaned.replace("Classifier", "").strip() or cleaned


def format_pipeline_labels(df: pd.DataFrame) -> list[str]:
    """Return unique concise ``Algorithm_Vectorizer`` labels for classification charts."""
    raw_labels: list[str] = []
    for _, row in df.iterrows():
        algo = short_model_name(str(row.get("model_name") or row.get("model_id", "Model")))
        vec = short_vectorizer_name(str(row.get("vectorizer", "Vec")))
        raw_labels.append(f"{algo}_{vec}")

    counts: dict[str, int] = {}
    for lbl in raw_labels:
        counts[lbl] = counts.get(lbl, 0) + 1

    out: list[str] = []
    for (_, row), lbl in zip(df.iterrows(), raw_labels):
        if counts[lbl] > 1:
            out.append(f"{lbl} ({row.get('model_id', '')})")
        else:
            out.append(lbl)
    return out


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
    pipeline_labels = format_pipeline_labels(df)
    custom_hover = [
        f"Full: {row.get('model_name', row['model_id'])} ({row['vectorizer']})<br>"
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
    labels = format_pipeline_labels(df)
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
    """Bar chart of Test - Train F1 gap with high-contrast, legend-toggleable threshold lines."""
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

    labels = format_pipeline_labels(results_df)
    med_gap = round(float(median(gaps)), 4)

    fig = go.Figure()
    fig.add_trace(
        go.Bar(
            name="Test − Train F1 Gap",
            x=labels,
            y=gaps,
            marker={"color": "#38bdf8", "line": {"color": "#0284c7", "width": 1}},
            text=[f"{g:+.3f}" for g in gaps],
            textposition="outside",
            cliponaxis=False,
            hovertemplate="%{x}<br>Test − Train F1 Gap: %{y:+.4f}<extra></extra>",
        )
    )
    # Full-width legend-toggleable reference lines on hidden overlay axis x2 (works for 1+ pipelines)
    for line_name, y_val, color, dash in (
        ("Moderate Overfit (-0.05)", -0.05, "#f59e0b", "dash"),
        ("Severe Overfit (-0.12)", -0.12, "#ef4444", "dash"),
        (f"Median Gap ({med_gap:+.3f})", med_gap, "#a855f7", "dot"),
    ):
        fig.add_trace(
            go.Scatter(
                name=line_name,
                xaxis="x2",
                x=[0.0, 1.0],
                y=[y_val, y_val],
                mode="lines",
                line={"color": color, "width": 2.4, "dash": dash},
                hoverinfo="skip",
                showlegend=True,
            )
        )

    y_min = min(-0.16, min(gaps) - 0.045)
    y_max = max(0.05, max(gaps) + 0.045)
    layout = _base_layout(title="Overfitting Pitfall Check (Test F1 − Train F1)", height=430)
    layout["margin"] = {"l": 64, "r": 28, "t": 84, "b": 82}
    fig.update_layout(
        **layout,
        xaxis_title="Pipeline (Algorithm_Vectorizer)",
        yaxis_title="F1 Gap (Test − Train)",
        xaxis={"type": "category", "automargin": True, "tickangle": -20},
        xaxis2={
            "overlaying": "x",
            "range": [0.0, 1.0],
            "visible": False,
            "showgrid": False,
            "zeroline": False,
        },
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
    """Interactive quadrant scatter of Fit Time vs Test F1 with median lines & Best/Worst zones."""
    if results_df.empty or len(results_df) < 2:
        return None
    if "fit_seconds" not in results_df.columns or "test_f1_macro" not in results_df.columns:
        return None

    df = results_df.reset_index(drop=True)
    short_names = format_pipeline_labels(df)
    xs = [float(v) for v in df["fit_seconds"].tolist()]
    ys = [float(v) for v in df["test_f1_macro"].tolist()]
    med_x = float(median(xs))
    med_y = float(median(ys))

    x_span = max(xs) - min(xs)
    x_pad = max(0.08, x_span * 0.14) if x_span > 0 else max(0.2, med_x * 0.25)
    x_min = max(0.0, min(xs) - x_pad)
    x_max = max(xs) + x_pad

    y_span = max(ys) - min(ys)
    y_pad = max(0.04, y_span * 0.25) if y_span > 0 else 0.06
    y_min = max(0.0, min(ys) - y_pad)
    y_max = min(1.06, max(ys) + y_pad)

    fig = go.Figure()
    for idx, (_, row) in enumerate(df.iterrows()):
        short_lbl = short_names[idx]
        full_lbl = f"{row.get('model_name', row['model_id'])} ({row['vectorizer']})"
        fig.add_trace(
            go.Scatter(
                name=short_lbl,
                x=[xs[idx]],
                y=[ys[idx]],
                mode="markers",
                marker={
                    "size": 13,
                    "symbol": _MARKER_SYMBOLS[idx % len(_MARKER_SYMBOLS)],
                    "color": _PALETTE[idx % len(_PALETTE)],
                    "line": {"width": 1.2, "color": "#ffffff"},
                },
                hovertemplate=(
                    f"<b>{short_lbl}</b><br>{full_lbl}<br>"
                    "Fit Time: %{x:.3f}s<br>Test F1: %{y:.4f}<extra></extra>"
                ),
            )
        )

    # Median quadrant dividers
    fig.add_vline(x=med_x, line_dash="dash", line_color="#94a3b8", line_width=1.5)
    fig.add_hline(y=med_y, line_dash="dash", line_color="#94a3b8", line_width=1.5)

    # Quadrant corner callouts anchored in paper coordinates (zero overlap with points)
    for ax_x, ax_y, xanchor, yanchor, text, color in (
        (0.01, 0.99, "left", "top", "★ Best (Fast & High F1)", "#22c55e"),
        (0.99, 0.99, "right", "top", "Good Enough (Slow & High F1)", "#f59e0b"),
        (0.01, 0.01, "left", "bottom", "Fast, Lower F1", "#94a3b8"),
        (0.99, 0.01, "right", "bottom", "Worst (Slow & Lower F1)", "#ef4444"),
    ):
        fig.add_annotation(
            xref="paper",
            yref="paper",
            x=ax_x,
            y=ax_y,
            xanchor=xanchor,
            yanchor=yanchor,
            text=text,
            showarrow=False,
            font={"size": 11, "color": color},
        )

    layout = _base_layout(
        title=f"Accuracy vs Speed Trade-off (Median: F1={med_y:.3f}, Fit={med_x:.2f}s)",
        height=470,
    )
    layout["margin"] = {"l": 64, "r": 28, "t": 56, "b": 108}
    layout["legend"] = {
        "orientation": "h",
        "yanchor": "top",
        "y": -0.24,
        "xanchor": "center",
        "x": 0.5,
    }
    fig.update_layout(
        **layout,
        hovermode="closest",
        xaxis_title="Fit Time (seconds, lower is faster)",
        yaxis_title="Test F1 Macro (higher is better)",
        xaxis={"range": [x_min, x_max]},
        yaxis={"range": [y_min, y_max]},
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


def build_benchmark_stage_chart(stages: list[dict[str, Any]]) -> go.Figure | None:
    """Dual-axis chart showing wall time (bars) and corpus tokens/s (line) per stage."""
    if not stages:
        return None

    names = [str(s.get("stage", "")) for s in stages]
    walls = [float(s.get("wall_seconds", 0.0)) for s in stages]
    tok_rates = [
        float(s["corpus_tokens_per_sec"]) if s.get("corpus_tokens_per_sec") is not None else None
        for s in stages
    ]

    fig = go.Figure()
    fig.add_trace(
        go.Bar(
            name="Wall Time (s)",
            x=names,
            y=walls,
            marker_color=_PALETTE[0],
            text=[f"{w:.2f}s" for w in walls],
            textposition="outside",
            hovertemplate="%{x}<br>Wall Time: %{y:.3f}s<extra></extra>",
        )
    )
    has_tok = any(v is not None for v in tok_rates)
    if has_tok:
        fig.add_trace(
            go.Scatter(
                name="Corpus Tokens/s",
                x=names,
                y=tok_rates,
                mode="lines+markers",
                yaxis="y2",
                line={"color": _PALETTE[2], "width": 2.4},
                marker={"size": 8, "symbol": "diamond"},
                hovertemplate="%{x}<br>Throughput: %{y:,.0f} tok/s<extra></extra>",
            )
        )

    layout_kwargs = _base_layout(title="Stage Wall Time & Corpus Throughput", height=380)
    layout_kwargs["xaxis"] = {"type": "category", "automargin": True}
    layout_kwargs["yaxis"] = {"title": "Wall Time (seconds)", "rangemode": "tozero"}
    if has_tok:
        layout_kwargs["yaxis2"] = {
            "title": "Corpus Tokens / sec",
            "overlaying": "y",
            "side": "right",
            "showgrid": False,
            "rangemode": "tozero",
        }
    fig.update_layout(**layout_kwargs)
    return fig


def build_ensemble_tournament_chart(
    ensemble_df: pd.DataFrame,
    *,
    best_base_f1: float,
    best_base_slug: str | None = None,
) -> go.Figure | None:
    """Bar chart of ensemble tournament Test F1 Macro vs best single base model baseline."""
    if ensemble_df is None or ensemble_df.empty or "test_f1_macro" not in ensemble_df.columns:
        return None

    method_colors = {
        "hard_voting": "#38bdf8",
        "soft_voting": "#34d399",
        "stacking": "#a855f7",
    }
    ordered = ensemble_df.sort_values("test_f1_macro", ascending=False).reset_index(drop=True)
    x_labels = [
        str(r.get("ensemble_id", f"ens_{i}")).removeprefix("ensemble_")
        for i, r in ordered.iterrows()
    ]
    y_vals = [float(v) for v in ordered["test_f1_macro"].tolist()]
    deltas = (
        pd.to_numeric(ordered["delta_vs_best_base"], errors="coerce").fillna(0.0).tolist()
        if "delta_vs_best_base" in ordered.columns
        else [0.0] * len(ordered)
    )

    fig = go.Figure()
    for method in ("hard_voting", "soft_voting", "stacking"):
        subset_idx = [i for i, m in enumerate(ordered["method"].tolist()) if m == method]
        if not subset_idx:
            continue
        fig.add_trace(
            go.Bar(
                name=method.replace("_", " ").title(),
                x=[x_labels[i] for i in subset_idx],
                y=[y_vals[i] for i in subset_idx],
                marker_color=method_colors.get(method, _PALETTE[0]),
                text=[f"{y_vals[i]:.4f}" for i in subset_idx],
                textposition="outside",
                customdata=[
                    [
                        str(ordered.iloc[i].get("members", "")),
                        float(deltas[i]),
                    ]
                    for i in subset_idx
                ],
                hovertemplate=(
                    "<b>%{x}</b><br>"
                    "Test F1 Macro: %{y:.4f}<br>"
                    "Delta vs Best Base: %{customdata[1]:+.4f}<br>"
                    "Members: %{customdata[0]}<extra></extra>"
                ),
            )
        )

    base_label = f"Best Base ({best_base_slug}: {best_base_f1:.4f})" if best_base_slug else f"Best Base ({best_base_f1:.4f})"
    fig.add_trace(
        go.Scatter(
            x=[0.0, 1.0],
            y=[float(best_base_f1), float(best_base_f1)],
            xaxis="x2",
            mode="lines",
            name=base_label,
            line={"color": "#f59e0b", "width": 2.4, "dash": "dash"},
            hoverinfo="skip",
            showlegend=True,
        )
    )

    y_min = max(0.0, min(min(y_vals), float(best_base_f1)) - 0.08)
    y_max = min(1.08, max(max(y_vals), float(best_base_f1)) + 0.08)
    layout = _base_layout(title="Ensemble Tournament — Test F1 Macro vs Best Single Model", height=440)
    layout["margin"] = {"l": 64, "r": 28, "t": 84, "b": 96}
    fig.update_layout(
        **layout,
        barmode="group",
        xaxis_title="Ensemble Contender (Selection & Method)",
        yaxis_title="Test F1 Macro",
        xaxis={"type": "category", "automargin": True, "tickangle": -22},
        xaxis2={
            "overlaying": "x",
            "range": [0.0, 1.0],
            "visible": False,
            "showgrid": False,
            "zeroline": False,
        },
        yaxis={"range": [y_min, y_max]},
    )
    return fig


def build_llm_training_curve_chart(
    epoch_history: list[dict[str, Any]],
    *,
    model_name: str = "",
) -> go.Figure | None:
    """Line chart showing LLM training and evaluation loss across epochs."""
    if not epoch_history:
        return None

    train_pts = [(float(r["epoch"]), float(r["train_loss"])) for r in epoch_history if r.get("train_loss") is not None]
    eval_pts = [(float(r["epoch"]), float(r["eval_loss"])) for r in epoch_history if r.get("eval_loss") is not None]
    if not train_pts and not eval_pts:
        return None

    fig = go.Figure()
    if train_pts:
        fig.add_trace(
            go.Scatter(
                x=[p[0] for p in train_pts],
                y=[p[1] for p in train_pts],
                mode="lines+markers",
                name="Train Loss",
                line={"color": _PALETTE[0], "width": 2.4},
                marker={"size": 7},
                hovertemplate="Epoch %{x:.2f}<br>Train Loss: %{y:.4f}<extra></extra>",
            )
        )
    if eval_pts:
        fig.add_trace(
            go.Scatter(
                x=[p[0] for p in eval_pts],
                y=[p[1] for p in eval_pts],
                mode="lines+markers",
                name="Eval Loss",
                line={"color": _PALETTE[2], "width": 2.4, "dash": "dash"},
                marker={"size": 7, "symbol": "diamond"},
                hovertemplate="Epoch %{x:.2f}<br>Eval Loss: %{y:.4f}<extra></extra>",
            )
        )

    title = f"LLM Training Curve ({model_name})" if model_name else "LLM Training Curve"
    fig.update_layout(
        **_base_layout(title=title, height=360),
        xaxis_title="Epoch",
        yaxis_title="Loss (lower is better)",
        hovermode="x unified",
    )
    return fig


def build_rag_latency_breakdown_chart(eval_df: pd.DataFrame) -> go.Figure | None:
    """Stacked bar chart showing Retrieval vs Generation latency (ms) per RAG query."""
    if eval_df.empty or not {"query_id", "retrieval_ms", "generation_ms"}.issubset(eval_df.columns):
        return None

    q_ids = eval_df["query_id"].astype(str).tolist()
    questions = (
        eval_df["question"].astype(str).str.slice(0, 90).tolist()
        if "question" in eval_df.columns
        else q_ids
    )
    ret_ms = [float(v) for v in eval_df["retrieval_ms"].fillna(0.0).tolist()]
    gen_ms = [float(v) for v in eval_df["generation_ms"].fillna(0.0).tolist()]

    fig = go.Figure(
        data=[
            go.Bar(
                name="Retrieval (ms)",
                x=q_ids,
                y=ret_ms,
                customdata=questions,
                marker_color=_PALETTE[0],
                hovertemplate="<b>%{x}</b><br>%{customdata}<br>Retrieval: %{y:.2f} ms<extra></extra>",
            ),
            go.Bar(
                name="Generation (ms)",
                x=q_ids,
                y=gen_ms,
                customdata=questions,
                marker_color=_PALETTE[2],
                hovertemplate="<b>%{x}</b><br>%{customdata}<br>Generation: %{y:.2f} ms<extra></extra>",
            ),
        ]
    )
    fig.update_layout(
        **_base_layout(title="RAG Latency Breakdown per Query (Retrieval vs Generation)", height=360),
        barmode="stack",
        xaxis_title="Evaluation Query",
        yaxis_title="Latency (ms, lower is faster)",
        xaxis={"type": "category", "automargin": True},
    )
    return fig


def build_rag_retrieval_scores_chart(eval_df: pd.DataFrame) -> go.Figure | None:
    """Grouped bar chart of Recall@K, MRR, and Groundedness across RAG evaluation queries."""
    if eval_df.empty or "query_id" not in eval_df.columns:
        return None

    q_ids = eval_df["query_id"].astype(str).tolist()
    questions = (
        eval_df["question"].astype(str).str.slice(0, 90).tolist()
        if "question" in eval_df.columns
        else q_ids
    )

    series_specs = [
        ("recall_at_k", "Recall@K", _PALETTE[0]),
        ("mrr", "MRR", _PALETTE[1]),
        ("groundedness", "Groundedness", _PALETTE[2]),
    ]
    traces: list[go.Bar] = []
    for col, label, color in series_specs:
        if col not in eval_df.columns:
            continue
        series = pd.to_numeric(eval_df[col], errors="coerce")
        if series.dropna().empty:
            continue
        vals = [None if pd.isna(v) else float(v) for v in series.tolist()]
        traces.append(
            go.Bar(
                name=label,
                x=q_ids,
                y=vals,
                customdata=questions,
                marker_color=color,
                hovertemplate=f"<b>%{{x}}</b><br>%{{customdata}}<br>{label}: %{{y:.3f}}<extra></extra>",
            )
        )

    if not traces:
        return None

    fig = go.Figure(data=traces)
    fig.update_layout(
        **_base_layout(title="RAG Quality Metrics per Query (Recall@K, MRR, Groundedness)", height=360),
        barmode="group",
        xaxis_title="Evaluation Query",
        yaxis_title="Score (0.0 – 1.0, higher is better)",
        xaxis={"type": "category", "automargin": True},
        yaxis={"range": [0.0, 1.08]},
    )
    return fig


def build_llm_prompt_benchmark_score_chart(comparison_df: pd.DataFrame) -> go.Figure | None:
    """Grouped bar chart comparing Base vs. Fine-Tuned quality scores per benchmark prompt."""
    if comparison_df.empty or "prompt_id" not in comparison_df.columns:
        return None

    pids = comparison_df["prompt_id"].astype(str).tolist()
    prompts = (
        comparison_df["prompt"].astype(str).str.slice(0, 90).tolist()
        if "prompt" in comparison_df.columns
        else pids
    )
    traces: list[go.Bar] = []
    for col, label, color in (
        ("base_score", "Base Model", _PALETTE[4]),
        ("tuned_score", "Fine-Tuned Adapter", _PALETTE[0]),
    ):
        if col not in comparison_df.columns:
            continue
        series = pd.to_numeric(comparison_df[col], errors="coerce")
        if series.dropna().empty:
            continue
        vals = [None if pd.isna(v) else float(v) for v in series.tolist()]
        traces.append(
            go.Bar(
                name=label,
                x=pids,
                y=vals,
                customdata=prompts,
                marker_color=color,
                hovertemplate=f"<b>%{{x}}</b><br>%{{customdata}}<br>{label}: %{{y:.3f}}<extra></extra>",
            )
        )
    if not traces:
        return None

    fig = go.Figure(data=traces)
    fig.update_layout(
        **_base_layout(title="LLM Prompt Benchmark — Quality Score (Base vs. Tuned)", height=360),
        barmode="group",
        xaxis_title="Prompt ID",
        yaxis_title="Score (0.0 – 1.0, higher is better)",
        xaxis={"type": "category", "automargin": True},
        yaxis={"range": [0.0, 1.08]},
    )
    return fig


def build_llm_prompt_benchmark_speed_chart(comparison_df: pd.DataFrame) -> go.Figure | None:
    """Grouped bar chart comparing Base vs. Fine-Tuned decode speed (tokens/s) per prompt."""
    if comparison_df.empty or "prompt_id" not in comparison_df.columns:
        return None

    pids = comparison_df["prompt_id"].astype(str).tolist()
    prompts = (
        comparison_df["prompt"].astype(str).str.slice(0, 90).tolist()
        if "prompt" in comparison_df.columns
        else pids
    )
    traces: list[go.Bar] = []
    for col, label, color in (
        ("base_decode_tok_s", "Base Model (tok/s)", _PALETTE[4]),
        ("tuned_decode_tok_s", "Fine-Tuned Adapter (tok/s)", _PALETTE[2]),
    ):
        if col not in comparison_df.columns:
            continue
        series = pd.to_numeric(comparison_df[col], errors="coerce")
        if series.dropna().empty:
            continue
        vals = [None if pd.isna(v) else float(v) for v in series.tolist()]
        traces.append(
            go.Bar(
                name=label,
                x=pids,
                y=vals,
                customdata=prompts,
                marker_color=color,
                hovertemplate=f"<b>%{{x}}</b><br>%{{customdata}}<br>{label}: %{{y:.1f}} tok/s<extra></extra>",
            )
        )
    if not traces:
        return None

    fig = go.Figure(data=traces)
    fig.update_layout(
        **_base_layout(title="LLM Prompt Benchmark — Decode Speed (tokens/sec)", height=360),
        barmode="group",
        xaxis_title="Prompt ID",
        yaxis_title="Decode Throughput (tokens/s, higher is faster)",
        xaxis={"type": "category", "automargin": True},
    )
    return fig
