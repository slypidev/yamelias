"""End-to-end and single-stage pipeline orchestrator with lazy imports and bounded concurrency."""

from __future__ import annotations

import uuid
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from pathlib import Path
from typing import Any, Literal

import pandas as pd

from yamelias.core.config import PipelineConfig, RuntimeConfig, load_and_validate_config
from yamelias.core.manifest import sha256_dataframe, write_manifest
from yamelias.core.plugins import PluginRegistry
from yamelias.core.storage import StorageAdapter
from yamelias.report.engine import ReportEngine

StageName = Literal["preprocessing", "topic_modeling", "classification"]


def _execute_topic_stage(
    corpus_df: pd.DataFrame,
    cfg: PipelineConfig,
    runtime: RuntimeConfig,
    run_dir: Path,
    *,
    use_spacy_topic: bool,
) -> dict[str, Any]:
    from yamelias.report.charts import build_topic_trials_chart
    from yamelias.topic.pipeline import run_topic_modeling

    topic_dir = run_dir / "topic_modeling"
    topic_dir.mkdir(parents=True, exist_ok=True)
    topic_summaries = run_topic_modeling(
        corpus_df.copy(),
        cfg.topic_modeling,
        runtime,
        use_spacy=use_spacy_topic,
        render_pyldavis=True,
    )
    rep = ReportEngine(title="Topic Modeling Report", output_dir=topic_dir)
    for item in topic_summaries:
        rep.add_label(item.label, hide_label_badge=False)
        engine_label = item.engine.upper()
        section_title = f"Best {engine_label} Summary"
        rep.add_section(item.label, section_title)
        if item.engine == "nmf" and item.reconstruction_error is not None:
            rep.add_text(
                item.label,
                section_title,
                f"Best K={item.best_num_topics} | Coherence={item.best_coherence:.4f} | "
                f"Reconstruction Error={item.reconstruction_error:.4f}",
            )
            rep.add_table(
                item.label,
                section_title,
                columns=["topic_id", "top_terms"],
                rows=[{"topic_id": tid, "top_terms": terms} for tid, terms in item.top_terms],
            )
        else:
            rep.add_text(
                item.label,
                section_title,
                f"Best K={item.best_num_topics} | Coherence={item.best_coherence:.4f} | "
                f"Log-Perplexity={item.best_log_perplexity:.4f} (Perplexity={item.best_perplexity:.2f})",
            )
        if item.trials:
            rep.add_plotly(
                item.label,
                section_title,
                build_topic_trials_chart(item.trials, label=item.label, engine=item.engine),
                height=360,
                title=f"Topic sweep - {item.label}",
            )
        if item.pyldavis_html:
            rep.add_html(
                item.label,
                section_title,
                item.pyldavis_html,
                use_iframe=True,
                title=f"pyLDAvis - {item.label}",
            )
    html_p, _ = rep.render()
    return {"report": str(html_p)}


def _execute_classification_stage(
    corpus_df: pd.DataFrame,
    cfg: PipelineConfig,
    runtime: RuntimeConfig,
    run_dir: Path,
) -> dict[str, Any]:
    from yamelias.classification.pipeline import run_classification
    from yamelias.report.charts import (
        build_classification_comparison_chart,
        build_confusion_matrix_chart,
        build_efficiency_scatter_chart,
    )

    cls_dir = run_dir / "classification"
    cls_dir.mkdir(parents=True, exist_ok=True)
    cls_result = run_classification(
        corpus_df.copy(),
        cfg.classification,
        runtime,
        output_dir=cls_dir,
    )
    artifacts = {f"model:{slug}": info["sha256"] for slug, info in cls_result.model_artifacts.items()}

    rep = ReportEngine(title="Classification Report", output_dir=cls_dir)
    rep.add_label("Model Comparison", hide_label_badge=True)
    if not cls_result.results_df.empty:
        top = cls_result.results_df.iloc[0]
        rep.add_section("Model Comparison", "Overview & Interactive Charts")
        rep.add_metrics(
            "Model Comparison",
            "Overview & Interactive Charts",
            [
                {"label": "Best Model", "value": f"{top['vectorizer']} · {top['model_name']}"},
                {"label": "Best Test F1", "value": f"{float(top['test_f1_macro']):.4f}", "tone": "pos"},
                {"label": "Best Test Accuracy", "value": f"{float(top['test_accuracy']):.4f}"},
                {"label": "Pipelines Evaluated", "value": str(len(cls_result.results_df))},
            ],
        )
        rep.add_plotly(
            "Model Comparison",
            "Overview & Interactive Charts",
            build_classification_comparison_chart(cls_result.results_df),
            height=420,
            title="Classification Performance Comparison",
        )
        if cls_result.best_confusion_matrix and cls_result.label_classes and cls_result.best_model_slug:
            rep.add_plotly(
                "Model Comparison",
                "Overview & Interactive Charts",
                build_confusion_matrix_chart(
                    cls_result.best_confusion_matrix,
                    cls_result.label_classes,
                    model_slug=cls_result.best_model_slug,
                ),
                height=380,
                title="Best Model Confusion Matrix",
            )
        if len(cls_result.results_df) >= 2:
            rep.add_plotly(
                "Model Comparison",
                "Overview & Interactive Charts",
                build_efficiency_scatter_chart(cls_result.results_df),
                height=380,
                title="F1 vs Fit Time Trade-off",
            )
    rep.add_section("Model Comparison", "Metrics Table")
    rep.add_df_as_table("Model Comparison", "Metrics Table", cls_result.results_df)
    if not cls_result.failures_df.empty:
        rep.add_section("Model Comparison", "Misclassified Examples")
        rep.add_df_as_table("Model Comparison", "Misclassified Examples", cls_result.failures_df)
    html_p, _ = rep.render()
    return {
        "report": str(html_p),
        "artifacts": artifacts,
        "label_classes": cls_result.label_classes,
        "model_paths": {slug: info["path"] for slug, info in cls_result.model_artifacts.items()},
    }


def run_pipeline(
    config_path: str | Path,
    *,
    only_stage: StageName | None = None,
    detect_language: bool = True,
    use_spacy_topic: bool = True,
    plugin_registry: PluginRegistry | None = None,
) -> dict[str, Any]:
    """Validate and execute enabled stages (or a single ``only_stage``) in ``config_path``."""
    cfg = load_and_validate_config(
        config_path,
        check_files=(only_stage in (None, "preprocessing")),
    )
    registry = plugin_registry if plugin_registry is not None else PluginRegistry()
    if plugin_registry is None:
        registry.load_from_entry_points(cfg.plugins)

    storage = StorageAdapter(cfg.storage)
    run_id = f"run_{datetime.now().strftime('%Y-%m-%d_%H-%M-%S')}_{uuid.uuid4().hex[:6]}"
    run_dir = Path(cfg.runtime.experiments_dir) / run_id
    run_dir.mkdir(parents=True, exist_ok=True)

    run_prep = cfg.preprocessing.enabled if only_stage is None else (only_stage == "preprocessing")
    run_topic = cfg.topic_modeling.enabled if only_stage is None else (only_stage == "topic_modeling")
    run_cls = cfg.classification.enabled if only_stage is None else (only_stage == "classification")

    summary: dict[str, Any] = {
        "run_id": run_id,
        "run_dir": str(run_dir),
        "corpus_rows": 0,
        "reports": [],
        "model_paths": {},
    }
    artifacts_map: dict[str, str] = {}
    model_metadata: dict[str, Any] = {}
    corpus_df: pd.DataFrame | None = None

    # Stage 1: Preprocessing
    if run_prep:
        from yamelias.preprocessing.pipeline import run_preprocessing

        prep_dir = run_dir / "preprocessing"
        prep_dir.mkdir(parents=True, exist_ok=True)

        corpus_df, profiles = run_preprocessing(
            cfg.preprocessing,
            detect_language=detect_language,
            random_state=cfg.runtime.random_state,
            plugin_registry=registry,
        )
        storage.write(corpus_df)
        summary["corpus_rows"] = len(corpus_df)

        if profiles:
            from yamelias.report.charts import build_label_distribution_chart

            rep = ReportEngine(title="Preprocessing Report", output_dir=prep_dir)
            for entry in profiles:
                src = entry["source"]
                rep.add_label(src, hide_label_badge=False)
                rep.add_section(src, "Before vs After Cleaning")
                rep.add_metrics(
                    src,
                    "Before vs After Cleaning",
                    [
                        {"label": "Rows Before", "value": str(entry["before"].get("total_rows", 0))},
                        {"label": "Rows After", "value": str(entry["after"].get("total_rows", 0))},
                        {
                            "label": "Avg Words (Before → After)",
                            "value": f"{entry['before'].get('avg_word_count', 0)} → {entry['after'].get('avg_word_count', 0)}",
                        },
                    ],
                )
                rep.add_plotly(
                    src,
                    "Before vs After Cleaning",
                    build_label_distribution_chart(
                        entry["before"].get("label_distribution"),
                        entry["after"].get("label_distribution"),
                        source_name=src,
                    ),
                    height=360,
                    title=f"Label distribution - {src}",
                )
                rep.add_table(
                    src,
                    "Before vs After Cleaning",
                    columns=["phase", "total_rows", "sampled_rows", "null_text_rows", "avg_word_count"],
                    rows=[
                        {"phase": "before", **{k: v for k, v in entry["before"].items() if k != "label_distribution"}},
                        {"phase": "after", **{k: v for k, v in entry["after"].items() if k != "label_distribution"}},
                    ],
                )
            html_p, _ = rep.render()
            summary["reports"].append(str(html_p))

    if (run_topic or run_cls or cfg.wordclouds.enabled) and corpus_df is None:
        corpus_df = storage.read()
        summary["corpus_rows"] = len(corpus_df)

    input_hash = sha256_dataframe(corpus_df) if corpus_df is not None else None

    if cfg.wordclouds.enabled and corpus_df is not None and only_stage in (None, "preprocessing", "topic_modeling"):
        from yamelias.report.wordclouds import build_wordcloud_html_widget, generate_wordclouds

        wc_dir = run_dir / "artifacts" / "wordclouds"
        wc_artifacts = generate_wordclouds(
            corpus_df,
            cfg.wordclouds,
            output_dir=wc_dir,
            random_state=cfg.runtime.random_state,
        )
        if wc_artifacts:
            wc_rep = ReportEngine(title="Wordclouds Report", output_dir=wc_dir)
            for art in wc_artifacts:
                artifacts_map[f"wordcloud:{art.name}"] = art.sha256
                wc_rep.add_label(art.label, hide_label_badge=False)
                wc_rep.add_section(art.label, "Wordcloud")
                wc_rep.add_html(
                    art.label,
                    "Wordcloud",
                    build_wordcloud_html_widget(art),
                    use_iframe=False,
                    trusted=True,
                )
            wc_html, _ = wc_rep.render()
            summary["reports"].append(str(wc_html))
            summary["wordclouds"] = [str(art.image_path) for art in wc_artifacts]

    # Stages 2 & 3: Topic Modeling and Classification (concurrent only when n_jobs >= 2)
    if (
        run_topic
        and run_cls
        and cfg.runtime.parallel_stages
        and cfg.runtime.n_jobs >= 2
        and corpus_df is not None
    ):
        per_stage_runtime = cfg.runtime.model_copy(
            update={"n_jobs": max(1, cfg.runtime.n_jobs // 2)}
        )
        with ThreadPoolExecutor(max_workers=2) as pool:
            topic_fut = pool.submit(
                _execute_topic_stage,
                corpus_df,
                cfg,
                per_stage_runtime,
                run_dir,
                use_spacy_topic=use_spacy_topic,
            )
            cls_fut = pool.submit(
                _execute_classification_stage,
                corpus_df,
                cfg,
                per_stage_runtime,
                run_dir,
            )
            topic_out = topic_fut.result()
            cls_out = cls_fut.result()
        summary["reports"].extend([topic_out["report"], cls_out["report"]])
        artifacts_map.update(cls_out["artifacts"])
        summary["model_paths"].update(cls_out["model_paths"])
        model_metadata["label_classes"] = cls_out["label_classes"]
    else:
        if run_topic and corpus_df is not None:
            topic_out = _execute_topic_stage(
                corpus_df, cfg, cfg.runtime, run_dir, use_spacy_topic=use_spacy_topic
            )
            summary["reports"].append(topic_out["report"])
        if run_cls and corpus_df is not None:
            cls_out = _execute_classification_stage(corpus_df, cfg, cfg.runtime, run_dir)
            summary["reports"].append(cls_out["report"])
            artifacts_map.update(cls_out["artifacts"])
            summary["model_paths"].update(cls_out["model_paths"])
            model_metadata["label_classes"] = cls_out["label_classes"]

    if cfg.preprocessing.datasets:
        first_ds = cfg.preprocessing.datasets[0]
        model_metadata["cleaning_config"] = first_ds.config.model_dump(mode="json")
        if first_ds.variables.stopwords:
            model_metadata["extra_stopwords"] = list(first_ds.variables.stopwords)
        if first_ds.config.transforms:
            from yamelias.preprocessing.registry import list_builtin_transforms

            builtins = set(list_builtin_transforms())
            used_prep_plugins = [
                name for name in first_ds.config.transforms if name not in builtins
            ]
            if used_prep_plugins:
                model_metadata["preprocessor_plugins"] = used_prep_plugins

    manifest_path = write_manifest(
        run_dir,
        config=cfg,
        input_hash=input_hash,
        artifacts=artifacts_map,
        plugins=registry.active_versions(),
        model_metadata=model_metadata or None,
    )
    summary["manifest"] = str(manifest_path)
    return summary
