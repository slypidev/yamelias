"""End-to-end pipeline orchestrator with lazy stage imports and manifest recording."""

from __future__ import annotations

import uuid
from datetime import datetime
from pathlib import Path
from typing import Any

from yamelias.core.config import load_and_validate_config
from yamelias.core.manifest import sha256_dataframe, write_manifest
from yamelias.core.storage import StorageAdapter
from yamelias.report.engine import ReportEngine


def run_pipeline(
    config_path: str | Path,
    *,
    detect_language: bool = True,
    use_spacy_topic: bool = True,
) -> dict[str, Any]:
    """Validate and execute all enabled stages in ``config_path``."""
    cfg = load_and_validate_config(config_path, check_files=True)
    storage = StorageAdapter(cfg.storage)

    run_id = f"run_{datetime.now().strftime('%Y-%m-%d_%H-%M-%S')}_{uuid.uuid4().hex[:6]}"
    run_dir = Path(cfg.runtime.experiments_dir) / run_id
    run_dir.mkdir(parents=True, exist_ok=True)

    summary: dict[str, Any] = {
        "run_id": run_id,
        "run_dir": str(run_dir),
        "corpus_rows": 0,
        "reports": [],
    }
    artifacts_map: dict[str, str] = {}
    corpus_df = None

    # Stage 1: Preprocessing (lazy import)
    if cfg.preprocessing.enabled:
        from yamelias.preprocessing.pipeline import run_preprocessing

        prep_dir = run_dir / "preprocessing"
        prep_dir.mkdir(parents=True, exist_ok=True)

        corpus_df, profiles = run_preprocessing(
            cfg.preprocessing,
            detect_language=detect_language,
            random_state=cfg.runtime.random_state,
        )
        storage.write(corpus_df)
        summary["corpus_rows"] = len(corpus_df)

        if profiles:
            rep = ReportEngine(title="Preprocessing Report", output_dir=prep_dir)
            for entry in profiles:
                src = entry["source"]
                rep.add_label(src, hide_label_badge=False)
                rep.add_section(src, "Before vs After Cleaning")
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

    # Load corpus from storage if needed by downstream enabled stages
    if (cfg.topic_modeling.enabled or cfg.classification.enabled) and corpus_df is None:
        corpus_df = storage.read()
        summary["corpus_rows"] = len(corpus_df)

    input_hash = sha256_dataframe(corpus_df) if corpus_df is not None else None

    # Stage 2: Topic Modeling (lazy import)
    if cfg.topic_modeling.enabled and corpus_df is not None:
        from yamelias.topic.pipeline import run_topic_modeling

        topic_dir = run_dir / "topic_modeling"
        topic_dir.mkdir(parents=True, exist_ok=True)
        topic_summaries = run_topic_modeling(
            corpus_df,
            cfg.topic_modeling,
            cfg.runtime,
            use_spacy=use_spacy_topic,
            render_pyldavis=True,
        )
        rep = ReportEngine(title="Topic Modeling Report", output_dir=topic_dir)
        for item in topic_summaries:
            rep.add_label(item.label, hide_label_badge=False)
            rep.add_section(item.label, "Best LDA Summary")
            rep.add_text(
                item.label,
                "Best LDA Summary",
                f"Best K={item.best_num_topics} | Coherence={item.best_coherence:.4f} | "
                f"Log-Perplexity={item.best_log_perplexity:.4f} (Perplexity={item.best_perplexity:.2f})",
            )
            if item.pyldavis_html:
                rep.add_html(
                    item.label,
                    "Best LDA Summary",
                    item.pyldavis_html,
                    use_iframe=True,
                    title=f"pyLDAvis - {item.label}",
                )
        html_p, _ = rep.render()
        summary["reports"].append(str(html_p))

    # Stage 3: Classification (lazy import)
    if cfg.classification.enabled and corpus_df is not None:
        from yamelias.classification.pipeline import run_classification

        cls_dir = run_dir / "classification"
        cls_dir.mkdir(parents=True, exist_ok=True)
        cls_result = run_classification(
            corpus_df,
            cfg.classification,
            cfg.runtime,
            output_dir=cls_dir,
        )
        for slug, info in cls_result.model_artifacts.items():
            artifacts_map[f"model:{slug}"] = info["sha256"]

        rep = ReportEngine(title="Classification Report", output_dir=cls_dir)
        rep.add_label("Model Comparison", hide_label_badge=True)
        rep.add_section("Model Comparison", "Metrics Table")
        rep.add_df_as_table("Model Comparison", "Metrics Table", cls_result.results_df)
        if not cls_result.failures_df.empty:
            rep.add_section("Model Comparison", "Misclassified Examples")
            rep.add_df_as_table("Model Comparison", "Misclassified Examples", cls_result.failures_df)
        html_p, _ = rep.render()
        summary["reports"].append(str(html_p))

    manifest_path = write_manifest(
        run_dir,
        config=cfg,
        input_hash=input_hash,
        artifacts=artifacts_map,
    )
    summary["manifest"] = str(manifest_path)
    return summary
