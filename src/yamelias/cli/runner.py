"""End-to-end and single-stage pipeline orchestrator with lazy imports and bounded concurrency."""

from __future__ import annotations

import uuid
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from pathlib import Path
from typing import Any, Literal

import pandas as pd

from yamelias.core.benchmark import RunBenchmarkTracker, count_corpus_tokens
from yamelias.core.config import PipelineConfig, RuntimeConfig, load_and_validate_config
from yamelias.core.manifest import sha256_dataframe, sha256_file, write_manifest
from yamelias.core.plugins import PluginRegistry
from yamelias.core.storage import StorageAdapter
from yamelias.report.engine import ReportEngine

StageName = Literal["preprocessing", "topic_modeling", "classification", "llm", "rag"]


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
    if not topic_summaries:
        rep.add_label("Diagnostics", hide_label_badge=True)
        rep.add_section("Diagnostics", "Topic Modeling Status")
        rep.add_text(
            "Diagnostics",
            "Topic Modeling Status",
            "No documents were available for topic modeling after preprocessing/balancing.",
        )
    for item in topic_summaries:
        rep.add_label(item.label, hide_label_badge=False)
        engine_label = item.engine.upper()
        if item.skipped_reason:
            rep.add_section(item.label, f"{engine_label} Skipped (Diagnostic)")
            rep.add_text(item.label, f"{engine_label} Skipped (Diagnostic)", item.skipped_reason)
            continue
        section_title = f"Best {engine_label} Summary"
        rep.add_section(item.label, section_title)
        if item.warning_note:
            rep.add_text(item.label, section_title, f"Warning: {item.warning_note}")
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
        build_efficiency_scatter_chart,
        build_ensemble_tournament_chart,
        build_fails_per_model_chart,
        build_failures_per_text_dist_chart,
        build_interactive_confusion_matrix_chart,
        build_overfitting_gap_chart,
        build_train_vs_test_f1_chart,
        summarize_hardest_texts,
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
    model_paths = {slug: info["path"] for slug, info in cls_result.model_artifacts.items()}
    ens_res = cls_result.ensemble_result
    if ens_res is not None:
        for slug, info in ens_res.model_artifacts.items():
            artifacts[f"ensemble:{slug}"] = info["sha256"]
            model_paths[slug] = info["path"]

    rep = ReportEngine(title="Classification Report", output_dir=cls_dir)
    rep.add_label("Model Performance", hide_label_badge=True)
    if not cls_result.results_df.empty:
        top = cls_result.results_df.iloc[0]
        gap_val = float(top["f1_gap"]) if "f1_gap" in top and pd.notna(top["f1_gap"]) else 0.0
        gap_tone = "neg" if gap_val < -0.05 else "pos"
        rep.add_section("Model Performance", "Overview & Score Comparison")
        rep.add_metrics(
            "Model Performance",
            "Overview & Score Comparison",
            [
                {"label": "Best Model", "value": f"{top['vectorizer']} · {top['model_name']}"},
                {"label": "Best Test F1", "value": f"{float(top['test_f1_macro']):.4f}", "tone": "pos"},
                {
                    "label": "Test − Train F1 Gap",
                    "value": f"{gap_val:+.4f}",
                    "delta": "Overfit warning" if gap_val < -0.05 else "Healthy generalization",
                    "tone": gap_tone,
                },
                {"label": "Pipelines Evaluated", "value": str(len(cls_result.results_df))},
            ],
        )
        if cls_result.dropped_classes:
            dropped_str = ", ".join(f"{k} ({v})" for k, v in sorted(cls_result.dropped_classes.items()))
            rep.add_text(
                "Model Performance",
                "Overview & Score Comparison",
                f"Dropped rare class(es) below min_class_samples={cfg.classification.min_class_samples}: {dropped_str}.",
            )
        rep.add_plotly(
            "Model Performance",
            "Overview & Score Comparison",
            build_classification_comparison_chart(cls_result.results_df),
            height=430,
            title="Test F1, Accuracy & CV Score",
        )

        rep.add_section(
            "Model Performance",
            "Train vs Test & Overfitting Pitfalls",
            description="Compare in-sample vs held-out F1 to detect overfitting beyond -0.05 (moderate) or -0.12 (severe).",
        )
        rep.add_plotly(
            "Model Performance",
            "Train vs Test & Overfitting Pitfalls",
            build_train_vs_test_f1_chart(cls_result.results_df),
            title="Train vs Test F1 by Pipeline",
        )
        rep.add_plotly(
            "Model Performance",
            "Train vs Test & Overfitting Pitfalls",
            build_overfitting_gap_chart(cls_result.results_df),
            title="Overfitting Gap (Test F1 − Train F1)",
        )

        if len(cls_result.results_df) >= 2:
            rep.add_section("Model Performance", "Execution Efficiency")
            rep.add_plotly(
                "Model Performance",
                "Execution Efficiency",
                build_efficiency_scatter_chart(cls_result.results_df),
                title="Test F1 vs Fit Time (Median Quadrants)",
            )

        rep.add_section("Model Performance", "Run Options Summary", collapsed=True)
        rep.add_table(
            "Model Performance",
            "Run Options Summary",
            columns=["option", "value"],
            rows=[
                {"option": "split.strategy", "value": str(cfg.classification.split.strategy)},
                {"option": "test_size", "value": str(cfg.classification.test_size)},
                {"option": "elements", "value": str(cfg.classification.elements)},
                {"option": "balance_scope", "value": str(cfg.classification.balance_scope)},
                {"option": "balance_strategy", "value": str(cfg.classification.balance_strategy)},
                {"option": "min_class_samples", "value": str(cfg.classification.min_class_samples)},
                {"option": "cv.method", "value": f"{cfg.classification.cv.method} ({cfg.classification.cv.parameters})"},
                {"option": "search.method", "value": f"{cfg.classification.search.method} ({cfg.classification.search.parameters})"},
                {"option": "random_state", "value": str(runtime.random_state)},
            ],
        )

    if ens_res is not None:
        rep.add_label("Ensemble Tournament", hide_label_badge=True)
        if not ens_res.results_df.empty:
            champ = ens_res.results_df.iloc[0]
            delta = float(champ.get("delta_vs_best_base", 0.0))
            delta_tone = "pos" if delta > 0 else ("neg" if delta < 0 else "")
            rep.add_section(
                "Ensemble Tournament",
                "Tournament Champion & Comparison",
                description=(
                    "Base members selected strictly by train-CV score (zero test leakage) "
                    "and compared head-to-head against the best individual base model."
                ),
            )
            rep.add_metrics(
                "Ensemble Tournament",
                "Tournament Champion & Comparison",
                [
                    {"label": "Tournament Champion", "value": str(champ["ensemble_id"]).removeprefix("ensemble_")},
                    {"label": "Champion Test F1", "value": f"{float(champ['test_f1_macro']):.4f}", "tone": "pos"},
                    {
                        "label": "Delta vs Best Base",
                        "value": f"{delta:+.4f}",
                        "delta": f"Base: {ens_res.best_base_slug} ({ens_res.best_base_test_f1:.4f})",
                        "tone": delta_tone,
                    },
                    {"label": "Ensembles Evaluated", "value": str(len(ens_res.results_df))},
                ],
            )
            rep.add_plotly(
                "Ensemble Tournament",
                "Tournament Champion & Comparison",
                build_ensemble_tournament_chart(
                    ens_res.results_df,
                    best_base_f1=ens_res.best_base_test_f1,
                    best_base_slug=ens_res.best_base_slug,
                ),
                title="Ensemble Contenders vs Best Single Model",
            )
            rep.add_section("Ensemble Tournament", "Tournament Leaderboard")
            rep.add_df_as_table("Ensemble Tournament", "Tournament Leaderboard", ens_res.results_df)
        else:
            rep.add_section("Ensemble Tournament", "Tournament Diagnostics")
            rep.add_text(
                "Ensemble Tournament",
                "Tournament Diagnostics",
                "No ensemble contenders completed evaluation.",
            )
        if ens_res.skipped_notes:
            rep.add_section("Ensemble Tournament", "Skipped Contenders & Notes", collapsed=True)
            rep.add_text(
                "Ensemble Tournament",
                "Skipped Contenders & Notes",
                "\n".join(ens_res.skipped_notes),
            )

    combined_cms = dict(cls_result.confusion_matrices)
    if ens_res is not None and ens_res.confusion_matrices:
        combined_cms.update(ens_res.confusion_matrices)

    if combined_cms and cls_result.label_classes:
        rep.add_label("Confusion Matrix", hide_label_badge=True)
        rep.add_section(
            "Confusion Matrix",
            "Interactive Per-Model Confusion Matrix",
            description="Use the dropdown inside the chart to inspect any evaluated vectorizer × model pipeline or ensemble.",
        )
        rep.add_plotly(
            "Confusion Matrix",
            "Interactive Per-Model Confusion Matrix",
            build_interactive_confusion_matrix_chart(
                combined_cms,
                cls_result.label_classes,
            ),
            height=440 if len(combined_cms) > 1 else 390,
            title="Per-Model Confusion Matrix",
        )

    rep.add_label("Failure Analysis", hide_label_badge=True)
    if not cls_result.failures_df.empty:
        rep.add_section("Failure Analysis", "Error Charts & Consensus")
        rep.add_plotly(
            "Failure Analysis",
            "Error Charts & Consensus",
            build_fails_per_model_chart(cls_result.failures_df),
            title="Misclassifications per Model",
        )
        rep.add_plotly(
            "Failure Analysis",
            "Error Charts & Consensus",
            build_failures_per_text_dist_chart(cls_result.failures_df),
            height=340,
            title="Error Consensus Across Models",
        )
        hardest_df = summarize_hardest_texts(cls_result.failures_df, max_rows=50)
        if not hardest_df.empty:
            rep.add_section(
                "Failure Analysis",
                "Hardest Texts (Most Models Failed)",
                description="Test examples missed by multiple models — inspect for noisy or mislabeled ground truth.",
            )
            rep.add_df_as_table("Failure Analysis", "Hardest Texts (Most Models Failed)", hardest_df, max_rows=50)
        rep.add_section("Failure Analysis", "All Misclassified Examples", collapsed=True)
        rep.add_df_as_table("Failure Analysis", "All Misclassified Examples", cls_result.failures_df, max_rows=100)
    else:
        rep.add_section("Failure Analysis", "Error Summary")
        rep.add_text("Failure Analysis", "Error Summary", "Zero misclassifications recorded on the held-out test set.")

    rep.add_label("Metrics Table", hide_label_badge=True)
    rep.add_section("Metrics Table", "Full Classification Metrics")
    rep.add_df_as_table("Metrics Table", "Full Classification Metrics", cls_result.results_df)
    model_speeds: list[dict[str, Any]] = []
    if not cls_result.results_df.empty:
        for _, row in cls_result.results_df.iterrows():
            model_speeds.append(
                {
                    "pipeline": f"{row['vectorizer']} · {row['model_name']}",
                    "fit_seconds": row.get("fit_seconds", "—"),
                    "predict_seconds": row.get("predict_seconds", "—"),
                    "predict_docs_per_sec": row.get("predict_docs_per_sec", "—"),
                    "predict_ms_per_doc": row.get("predict_ms_per_doc", "—"),
                    "model_size_mb": row.get("model_size_mb", "—"),
                }
            )
    if ens_res is not None and not ens_res.results_df.empty:
        for _, row in ens_res.results_df.iterrows():
            model_speeds.append(
                {
                    "pipeline": str(row["ensemble_id"]),
                    "fit_seconds": row.get("fit_seconds", "—"),
                    "predict_seconds": row.get("predict_seconds", "—"),
                    "predict_docs_per_sec": row.get("predict_docs_per_sec", "—"),
                    "predict_ms_per_doc": row.get("predict_ms_per_doc", "—"),
                    "model_size_mb": row.get("model_size_mb", "—"),
                }
            )

    html_p, _ = rep.render()
    return {
        "report": str(html_p),
        "artifacts": artifacts,
        "label_classes": cls_result.label_classes,
        "model_paths": model_paths,
        "model_speeds": model_speeds,
    }


def _execute_llm_stage(
    corpus_df: pd.DataFrame,
    cfg: PipelineConfig,
    runtime: RuntimeConfig,
    run_dir: Path,
    *,
    backend_fn: Any = None,
    benchmark_generate_fn: Any = None,
) -> dict[str, Any]:
    from yamelias.llm.pipeline import run_llm_finetuning
    from yamelias.report.charts import (
        build_interactive_confusion_matrix_chart,
        build_llm_prompt_benchmark_score_chart,
        build_llm_prompt_benchmark_speed_chart,
        build_llm_training_curve_chart,
    )

    llm_dir = run_dir / "llm"
    llm_dir.mkdir(parents=True, exist_ok=True)
    llm_result = run_llm_finetuning(
        corpus_df.copy(),
        cfg.llm,
        runtime,
        output_dir=llm_dir,
        backend_fn=backend_fn,
        benchmark_generate_fn=benchmark_generate_fn,
    )
    artifacts = {f"llm:{k}": v["sha256"] for k, v in llm_result.artifacts.items()}
    m = llm_result.metrics

    rep = ReportEngine(title="LLM Fine-Tuning Report", output_dir=llm_dir)
    rep.add_label("LLM Evaluation", hide_label_badge=True)
    rep.add_section(
        "LLM Evaluation",
        "Headline Metrics & Efficiency",
        description=f"Task: {m.get('task', 'classification')} · Mode: {m['mode']} · Base model: {m['base_model']} · Device: {m['device_used']}",
    )
    speed_label = (
        f"{m['decode_tokens_per_sec']:,.1f} decode tok/s"
        if m.get("decode_tokens_per_sec") is not None
        else (
            f"{m['eval_subword_tokens_per_sec']:,.1f} eval tok/s"
            if m.get("eval_subword_tokens_per_sec") is not None
            else "n/a"
        )
    )
    kpi_cards: list[dict[str, Any]] = []
    if m.get("task") == "instruction_sft":
        eval_loss_v = m.get("eval_loss")
        eval_ppl_v = m.get("eval_perplexity")
        kpi_cards.append(
            {
                "label": "Held-Out Eval Loss",
                "value": f"{float(eval_loss_v):.4f}" if eval_loss_v is not None else "n/a",
                "delta": f"Perplexity: {float(eval_ppl_v):.2f}" if eval_ppl_v is not None else "",
                "tone": "pos",
            }
        )
    else:
        gap_val = float(m.get("f1_gap", 0.0))
        gap_tone = "neg" if gap_val < -0.05 else "pos"
        kpi_cards.extend(
            [
                {"label": "Test F1 Macro", "value": f"{float(m['test_f1_macro']):.4f}", "tone": "pos"},
                {
                    "label": "Test − Train F1 Gap",
                    "value": f"{gap_val:+.4f}",
                    "delta": "Overfit warning" if gap_val < -0.05 else "Healthy generalization",
                    "tone": gap_tone,
                },
            ]
        )
    kpi_cards.extend(
        [
            {
                "label": "Trainable Params",
                "value": f"{float(m['trainable_pct']):.2f}%",
                "delta": f"{int(m['trainable_params']):,} / {int(m['total_params']):,}",
            },
            {
                "label": "Subword Throughput",
                "value": speed_label,
                "delta": f"{float(m['predict_ms_per_doc']):.2f} ms/doc",
            },
        ]
    )
    if m.get("peak_vram_mb") is not None:
        kpi_cards.append({"label": "Peak GPU VRAM", "value": f"{float(m['peak_vram_mb']):.1f} MB"})
    rep.add_metrics("LLM Evaluation", "Headline Metrics & Efficiency", kpi_cards)

    if llm_result.dropped_classes:
        dropped_str = ", ".join(f"{k} ({v})" for k, v in sorted(llm_result.dropped_classes.items()))
        rep.add_text(
            "LLM Evaluation",
            "Headline Metrics & Efficiency",
            f"Dropped rare class(es) below min_class_samples={cfg.llm.min_class_samples}: {dropped_str}.",
        )
    if int(m.get("unparsed_predictions", 0)) > 0:
        rep.add_text(
            "LLM Evaluation",
            "Headline Metrics & Efficiency",
            f"Unparsed generative predictions: {int(m['unparsed_predictions'])} / {int(m['test_samples'])} "
            "(counted as misses in macro F1).",
        )

    if llm_result.epoch_history:
        rep.add_section("LLM Evaluation", "Training Loss Curve")
        rep.add_plotly(
            "LLM Evaluation",
            "Training Loss Curve",
            build_llm_training_curve_chart(llm_result.epoch_history, model_name=cfg.llm.base_model),
            title="Loss across training epochs",
        )

    if llm_result.confusion_matrix and llm_result.label_classes:
        rep.add_section("LLM Evaluation", "Confusion Matrix")
        rep.add_plotly(
            "LLM Evaluation",
            "Confusion Matrix",
            build_interactive_confusion_matrix_chart(
                {f"llm_{cfg.llm.mode}": llm_result.confusion_matrix},
                llm_result.label_classes,
            ),
            height=390,
            title="Held-out Test Confusion Matrix",
        )

    rep.add_section("LLM Evaluation", "Full Metrics & Config Summary", collapsed=True)
    rep.add_table(
        "LLM Evaluation",
        "Full Metrics & Config Summary",
        columns=["metric", "value"],
        rows=[{"metric": k, "value": str(v)} for k, v in m.items()],
    )

    if llm_result.prompt_benchmark is not None:
        pb = llm_result.prompt_benchmark
        pbm = pb.summary_metrics
        rep.add_label("Prompt Benchmark", hide_label_badge=True)
        rep.add_section(
            "Prompt Benchmark",
            "Base vs. Fine-Tuned Prompt Comparison",
            description=(
                f"Prompts: {pbm.get('prompts_evaluated', 0)} · "
                f"Variants: {' vs '.join(str(v) for v in pbm.get('variants_evaluated', []))}"
            ),
        )
        pb_cards: list[dict[str, Any]] = []
        if pbm.get("base_pass_rate") is not None and pbm.get("tuned_pass_rate") is not None:
            d_pr = float(pbm.get("pass_rate_delta", 0.0))
            pb_cards.append(
                {
                    "label": "Pass Rate (Base → Tuned)",
                    "value": f"{float(pbm['base_pass_rate']) * 100:.1f}% → {float(pbm['tuned_pass_rate']) * 100:.1f}%",
                    "delta": f"{d_pr * 100:+.1f} pp",
                    "tone": "pos" if d_pr >= 0 else "neg",
                }
            )
        if pbm.get("base_mean_score") is not None and pbm.get("tuned_mean_score") is not None:
            d_sc = float(pbm.get("score_delta", 0.0))
            pb_cards.append(
                {
                    "label": "Mean Prompt Score",
                    "value": f"{float(pbm['base_mean_score']):.3f} → {float(pbm['tuned_mean_score']):.3f}",
                    "delta": f"{d_sc:+.3f}",
                    "tone": "pos" if d_sc >= 0 else "neg",
                }
            )
        if pbm.get("base_mean_decode_tok_s") is not None and pbm.get("tuned_mean_decode_tok_s") is not None:
            pb_cards.append(
                {
                    "label": "Decode Speed (tok/s)",
                    "value": f"{float(pbm['base_mean_decode_tok_s']):.1f} → {float(pbm['tuned_mean_decode_tok_s']):.1f}",
                    "delta": "Base → Tuned",
                }
            )
        if pb_cards:
            rep.add_metrics("Prompt Benchmark", "Base vs. Fine-Tuned Prompt Comparison", pb_cards)

        score_fig = build_llm_prompt_benchmark_score_chart(pb.comparison_df)
        if score_fig is not None:
            rep.add_plotly(
                "Prompt Benchmark",
                "Base vs. Fine-Tuned Prompt Comparison",
                score_fig,
                title="Per-prompt Quality Score (Base vs. Tuned)",
            )
        speed_fig = build_llm_prompt_benchmark_speed_chart(pb.comparison_df)
        if speed_fig is not None:
            rep.add_plotly(
                "Prompt Benchmark",
                "Base vs. Fine-Tuned Prompt Comparison",
                speed_fig,
                title="Per-prompt Decode Throughput (tokens/s)",
            )
        rep.add_section("Prompt Benchmark", "Side-by-Side Prompt Outputs")
        rep.add_df_as_table(
            "Prompt Benchmark",
            "Side-by-Side Prompt Outputs",
            pb.comparison_df,
            max_rows=100,
        )

    if m.get("task") != "instruction_sft":
        rep.add_label("Failure Analysis", hide_label_badge=True)
        if not llm_result.failures_df.empty:
            rep.add_section("Failure Analysis", "Misclassified Examples")
            rep.add_df_as_table("Failure Analysis", "Misclassified Examples", llm_result.failures_df, max_rows=100)
        else:
            rep.add_section("Failure Analysis", "Error Summary")
            rep.add_text("Failure Analysis", "Error Summary", "Zero misclassifications recorded on the held-out test set.")

    html_p, _ = rep.render()
    return {
        "report": str(html_p),
        "artifacts": artifacts,
        "adapter_dir": str(llm_result.adapter_dir) if llm_result.adapter_dir else None,
        "metrics": m,
        "hardware_stats": llm_result.hardware_stats,
        "prompt_benchmark": llm_result.prompt_benchmark.summary_metrics if llm_result.prompt_benchmark else None,
    }


def _execute_rag_stage(
    corpus_df: pd.DataFrame,
    cfg: PipelineConfig,
    runtime: RuntimeConfig,
    run_dir: Path,
    *,
    embed_fn: Any = None,
    rerank_fn: Any = None,
    generate_fn: Any = None,
) -> dict[str, Any]:
    from yamelias.rag.pipeline import run_rag_pipeline
    from yamelias.report.charts import (
        build_rag_latency_breakdown_chart,
        build_rag_retrieval_scores_chart,
    )

    rag_dir = run_dir / "rag"
    rag_dir.mkdir(parents=True, exist_ok=True)
    rag_result = run_rag_pipeline(
        corpus_df.copy(),
        cfg.rag,
        runtime,
        output_dir=rag_dir,
        embed_fn=embed_fn,
        rerank_fn=rerank_fn,
        generate_fn=generate_fn,
    )
    artifacts = {f"rag:{k}": v["sha256"] for k, v in rag_result.artifacts.items()}
    m = rag_result.metrics

    rep = ReportEngine(title="RAG Evaluation Report", output_dir=rag_dir)
    rep.add_label("RAG Evaluation", hide_label_badge=True)
    rep.add_section(
        "RAG Evaluation",
        "Index & Retrieval Overview",
        description=(
            f"Embedder: {m['embedding_backend']} ({m['embedding_model']}) · "
            f"Store: {m['vector_store_backend']} · Retrieval: {m['retrieval_mode']} (top_k={m['top_k']}) · "
            f"Generator: {m['generator_backend']}"
        ),
    )

    recall_display = f"{float(m['mean_recall_at_k']):.3f}" if m.get("mean_recall_at_k") is not None else "n/a"
    mrr_display = f"{float(m['mean_mrr']):.3f}" if m.get("mean_mrr") is not None else "n/a"
    grounded_display = (
        f"{float(m['mean_groundedness']):.3f}" if m.get("mean_groundedness") is not None else "n/a"
    )
    ret_ms_display = (
        f"{float(m['mean_retrieval_ms']):.2f} ms" if m.get("mean_retrieval_ms") is not None else "n/a"
    )
    gen_ms_display = (
        f"{float(m['mean_generation_ms']):.2f} ms" if m.get("mean_generation_ms") is not None else "n/a"
    )

    kpi_cards: list[dict[str, Any]] = [
        {
            "label": "Indexed Chunks",
            "value": f"{int(m['total_chunks']):,}",
            "delta": f"{int(m['indexed_documents']):,} docs · {float(m['chunks_per_sec']):,.1f} chunks/s",
        },
        {
            "label": "Mean Recall@K",
            "value": recall_display,
            "delta": f"MRR: {mrr_display}",
            "tone": "pos" if (m.get("mean_recall_at_k") or 0.0) >= 0.7 else "neutral",
        },
        {
            "label": "Groundedness",
            "value": grounded_display,
            "delta": f"{int(m['evaluated_queries'])} queries ({m['eval_source']})",
            "tone": "pos" if (m.get("mean_groundedness") or 0.0) >= 0.7 else "neutral",
        },
        {
            "label": "Mean Latency",
            "value": f"{ret_ms_display} / {gen_ms_display}",
            "delta": "Retrieval / Generation",
        },
    ]
    if m.get("mean_decode_tokens_per_sec") is not None:
        kpi_cards.append(
            {
                "label": "Decode Throughput",
                "value": f"{float(m['mean_decode_tokens_per_sec']):,.1f} tok/s",
                "delta": str(m["generator_model"]),
            }
        )
    rep.add_metrics("RAG Evaluation", "Index & Retrieval Overview", kpi_cards)

    if rag_result.eval_source == "auto_self_retrieval":
        rep.add_text(
            "RAG Evaluation",
            "Index & Retrieval Overview",
            "Evaluation used automatic self-retrieval probes sampled from corpus titles/excerpts "
            "(provide rag.evaluation.queries in YAML for human-curated QA evaluation).",
        )
    elif rag_result.eval_source == "none":
        rep.add_text(
            "RAG Evaluation",
            "Index & Retrieval Overview",
            "RAG index built successfully with evaluation disabled (0 queries evaluated).",
        )

    eval_df = rag_result.query_results_df
    if not eval_df.empty:
        scores_fig = build_rag_retrieval_scores_chart(eval_df)
        if scores_fig is not None:
            rep.add_section("RAG Evaluation", "Retrieval Quality & Groundedness")
            rep.add_plotly(
                "RAG Evaluation",
                "Retrieval Quality & Groundedness",
                scores_fig,
                title="Per-query Recall@K, MRR, and Groundedness",
            )

        latency_fig = build_rag_latency_breakdown_chart(eval_df)
        if latency_fig is not None:
            rep.add_section("RAG Evaluation", "Latency Breakdown")
            rep.add_plotly(
                "RAG Evaluation",
                "Latency Breakdown",
                latency_fig,
                title="Retrieval vs Generation latency per query",
            )

        rep.add_label("Query Diagnostics", hide_label_badge=True)
        rep.add_section("Query Diagnostics", "Per-Query Results & Generated Answers")
        display_cols = [
            c
            for c in [
                "query_id",
                "question",
                "top_doc_id",
                "top_score",
                "recall_at_k",
                "mrr",
                "groundedness",
                "retrieval_ms",
                "generation_ms",
                "answer",
            ]
            if c in eval_df.columns
        ]
        rep.add_df_as_table(
            "Query Diagnostics",
            "Per-Query Results & Generated Answers",
            eval_df[display_cols],
            max_rows=100,
        )

    rep.add_section("RAG Evaluation", "Full Metrics & Chunking Summary", collapsed=True)
    rep.add_table(
        "RAG Evaluation",
        "Full Metrics & Chunking Summary",
        columns=["metric", "value"],
        rows=[{"metric": k, "value": str(v)} for k, v in m.items()],
    )

    html_p, _ = rep.render()
    return {
        "report": str(html_p),
        "artifacts": artifacts,
        "index_dir": str(rag_result.index_dir) if rag_result.index_dir else None,
        "metrics": m,
        "hardware_stats": rag_result.hardware_stats,
    }


def run_pipeline(
    config_path: str | Path,
    *,
    only_stage: StageName | None = None,
    detect_language: bool = True,
    use_spacy_topic: bool = True,
    plugin_registry: PluginRegistry | None = None,
    benchmark: bool | None = None,
    llm_backend_fn: Any = None,
    llm_benchmark_generate_fn: Any = None,
    rag_embed_fn: Any = None,
    rag_rerank_fn: Any = None,
    rag_generate_fn: Any = None,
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
    run_llm = cfg.llm.enabled if only_stage is None else (only_stage == "llm")
    run_rag = cfg.rag.enabled if only_stage is None else (only_stage == "rag")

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
    benchmark_enabled = cfg.runtime.benchmark if benchmark is None else bool(benchmark)
    tracker = (
        RunBenchmarkTracker(
            run_id=run_id,
            requested_device=cfg.runtime.device,
            n_jobs=cfg.runtime.n_jobs,
        )
        if benchmark_enabled
        else None
    )

    # Stage 1: Preprocessing
    if run_prep:
        from yamelias.preprocessing.pipeline import run_preprocessing

        prep_dir = run_dir / "preprocessing"
        prep_dir.mkdir(parents=True, exist_ok=True)

        if tracker is not None:
            with tracker.track("preprocessing") as bench_rec:
                corpus_df, profiles = run_preprocessing(
                    cfg.preprocessing,
                    detect_language=detect_language,
                    random_state=cfg.runtime.random_state,
                    plugin_registry=registry,
                    n_jobs=cfg.runtime.n_jobs,
                )
                storage.write(corpus_df)
                bench_rec.docs_processed = len(corpus_df)
                if "content" in corpus_df.columns:
                    bench_rec.corpus_tokens = count_corpus_tokens(corpus_df["content"].tolist())
        else:
            corpus_df, profiles = run_preprocessing(
                cfg.preprocessing,
                detect_language=detect_language,
                random_state=cfg.runtime.random_state,
                plugin_registry=registry,
                n_jobs=cfg.runtime.n_jobs,
            )
            storage.write(corpus_df)
        summary["corpus_rows"] = len(corpus_df)

        if profiles:
            from yamelias.report.charts import (
                build_label_distribution_chart,
                build_pos_distribution_chart,
                build_word_count_histogram_chart,
            )

            rep = ReportEngine(title="Preprocessing Report", output_dir=prep_dir)
            for entry in profiles:
                src = entry["source"]
                before = entry["before"] or {}
                after = entry["after"] or {}
                is_sampled = (
                    int(before.get("sampled_rows", 0)) < int(before.get("total_rows", 0))
                    or int(after.get("sampled_rows", 0)) < int(after.get("total_rows", 0))
                )
                rep.add_label(src, hide_label_badge=False)
                rep.add_section(src, "Before vs After Cleaning")
                rep.add_metrics(
                    src,
                    "Before vs After Cleaning",
                    [
                        {"label": "Rows Before", "value": str(before.get("total_rows", 0))},
                        {"label": "Rows After", "value": str(after.get("total_rows", 0))},
                        {
                            "label": "Avg Words (Before → After)",
                            "value": f"{before.get('avg_word_count', 0)} → {after.get('avg_word_count', 0)}",
                        },
                        {
                            "label": "Null Texts (Before → After)",
                            "value": f"{before.get('null_text_rows', 0)} → {after.get('null_text_rows', 0)}",
                        },
                    ],
                )
                rep.add_plotly(
                    src,
                    "Before vs After Cleaning",
                    build_label_distribution_chart(
                        before.get("label_distribution"),
                        after.get("label_distribution"),
                        source_name=src,
                        sampled=is_sampled,
                    ),
                    height=360,
                    title="Label Distribution",
                )
                rep.add_plotly(
                    src,
                    "Before vs After Cleaning",
                    build_word_count_histogram_chart(
                        before.get("word_counts"),
                        after.get("word_counts"),
                        source_name=src,
                    ),
                    height=350,
                    title="Word-Count Distribution",
                )
                rep.add_table(
                    src,
                    "Before vs After Cleaning",
                    columns=["phase", "total_rows", "sampled_rows", "null_text_rows", "avg_word_count"],
                    rows=[
                        {
                            "phase": "before",
                            "total_rows": before.get("total_rows", 0),
                            "sampled_rows": before.get("sampled_rows", 0),
                            "null_text_rows": before.get("null_text_rows", 0),
                            "avg_word_count": before.get("avg_word_count", 0.0),
                        },
                        {
                            "phase": "after",
                            "total_rows": after.get("total_rows", 0),
                            "sampled_rows": after.get("sampled_rows", 0),
                            "null_text_rows": after.get("null_text_rows", 0),
                            "avg_word_count": after.get("avg_word_count", 0.0),
                        },
                    ],
                )

                # Language, Emojis & Special Characters diagnostics
                rep.add_section(src, "Languages, Emojis & Special Characters")
                langs = before.get("languages") or {}
                lang_str = ", ".join(f"{k} ({v})" for k, v in langs.items()) if langs else "Not sampled / disabled"
                before_emojis = " ".join(before.get("unique_emojis") or []) or "None"
                after_emojis = " ".join(after.get("unique_emojis") or []) or "None"
                before_special = " ".join(before.get("special_chars") or []) or "None"
                after_special = " ".join(after.get("special_chars") or []) or "None"
                rep.add_table(
                    src,
                    "Languages, Emojis & Special Characters",
                    columns=["diagnostic", "before_cleaning", "after_cleaning"],
                    rows=[
                        {"diagnostic": "Detected Languages (sampled)", "before_cleaning": lang_str, "after_cleaning": "—"},
                        {"diagnostic": "Unique Emojis", "before_cleaning": before_emojis, "after_cleaning": after_emojis},
                        {"diagnostic": "Special Characters", "before_cleaning": before_special, "after_cleaning": after_special},
                    ],
                )

                # POS Tag Distribution (if spaCy en_core_web_sm was available)
                pos_dist = after.get("pos_distribution") or {}
                if pos_dist:
                    rep.add_section(
                        src,
                        "POS Tag Distribution",
                        description=(
                            "Universal POS tags: NOUN=Noun · PROPN=Proper noun · VERB=Verb · ADJ=Adjective · "
                            "ADV=Adverb · NUM=Number · ADP=Preposition · AUX=Auxiliary · PRON=Pronoun · DET=Determiner."
                        ),
                    )
                    rep.add_plotly(
                        src,
                        "POS Tag Distribution",
                        build_pos_distribution_chart(pos_dist, source_name=src),
                        title="POS Tag Distribution (Sampled)",
                    )

                # Dataset Columns & Unique Values summary
                col_info = before.get("column_info") or after.get("column_info") or []
                if col_info:
                    rep.add_section(src, "Columns & Unique Values", collapsed=True)
                    rep.add_table(
                        src,
                        "Columns & Unique Values",
                        columns=["column", "dtype", "non_null", "unique_values"],
                        rows=col_info,
                    )

                # Dataset Sample Preview (after cleaning)
                sample_rows = after.get("sample_rows") or before.get("sample_rows") or []
                if sample_rows:
                    rep.add_section(src, "Dataset Sample Preview", collapsed=True)
                    rep.add_table(
                        src,
                        "Dataset Sample Preview",
                        columns=list(sample_rows[0].keys()),
                        rows=sample_rows,
                    )
            html_p, _ = rep.render()
            summary["reports"].append(str(html_p))

    if (run_topic or run_cls or run_llm or run_rag or cfg.wordclouds.enabled) and corpus_df is None:
        corpus_df = storage.read()
        summary["corpus_rows"] = len(corpus_df)

    input_hash = sha256_dataframe(corpus_df) if corpus_df is not None else None

    if cfg.wordclouds.enabled and corpus_df is not None and only_stage in (None, "preprocessing", "topic_modeling"):
        from yamelias.report.wordclouds import build_wordcloud_html_widget, generate_wordclouds

        wc_dir = run_dir / "artifacts" / "wordclouds"
        if tracker is not None:
            wc_tokens = count_corpus_tokens(corpus_df["content"].tolist()) if "content" in corpus_df.columns else 0
            with tracker.track("wordclouds", docs=len(corpus_df), corpus_tokens=wc_tokens):
                wc_artifacts = generate_wordclouds(
                    corpus_df,
                    cfg.wordclouds,
                    output_dir=wc_dir,
                    random_state=cfg.runtime.random_state,
                )
        else:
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

    def _run_topic_tracked(rt: RuntimeConfig) -> dict[str, Any]:
        assert corpus_df is not None
        if tracker is None:
            return _execute_topic_stage(corpus_df, cfg, rt, run_dir, use_spacy_topic=use_spacy_topic)
        t_col = cfg.topic_modeling.content_column
        toks = count_corpus_tokens(corpus_df[t_col].tolist()) if t_col in corpus_df.columns else 0
        with tracker.track("topic_modeling", docs=len(corpus_df), corpus_tokens=toks):
            return _execute_topic_stage(corpus_df, cfg, rt, run_dir, use_spacy_topic=use_spacy_topic)

    def _run_cls_tracked(rt: RuntimeConfig) -> dict[str, Any]:
        assert corpus_df is not None
        if tracker is None:
            return _execute_classification_stage(corpus_df, cfg, rt, run_dir)
        c_col = cfg.classification.content_column
        toks = count_corpus_tokens(corpus_df[c_col].tolist()) if c_col in corpus_df.columns else 0
        with tracker.track("classification", docs=len(corpus_df), corpus_tokens=toks) as bench_rec:
            out = _execute_classification_stage(corpus_df, cfg, rt, run_dir)
            bench_rec.extra["models_evaluated"] = len(out.get("model_speeds", []))
            return out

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
            topic_fut = pool.submit(_run_topic_tracked, per_stage_runtime)
            cls_fut = pool.submit(_run_cls_tracked, per_stage_runtime)
            topic_out = topic_fut.result()
            cls_out = cls_fut.result()
        summary["reports"].extend([topic_out["report"], cls_out["report"]])
        artifacts_map.update(cls_out["artifacts"])
        summary["model_paths"].update(cls_out["model_paths"])
        model_metadata["label_classes"] = cls_out["label_classes"]
        if tracker is not None:
            tracker.set_model_speeds(cls_out.get("model_speeds", []))
    else:
        if run_topic and corpus_df is not None:
            topic_out = _run_topic_tracked(cfg.runtime)
            summary["reports"].append(topic_out["report"])
        if run_cls and corpus_df is not None:
            cls_out = _run_cls_tracked(cfg.runtime)
            summary["reports"].append(cls_out["report"])
            artifacts_map.update(cls_out["artifacts"])
            summary["model_paths"].update(cls_out["model_paths"])
            model_metadata["label_classes"] = cls_out["label_classes"]
            if tracker is not None:
                tracker.set_model_speeds(cls_out.get("model_speeds", []))

    # Stage 4: Optional LLM Fine-Tuning (runs sequentially after classical stages to avoid GPU/RAM contention)
    if run_llm and corpus_df is not None:
        if tracker is not None:
            l_col = cfg.llm.content_column
            toks = count_corpus_tokens(corpus_df[l_col].tolist()) if l_col in corpus_df.columns else 0
            with tracker.track("llm", docs=len(corpus_df), corpus_tokens=toks) as bench_rec:
                llm_out = _execute_llm_stage(
                    corpus_df,
                    cfg,
                    cfg.runtime,
                    run_dir,
                    backend_fn=llm_backend_fn,
                    benchmark_generate_fn=llm_benchmark_generate_fn,
                )
                bench_rec.extra.update(llm_out.get("hardware_stats", {}))
        else:
            llm_out = _execute_llm_stage(
                corpus_df,
                cfg,
                cfg.runtime,
                run_dir,
                backend_fn=llm_backend_fn,
                benchmark_generate_fn=llm_benchmark_generate_fn,
            )
        summary["reports"].append(llm_out["report"])
        artifacts_map.update(llm_out["artifacts"])
        if llm_out.get("adapter_dir"):
            summary["llm_adapter_dir"] = llm_out["adapter_dir"]
        summary["llm_metrics"] = llm_out["metrics"]
        if llm_out.get("prompt_benchmark") is not None:
            summary["llm_prompt_benchmark"] = llm_out["prompt_benchmark"]

    # Stage 5: Optional RAG Indexing, Retrieval & Evaluation
    if run_rag and corpus_df is not None:
        if tracker is not None:
            r_col = cfg.rag.content_column
            toks = count_corpus_tokens(corpus_df[r_col].tolist()) if r_col in corpus_df.columns else 0
            with tracker.track("rag", docs=len(corpus_df), corpus_tokens=toks) as bench_rec:
                rag_out = _execute_rag_stage(
                    corpus_df,
                    cfg,
                    cfg.runtime,
                    run_dir,
                    embed_fn=rag_embed_fn,
                    rerank_fn=rag_rerank_fn,
                    generate_fn=rag_generate_fn,
                )
                bench_rec.extra.update(rag_out.get("hardware_stats", {}))
        else:
            rag_out = _execute_rag_stage(
                corpus_df,
                cfg,
                cfg.runtime,
                run_dir,
                embed_fn=rag_embed_fn,
                rerank_fn=rag_rerank_fn,
                generate_fn=rag_generate_fn,
            )
        summary["reports"].append(rag_out["report"])
        artifacts_map.update(rag_out["artifacts"])
        if rag_out.get("index_dir"):
            summary["rag_index_dir"] = rag_out["index_dir"]
        summary["rag_metrics"] = rag_out["metrics"]

    if tracker is not None:
        bench_dir = run_dir / "benchmark"
        bench_json = tracker.write_json(run_dir / "benchmark.json")
        bench_html, _ = tracker.render_report(bench_dir)
        artifacts_map["benchmark:summary"] = sha256_file(bench_json)
        summary["benchmark"] = str(bench_json)
        summary["reports"].append(str(bench_html))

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
