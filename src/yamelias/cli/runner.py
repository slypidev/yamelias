"""End-to-end and single-stage pipeline orchestrator with lazy imports and bounded concurrency."""

from __future__ import annotations

import uuid
from concurrent.futures import ThreadPoolExecutor
from contextlib import nullcontext
from datetime import datetime
from pathlib import Path
from typing import Any, Literal

import pandas as pd

from yamelias.core.benchmark import RunBenchmarkTracker, count_corpus_tokens
from yamelias.core.config import PipelineConfig, RuntimeConfig, load_and_validate_config
from yamelias.core.manifest import sha256_dataframe, sha256_file, write_manifest
from yamelias.core.plugins import PluginRegistry
from yamelias.core.storage import StorageAdapter

StageName = Literal["preprocessing", "topic_modeling", "classification", "llm", "rag", "wordclouds"]


def _execute_topic_stage(
    corpus_df: pd.DataFrame,
    cfg: PipelineConfig,
    runtime: RuntimeConfig,
    run_dir: Path,
    *,
    use_spacy_topic: bool,
) -> dict[str, Any]:
    from yamelias.report.topic import render_topic_report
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
    return {"report": str(render_topic_report(topic_summaries, topic_dir))}


def _execute_classification_stage(
    corpus_df: pd.DataFrame,
    cfg: PipelineConfig,
    runtime: RuntimeConfig,
    run_dir: Path,
) -> dict[str, Any]:
    from yamelias.classification.pipeline import prediction_metadata, run_classification
    from yamelias.report.classification import render_classification_report

    cls_dir = run_dir / "classification"
    cls_dir.mkdir(parents=True, exist_ok=True)
    cls_result = run_classification(
        corpus_df.copy(),
        cfg.classification,
        runtime,
        output_dir=cls_dir,
    )
    models = cls_result.saved_models()
    ens_res = cls_result.ensemble_result
    speed_columns = ("fit_seconds", "predict_seconds", "predict_docs_per_sec", "predict_ms_per_doc", "model_size_mb")
    named_rows = [(f"{row['vectorizer']} · {row['model_name']}", row) for _, row in cls_result.results_df.iterrows()]
    if ens_res is not None:
        named_rows += [(str(row["ensemble_id"]), row) for _, row in ens_res.results_df.iterrows()]
    model_speeds = [{"pipeline": name, **{c: row.get(c, "—") for c in speed_columns}} for name, row in named_rows]
    report = render_classification_report(cls_result, cfg.classification, runtime.random_state, cls_dir)
    return {
        "report": str(report),
        "artifacts": {name: info["sha256"] for name, info in models.items()},
        "prediction_metadata": prediction_metadata(cls_result, corpus_df, cfg.classification),
        "model_paths": {name.partition(":")[2]: info["path"] for name, info in models.items()},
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
    from yamelias.report.llm import render_llm_report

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
    return {
        "report": str(render_llm_report(llm_result, cfg.llm, llm_dir)),
        "artifacts": {f"llm:{name}": info["sha256"] for name, info in llm_result.artifacts.items()},
        "adapter_dir": str(llm_result.adapter_dir) if llm_result.adapter_dir else None,
        "metrics": llm_result.metrics,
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
    from yamelias.report.rag import render_rag_report

    rag_dir = run_dir / "rag"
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
    return {
        "report": str(render_rag_report(rag_result, rag_dir)),
        "artifacts": artifacts,
        "index_dir": str(rag_result.index_dir) if rag_result.index_dir else None,
        "metrics": rag_result.metrics,
        "hardware_stats": rag_result.hardware_stats,
    }


def _execute_wordclouds_stage(
    corpus_df: pd.DataFrame, cfg: PipelineConfig, run_dir: Path, tracker: RunBenchmarkTracker | None
) -> dict[str, Any]:
    from yamelias.report.wordclouds import generate_wordclouds, render_wordclouds_report

    folder = run_dir / "artifacts" / "wordclouds"
    column = cfg.wordclouds.text_column
    if tracker is None:
        tracking: Any = nullcontext()
    else:
        tokens = count_corpus_tokens(corpus_df[column].tolist()) if column in corpus_df.columns else 0
        tracking = tracker.track("wordclouds", docs=len(corpus_df), corpus_tokens=tokens)
    with tracking:
        clouds = generate_wordclouds(
            corpus_df, cfg.wordclouds, output_dir=folder, random_state=cfg.runtime.random_state
        )
    return {
        "reports": [str(render_wordclouds_report(clouds, folder))] if clouds else [],
        "images": [str(cloud.image_path) for cloud in clouds],
        "artifacts": {f"wordcloud:{cloud.name}": cloud.sha256 for cloud in clouds},
    }


def _collect_cleaning_metadata(cfg: PipelineConfig) -> dict[str, Any]:
    if not cfg.preprocessing.datasets:
        return {}
    from yamelias.preprocessing.registry import cleaning_metadata

    by_dataset = {
        (ds.source_name or Path(ds.file).stem): cleaning_metadata(ds)
        for ds in cfg.preprocessing.datasets
    }
    meta: dict[str, Any] = {"cleaning_configs_by_dataset": by_dataset}
    first, *others = list(by_dataset.values())
    if all(other == first for other in others):
        meta |= first
    return meta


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
    # The clouds of an enabled section also come with the steps that show the words of the corpus.
    run_wc = only_stage == "wordclouds" or (
        cfg.wordclouds.enabled and only_stage in (None, "preprocessing", "topic_modeling")
    )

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
            from yamelias.report.preprocessing import render_preprocessing_report

            summary["reports"].append(str(render_preprocessing_report(profiles, prep_dir)))

    if (run_topic or run_cls or run_llm or run_rag or run_wc) and corpus_df is None:
        corpus_df = storage.read()
        summary["corpus_rows"] = len(corpus_df)

    input_hash = sha256_dataframe(corpus_df) if corpus_df is not None else None

    if run_wc and corpus_df is not None:
        wc_out = _execute_wordclouds_stage(corpus_df, cfg, run_dir, tracker)
        summary["reports"].extend(wc_out["reports"])
        summary["wordclouds"] = wc_out["images"]
        artifacts_map.update(wc_out["artifacts"])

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
        model_metadata |= cls_out["prediction_metadata"]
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
            model_metadata |= cls_out["prediction_metadata"]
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
        from yamelias.report.benchmark import render_benchmark_report

        bench_dir = run_dir / "benchmark"
        bench_json = tracker.write_json(run_dir / "benchmark.json")
        bench_html, _ = render_benchmark_report(tracker, bench_dir)
        artifacts_map["benchmark:summary"] = sha256_file(bench_json)
        summary["benchmark"] = str(bench_json)
        summary["reports"].append(str(bench_html))

    model_metadata |= _collect_cleaning_metadata(cfg)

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
