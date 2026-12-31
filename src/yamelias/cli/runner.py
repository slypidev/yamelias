"""End-to-end and single-stage pipeline orchestrator driven by the Step Registry."""

from __future__ import annotations

import logging
import uuid
from collections import Counter
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from contextlib import nullcontext
from datetime import datetime
from pathlib import Path
from typing import Any, Literal

import pandas as pd

from yamelias.core.benchmark import RunBenchmarkTracker, count_corpus_tokens
from yamelias.core.config import (
    PipelineConfig,
    RuntimeConfig,
    check_dataset_files,
    check_llm_data_file,
    load_and_validate_config,
)
from yamelias.core.errors import ConfigError, PluginError
from yamelias.core.io import read_input_file
from yamelias.core.leaderboard import (
    classification_leaderboard_rows,
    deep_learning_leaderboard_rows,
    llm_leaderboard_rows,
    rag_leaderboard_rows,
    write_leaderboard_csv,
)
from yamelias.core.manifest import sha256_dataframe, sha256_file, write_manifest
from yamelias.core.plugins import PluginRegistry
from yamelias.core.registry import BUILTIN_STEPS
from yamelias.core.splitting import SplitBundle, save_split_artifact, split_corpus
from yamelias.core.storage import StorageAdapter

StageName = Literal["preprocessing", "topic_modeling", "classification", "llm", "deep_learning", "rag", "wordclouds"]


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
    *,
    precomputed_split: SplitBundle | None = None,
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
        precomputed_split=precomputed_split,
    )
    models = cls_result.saved_models()
    ens_res = cls_result.ensemble_result
    speed_columns = ("fit_seconds", "predict_seconds", "predict_docs_per_sec", "predict_ms_per_doc", "model_size_mb")
    named_rows = [(f"{row['vectorizer']} · {row['model_name']}", row) for _, row in cls_result.results_df.iterrows()]
    if ens_res is not None:
        named_rows += [(str(row["ensemble_id"]), row) for _, row in ens_res.results_df.iterrows()]
    model_speeds = [{"pipeline": name, **{c: row.get(c, "—") for c in speed_columns}} for name, row in named_rows]
    report = render_classification_report(cls_result, cfg.classification, runtime.random_state, cls_dir)
    leaderboard_rows = classification_leaderboard_rows(
        cls_result.results_df,
        ens_res.results_df if ens_res is not None else None,
        job_id="classification",
        device=runtime.device,
        shared_split=precomputed_split is not None,
    )
    return {
        "report": str(report),
        "artifacts": {name: info["sha256"] for name, info in models.items()},
        "prediction_metadata": prediction_metadata(cls_result, corpus_df, cfg.classification),
        "model_paths": {name.partition(":")[2]: info["path"] for name, info in models.items()},
        "model_speeds": model_speeds,
        "leaderboard_rows": leaderboard_rows,
    }


def _execute_llm_stage(
    corpus_df: pd.DataFrame,
    cfg: PipelineConfig,
    runtime: RuntimeConfig,
    run_dir: Path,
    *,
    backend_fn: Any = None,
    benchmark_generate_fn: Any = None,
    precomputed_split: SplitBundle | None = None,
    shared_split_details: dict[str, Any] | None = None,
) -> dict[str, Any]:
    from yamelias.llm.pipeline import run_llm_finetuning
    from yamelias.report.llm import render_llm_report

    llm_dir = run_dir / "llm"
    llm_dir.mkdir(parents=True, exist_ok=True)
    use_shared = precomputed_split is not None and cfg.llm.task == "classification" and cfg.llm.data is None
    llm_result = run_llm_finetuning(
        corpus_df.copy(),
        cfg.llm,
        runtime,
        output_dir=llm_dir,
        backend_fn=backend_fn,
        benchmark_generate_fn=benchmark_generate_fn,
        precomputed_split=precomputed_split if use_shared else None,
        shared_split_details=shared_split_details if use_shared else None,
    )
    return {
        "report": str(render_llm_report(llm_result, cfg.llm, llm_dir)),
        "artifacts": {f"llm:{name}": info["sha256"] for name, info in llm_result.artifacts.items()},
        "adapter_dir": str(llm_result.adapter_dir) if llm_result.adapter_dir else None,
        "metrics": llm_result.metrics,
        "hardware_stats": llm_result.hardware_stats,
        "prompt_benchmark": llm_result.prompt_benchmark.summary_metrics if llm_result.prompt_benchmark else None,
        "leaderboard_rows": llm_leaderboard_rows(llm_result.metrics, job_id="llm", shared_split=use_shared),
    }


def _execute_deep_learning_stage(
    corpus_df: pd.DataFrame,
    cfg: PipelineConfig,
    runtime: RuntimeConfig,
    run_dir: Path,
    *,
    precomputed_split: SplitBundle | None = None,
    shared_split_details: dict[str, Any] | None = None,
) -> dict[str, Any]:
    from yamelias.deep_learning.pipeline import run_deep_learning
    from yamelias.report.deep_learning import render_deep_learning_report

    folder = run_dir / "deep_learning"
    result = run_deep_learning(
        corpus_df.copy(),
        cfg.deep_learning,
        runtime,
        output_dir=folder,
        precomputed_split=precomputed_split,
        shared_split_details=shared_split_details,
    )
    return {
        "report": str(render_deep_learning_report(result, cfg.deep_learning, folder)),
        "artifacts": {f"deep_learning:{name}": info["sha256"] for name, info in result.artifacts.items()},
        "checkpoint_dir": str(result.checkpoint_dir) if result.checkpoint_dir else None,
        "metrics": result.metrics,
        "hardware_stats": result.hardware_stats,
        "leaderboard_rows": deep_learning_leaderboard_rows(result.metrics, shared_split=precomputed_split is not None),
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
    return {
        "report": str(render_rag_report(rag_result, rag_dir)),
        "artifacts": artifacts,
        "index_dir": str(rag_result.index_dir) if rag_result.index_dir else None,
        "metrics": rag_result.metrics,
        "hardware_stats": rag_result.hardware_stats,
        "leaderboard_rows": rag_leaderboard_rows(rag_result.metrics, job_id="rag"),
    }


def _execute_wordclouds_stage(
    corpus_df: pd.DataFrame,
    cfg: PipelineConfig,
    run_dir: Path,
) -> dict[str, Any]:
    from yamelias.report.wordclouds import generate_wordclouds, render_wordclouds_report

    folder = run_dir / "artifacts" / "wordclouds"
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

    raw_names = [ds.source_name or Path(ds.file).stem for ds in cfg.preprocessing.datasets]
    counts = Counter(raw_names)
    by_dataset: dict[str, Any] = {}
    for idx, (ds, base) in enumerate(zip(cfg.preprocessing.datasets, raw_names), start=1):
        key = base if counts[base] == 1 else f"{base} ({ds.file})"
        if key in by_dataset:
            key = f"{base}#{idx}"
        by_dataset[key] = cleaning_metadata(ds)
    meta: dict[str, Any] = {"cleaning_configs_by_dataset": by_dataset}
    first, *others = list(by_dataset.values())
    if all(other == first for other in others):
        meta |= first
    return meta


def _load_config(config_path: str | Path, only_stage: StageName | None) -> PipelineConfig:
    """Load the pipeline and check the files that the chosen stages read."""
    cfg = load_and_validate_config(config_path, check_files=only_stage is None)
    if only_stage == "preprocessing" and cfg.preprocessing.enabled:
        check_dataset_files(cfg.preprocessing)
    elif only_stage == "llm":
        check_llm_data_file(cfg.llm)
    return cfg


def _enabled_stages(cfg: PipelineConfig, only_stage: StageName | None) -> set[str]:
    active = {
        name
        for name, spec in BUILTIN_STEPS.items()
        if (getattr(cfg, spec.config_section).enabled if only_stage is None else only_stage == name)
    }
    # Wordclouds also accompany preprocessing/topic_modeling when enabled in the pipeline.
    if cfg.wordclouds.enabled and only_stage in ("preprocessing", "topic_modeling"):
        active.add("wordclouds")
    return active


def _run_tracked(
    stage: str,
    corpus_df: pd.DataFrame,
    cfg: PipelineConfig,
    tracker: RunBenchmarkTracker | None,
    fn: Callable[[], dict[str, Any]],
) -> dict[str, Any]:
    if tracker is None:
        return fn()
    spec = BUILTIN_STEPS[stage]
    section = getattr(cfg, spec.config_section)
    col = getattr(section, spec.content_column_attr) if spec.content_column_attr else None
    tokens = count_corpus_tokens(corpus_df[col].tolist()) if col and col in corpus_df.columns else 0
    with tracker.track(stage, docs=len(corpus_df), corpus_tokens=tokens) as bench_rec:
        out = fn()
        if "model_speeds" in out:
            bench_rec.extra["models_evaluated"] = len(out["model_speeds"])
        if "hardware_stats" in out:
            bench_rec.extra.update(out["hardware_stats"])
        return out


def _run_preprocessing_stage(
    cfg: PipelineConfig,
    storage: StorageAdapter,
    registry: PluginRegistry,
    run_dir: Path,
    tracker: RunBenchmarkTracker | None,
    *,
    detect_language: bool,
) -> tuple[pd.DataFrame, list[str]]:
    from yamelias.preprocessing.pipeline import run_preprocessing

    prep_dir = run_dir / "preprocessing"
    prep_dir.mkdir(parents=True, exist_ok=True)
    ctx: Any = tracker.track("preprocessing") if tracker is not None else nullcontext()
    with ctx as bench_rec:
        corpus_df, profiles = run_preprocessing(
            cfg.preprocessing,
            detect_language=detect_language,
            random_state=cfg.runtime.random_state,
            plugin_registry=registry,
            n_jobs=cfg.runtime.n_jobs,
        )
        storage.write(corpus_df)
        if bench_rec is not None:
            bench_rec.docs_processed = len(corpus_df)
            if "content" in corpus_df.columns:
                bench_rec.corpus_tokens = count_corpus_tokens(corpus_df["content"].tolist())
    reports: list[str] = []
    if profiles:
        from yamelias.report.preprocessing import render_preprocessing_report

        reports.append(str(render_preprocessing_report(profiles, prep_dir)))
    return corpus_df, reports


def _record_stage_output(
    stage: str,
    out: dict[str, Any],
    summary: dict[str, Any],
    artifacts_map: dict[str, str],
    model_metadata: dict[str, Any],
    leaderboard_rows: list[dict[str, Any]],
    tracker: RunBenchmarkTracker | None,
) -> None:
    if "report" in out:
        summary["reports"].append(out["report"])
    if "reports" in out:
        summary["reports"].extend(out["reports"])
    artifacts_map.update(out.get("artifacts", {}))
    leaderboard_rows.extend(out.get("leaderboard_rows", []))
    if stage == "wordclouds":
        summary["wordclouds"] = out["images"]
    elif stage == "classification":
        summary["model_paths"].update(out["model_paths"])
        model_metadata |= out["prediction_metadata"]
        if tracker is not None:
            tracker.set_model_speeds(out.get("model_speeds", []))
    elif stage == "llm":
        if out.get("adapter_dir"):
            summary["llm_adapter_dir"] = out["adapter_dir"]
        summary["llm_metrics"] = out["metrics"]
        if out.get("prompt_benchmark") is not None:
            summary["llm_prompt_benchmark"] = out["prompt_benchmark"]
    elif stage == "deep_learning":
        if out.get("checkpoint_dir"):
            summary["dl_checkpoint_dir"] = out["checkpoint_dir"]
        summary["dl_metrics"] = out["metrics"]
    elif stage == "rag":
        if out.get("index_dir"):
            summary["rag_index_dir"] = out["index_dir"]
        summary["rag_metrics"] = out["metrics"]


def _split_stages(active: set[str], cfg: PipelineConfig) -> dict[str, Any]:
    """Return the settings of the active stages that classify the corpus. The first one decides the shared split."""
    stages = {name: getattr(cfg, name) for name in ("classification", "llm", "deep_learning") if name in active}
    if cfg.llm.task != "classification" or cfg.llm.data is not None:
        stages.pop("llm", None)
    return stages


def _check_same_split(source: str, source_cfg: Any, other: str, other_cfg: Any) -> None:
    """Refuse stages that cannot share rows, and warn about the options that the shared split overrides."""
    columns = ("title_column", "content_column", "label_column")
    if any(getattr(source_cfg, name) != getattr(other_cfg, name) for name in columns):
        raise ConfigError(
            code="YAM-CFG-013",
            origin="runtime.shared_split",
            cause=f"{source} and {other} stages use different text or label columns under runtime.shared_split=true.",
            hint=f"Match title_column, content_column, and label_column across {source} and {other}, or disable runtime.shared_split.",
        )
    if source_cfg.split != other_cfg.split:
        raise ConfigError(
            code="YAM-CFG-013",
            origin="runtime.shared_split",
            cause=f"{source} and {other} stages configure different split policies under runtime.shared_split=true.",
            hint=f"Align {source}.split and {other}.split (strategy/date/cutoff), or set runtime.shared_split: false.",
        )
    options = ("test_size", "elements", "balance_scope", "balance_strategy", "min_class_samples")
    overridden = [name for name in options if getattr(source_cfg, name) != getattr(other_cfg, name)]
    if overridden:
        logging.getLogger(__name__).warning(
            "runtime.shared_split=true uses %s's split for %s; overriding %s %s.",
            source, other, other, ", ".join(overridden),
        )  # fmt: skip


def _prepare_shared_split(
    active: set[str],
    corpus_df: pd.DataFrame | None,
    cfg: PipelineConfig,
    run_dir: Path,
    input_hash: str | None,
    summary: dict[str, Any],
    artifacts_map: dict[str, str],
) -> tuple[SplitBundle | None, dict[str, Any] | None]:
    """Compute and persist one shared train/test split when ``runtime.shared_split`` is enabled."""
    if not cfg.runtime.shared_split or corpus_df is None:
        return None, None
    stages = _split_stages(active, cfg)
    if not stages:
        return None, None
    source_name, source_cfg = next(iter(stages.items()))
    for other in list(stages)[1:]:
        _check_same_split(source_name, source_cfg, other, stages[other])
    split = split_corpus(corpus_df, source_cfg, cfg.runtime.random_state)
    split_path = save_split_artifact(
        split,
        run_dir / "shared_split.json",
        input_hash=input_hash,
        strategy=source_cfg.split.strategy,
        balance_scope=source_cfg.balance_scope,
        min_class_samples=source_cfg.min_class_samples,
        random_state=cfg.runtime.random_state,
        text_columns={
            "title_column": source_cfg.title_column,
            "content_column": source_cfg.content_column,
            "label_column": source_cfg.label_column,
        },
    )
    artifacts_map["shared_split"] = sha256_file(split_path)
    summary["shared_split"] = str(split_path)
    details = {
        "source": source_name,
        "artifact": str(split_path),
        "split": source_cfg.split.model_dump(mode="json"),
        "test_size": source_cfg.test_size,
        "elements": source_cfg.elements,
        "balance_scope": source_cfg.balance_scope,
        "balance_strategy": source_cfg.balance_strategy,
        "min_class_samples": source_cfg.min_class_samples,
    }
    return split, details


def _execute_corpus_stages(
    active: set[str],
    corpus_df: pd.DataFrame,
    llm_df: pd.DataFrame,
    cfg: PipelineConfig,
    run_dir: Path,
    tracker: RunBenchmarkTracker | None,
    summary: dict[str, Any],
    artifacts_map: dict[str, str],
    model_metadata: dict[str, Any],
    leaderboard_rows: list[dict[str, Any]],
    *,
    shared_split: SplitBundle | None,
    shared_split_details: dict[str, Any] | None,
    use_spacy_topic: bool,
    llm_backend_fn: Any,
    llm_benchmark_generate_fn: Any,
    rag_embed_fn: Any,
    rag_rerank_fn: Any,
    rag_generate_fn: Any,
) -> None:
    cfg = cfg.model_copy(update={"llm": cfg.llm.with_data_columns()})
    handlers: dict[str, Callable[[RuntimeConfig], dict[str, Any]]] = {
        "wordclouds": lambda _rt: _execute_wordclouds_stage(corpus_df, cfg, run_dir),
        "topic_modeling": lambda rt: _execute_topic_stage(corpus_df, cfg, rt, run_dir, use_spacy_topic=use_spacy_topic),
        "classification": lambda rt: _execute_classification_stage(
            corpus_df, cfg, rt, run_dir, precomputed_split=shared_split
        ),
        "llm": lambda rt: _execute_llm_stage(
            llm_df,
            cfg,
            rt,
            run_dir,
            backend_fn=llm_backend_fn,
            benchmark_generate_fn=llm_benchmark_generate_fn,
            precomputed_split=shared_split,
            shared_split_details=shared_split_details,
        ),
        "deep_learning": lambda rt: _execute_deep_learning_stage(
            corpus_df, cfg, rt, run_dir, precomputed_split=shared_split, shared_split_details=shared_split_details
        ),
        "rag": lambda rt: _execute_rag_stage(
            corpus_df, cfg, rt, run_dir, embed_fn=rag_embed_fn, rerank_fn=rag_rerank_fn, generate_fn=rag_generate_fn
        ),
    }
    if "wordclouds" in active:
        out = _run_tracked("wordclouds", corpus_df, cfg, tracker, lambda: handlers["wordclouds"](cfg.runtime))
        _record_stage_output("wordclouds", out, summary, artifacts_map, model_metadata, leaderboard_rows, tracker)

    parallel = {"topic_modeling", "classification"} <= active and cfg.runtime.parallel_stages and cfg.runtime.n_jobs >= 2
    if parallel:
        half_rt = cfg.runtime.model_copy(update={"n_jobs": max(1, cfg.runtime.n_jobs // 2)})
        with ThreadPoolExecutor(max_workers=2) as pool:
            futs = {
                name: pool.submit(_run_tracked, name, corpus_df, cfg, tracker, lambda n=name: handlers[n](half_rt))
                for name in ("topic_modeling", "classification")
            }
            for name in ("topic_modeling", "classification"):
                _record_stage_output(
                    name, futs[name].result(), summary, artifacts_map, model_metadata, leaderboard_rows, tracker
                )
        remaining = ("llm", "deep_learning", "rag")
    else:
        remaining = ("topic_modeling", "classification", "llm", "deep_learning", "rag")

    for name in remaining:
        if name in active:
            data = llm_df if name == "llm" else corpus_df
            out = _run_tracked(name, data, cfg, tracker, lambda n=name: handlers[n](cfg.runtime))
            _record_stage_output(name, out, summary, artifacts_map, model_metadata, leaderboard_rows, tracker)


def _finalize_run_outputs(
    cfg: PipelineConfig,
    run_dir: Path,
    input_hash: str | None,
    summary: dict[str, Any],
    artifacts_map: dict[str, str],
    model_metadata: dict[str, Any],
    leaderboard_rows: list[dict[str, Any]],
    tracker: RunBenchmarkTracker | None,
    registry: PluginRegistry,
) -> None:
    if leaderboard_rows:
        lb_path = write_leaderboard_csv(leaderboard_rows, run_dir / "leaderboard.csv")
        artifacts_map["leaderboard"] = sha256_file(lb_path)
        summary["leaderboard"] = str(lb_path)
    if tracker is not None:
        from yamelias.report.benchmark import render_benchmark_report

        bench_json = tracker.write_json(run_dir / "benchmark.json")
        bench_html, _ = render_benchmark_report(tracker, run_dir / "benchmark")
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
    cfg = _load_config(config_path, only_stage)
    registry = plugin_registry if plugin_registry is not None else PluginRegistry()
    if plugin_registry is None:
        registry.load_from_entry_points(cfg.plugins)
    if step_plugins := registry.list_by_kind("step"):
        names = ", ".join(p.name for p in step_plugins)
        raise PluginError(
            code="YAM-PLG-002",
            origin="plugins",
            cause=f"Step plugin(s) [{names}] only run in a 'jobs:' workflow, not in a pipeline.",
            hint="Use a 'jobs:' workflow YAML or run standalone with 'yamelias step <name> --enable-plugin <name>'.",
        )

    storage = StorageAdapter(cfg.storage)
    run_id = f"run_{datetime.now().strftime('%Y-%m-%d_%H-%M-%S')}_{uuid.uuid4().hex[:6]}"
    run_dir = Path(cfg.runtime.experiments_dir) / run_id
    run_dir.mkdir(parents=True, exist_ok=True)

    active = _enabled_stages(cfg, only_stage)
    summary: dict[str, Any] = {
        "run_id": run_id,
        "run_dir": str(run_dir),
        "corpus_rows": 0,
        "reports": [],
        "model_paths": {},
    }
    artifacts_map: dict[str, str] = {}
    model_metadata: dict[str, Any] = {}
    leaderboard_rows: list[dict[str, Any]] = []
    benchmark_enabled = cfg.runtime.benchmark if benchmark is None else bool(benchmark)
    tracker = (
        RunBenchmarkTracker(run_id=run_id, requested_device=cfg.runtime.device, n_jobs=cfg.runtime.n_jobs)
        if benchmark_enabled
        else None
    )

    corpus_df: pd.DataFrame | None = None
    llm_df: pd.DataFrame | None = None
    if "llm" in active and cfg.llm.data is not None:
        llm_df = read_input_file(cfg.llm.data.file)
        model_metadata["llm_data_sha256"] = sha256_file(cfg.llm.data.file)
    if "preprocessing" in active:
        corpus_df, prep_reports = _run_preprocessing_stage(
            cfg, storage, registry, run_dir, tracker, detect_language=detect_language
        )
        summary["corpus_rows"] = len(corpus_df)
        summary["reports"].extend(prep_reports)

    corpus_stages = active - {"preprocessing"} - ({"llm"} if llm_df is not None else set())
    if corpus_stages and corpus_df is None:
        corpus_df = storage.read()
        summary["corpus_rows"] = len(corpus_df)

    input_hash = sha256_dataframe(corpus_df) if corpus_df is not None else model_metadata.get("llm_data_sha256")
    shared_split, shared_split_details = _prepare_shared_split(
        active, corpus_df, cfg, run_dir, input_hash, summary, artifacts_map
    )
    if active - {"preprocessing"}:
        _execute_corpus_stages(
            active,
            corpus_df,
            llm_df if llm_df is not None else corpus_df,
            cfg,
            run_dir,
            tracker,
            summary,
            artifacts_map,
            model_metadata,
            leaderboard_rows,
            shared_split=shared_split,
            shared_split_details=shared_split_details,
            use_spacy_topic=use_spacy_topic,
            llm_backend_fn=llm_backend_fn,
            llm_benchmark_generate_fn=llm_benchmark_generate_fn,
            rag_embed_fn=rag_embed_fn,
            rag_rerank_fn=rag_rerank_fn,
            rag_generate_fn=rag_generate_fn,
        )

    _finalize_run_outputs(
        cfg, run_dir, input_hash, summary, artifacts_map, model_metadata, leaderboard_rows, tracker, registry
    )
    return summary
