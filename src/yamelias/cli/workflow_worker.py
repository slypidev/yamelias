"""Isolated subprocess worker executing a single workflow job (D2, AGENTS.md Rule 2)."""

from __future__ import annotations

import json
import sys
import traceback
from pathlib import Path
from typing import Any

import yaml

from yamelias.core.classification_starter import with_starter
from yamelias.core.config import (
    ClassificationConfig,
    DatasetCleaningConfig,
    DatasetEntryConfig,
    DeepLearningConfig,
    LLMConfig,
    PluginsConfig,
    PreprocessingConfig,
    RAGConfig,
    RuntimeConfig,
    TopicModelingConfig,
    WordcloudConfig,
)
from yamelias.core.errors import StepExecutionError, YameliasError
from yamelias.core.io import read_input_file
from yamelias.core.leaderboard import (
    classification_leaderboard_rows,
    deep_learning_leaderboard_rows,
    llm_leaderboard_rows,
    rag_leaderboard_rows,
)
from yamelias.core.manifest import sha256_file
from yamelias.core.options import validate_settings
from yamelias.core.plugins import PluginRegistry, load_step_plugins, run_step_plugin
from yamelias.core.registry import StepDescriptor, StepRunContext, workflow_steps


def _write_settings(job_dir: Path, section: str, payload: dict[str, Any]) -> Path:
    path = job_dir / "settings.yml"
    path.write_text(yaml.safe_dump({section: payload}, sort_keys=False, allow_unicode=True), encoding="utf-8")
    return path


def write_job_manifest(
    job_dir: Path,
    *,
    job_id: str,
    step: str,
    run_id: str | None,
    attempt: int,
    outputs: dict[str, Any],
    extra: dict[str, Any] | None = None,
) -> Path:
    artifacts: dict[str, str] = {}
    for k, v in outputs.items():
        if isinstance(v, str) and Path(v).is_file():
            artifacts[k] = sha256_file(v)
        elif isinstance(v, list):
            for idx, item in enumerate(v):
                if isinstance(item, str) and Path(item).is_file():
                    artifacts[f"{k}[{idx}]"] = sha256_file(item)
    payload: dict[str, Any] = {
        "schema_version": "1.0",
        "job_id": job_id,
        "step": step,
        "run_id": run_id,
        "attempt": attempt,
        "outputs": outputs,
        "artifacts": artifacts,
        **(extra or {}),
    }
    path = job_dir / "job_manifest.json"
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return path


def _run_preprocessing_job(
    job_dir: Path,
    with_cfg: dict[str, Any],
    inputs: dict[str, Any],
    runtime: RuntimeConfig,
    *,
    redact_samples: bool = False,
    plugin_registry: PluginRegistry | None = None,
) -> tuple[dict[str, Any], dict[str, Any], list[dict[str, Any]], dict[str, Any]]:
    from yamelias.preprocessing.pipeline import run_preprocessing
    from yamelias.report.preprocessing import render_preprocessing_report

    if "datasets" in with_cfg:
        cfg = validate_settings(PreprocessingConfig, {"enabled": True, **with_cfg})
    else:
        shared_clean = validate_settings(DatasetCleaningConfig, with_cfg.get("config") or {})
        rest = {k: v for k, v in with_cfg.items() if k != "config"}
        files = inputs.get("files") or []
        datasets = [DatasetEntryConfig(file=str(f), config=shared_clean) for f in files]
        cfg = validate_settings(
            PreprocessingConfig,
            {"enabled": True, **rest, "datasets": [d.model_dump(mode="python") for d in datasets]},
        )

    corpus_df, profiles = run_preprocessing(
        cfg, random_state=runtime.random_state, n_jobs=runtime.n_jobs, plugin_registry=plugin_registry
    )
    corpus_path = job_dir / "corpus.parquet"
    corpus_df.to_parquet(corpus_path, index=False)
    settings_path = _write_settings(job_dir, "preprocessing", cfg.model_dump(mode="json"))
    report_path = (
        str(render_preprocessing_report(profiles, job_dir, redact_samples=redact_samples)) if profiles else None
    )
    outputs: dict[str, Any] = {"corpus": str(corpus_path), "settings": str(settings_path), "report": report_path}
    return outputs, {"corpus_rows": len(corpus_df)}, [], {}


def _run_classification_job(
    job_id: str,
    job_dir: Path,
    with_cfg: dict[str, Any],
    inputs: dict[str, Any],
    runtime: RuntimeConfig,
    *,
    redact_samples: bool = False,
) -> tuple[dict[str, Any], dict[str, Any], list[dict[str, Any]], dict[str, Any]]:
    from yamelias.classification.pipeline import prediction_metadata, run_classification
    from yamelias.report.classification import render_classification_report

    df = read_input_file(inputs["data"])
    cfg = validate_settings(ClassificationConfig, with_starter({"enabled": True, **with_cfg}))
    result = run_classification(df, cfg, runtime, output_dir=job_dir)
    report_path = render_classification_report(
        result, cfg, runtime.random_state, job_dir, redact_samples=redact_samples
    )
    settings_path = _write_settings(job_dir, "classification", cfg.model_dump(mode="json"))
    models = result.saved_models()
    model_paths = {name.partition(":")[2]: info["path"] for name, info in models.items()}
    best_model = model_paths.get(result.best_model_slug) if result.best_model_slug else None
    ens_df = result.ensemble_result.results_df if result.ensemble_result is not None else None
    lb_rows = classification_leaderboard_rows(result.results_df, ens_df, job_id=job_id, device=runtime.device)
    outputs = {
        "models": model_paths,
        "best_model": best_model,
        "results": str(job_dir / "results.csv"),
        "manifest": str(job_dir / "job_manifest.json"),
        "settings": str(settings_path),
        "report": str(report_path),
    }
    extra = {"model_metadata": prediction_metadata(result, df, cfg)}
    if "cleaned_with" in inputs:
        extra["cleaned_with"] = str(inputs["cleaned_with"])
    metrics = {"best_model": result.best_model_slug, "models_evaluated": len(result.results_df)}
    return outputs, metrics, lb_rows, extra


def _run_wordclouds_job(
    job_dir: Path, with_cfg: dict[str, Any], inputs: dict[str, Any], runtime: RuntimeConfig
) -> tuple[dict[str, Any], dict[str, Any], list[dict[str, Any]], dict[str, Any]]:
    from yamelias.report.wordclouds import generate_wordclouds, render_wordclouds_report

    df = read_input_file(inputs["data"])
    cfg = validate_settings(WordcloudConfig, {"enabled": True, **with_cfg})
    clouds = generate_wordclouds(df, cfg, output_dir=job_dir, random_state=runtime.random_state)
    report_path = str(render_wordclouds_report(clouds, job_dir)) if clouds else None
    settings_path = _write_settings(job_dir, "wordclouds", cfg.model_dump(mode="json"))
    outputs = {"images": [str(c.image_path) for c in clouds], "settings": str(settings_path), "report": report_path}
    return outputs, {"images": len(clouds)}, [], {}


def _run_topic_job(
    job_dir: Path, with_cfg: dict[str, Any], inputs: dict[str, Any], runtime: RuntimeConfig
) -> tuple[dict[str, Any], dict[str, Any], list[dict[str, Any]], dict[str, Any]]:
    from yamelias.report.topic import render_topic_report
    from yamelias.topic.pipeline import run_topic_modeling

    df = read_input_file(inputs["data"])
    cfg = validate_settings(TopicModelingConfig, {"enabled": True, **with_cfg})
    summaries = run_topic_modeling(df, cfg, runtime, render_pyldavis=True)
    report_path = render_topic_report(summaries, job_dir)
    topics_path = job_dir / "topics.json"
    serialized = [
        {
            "label": str(s.label),
            "engine": str(s.engine),
            "best_num_topics": int(s.best_num_topics),
            "best_coherence": float(s.best_coherence),
            "best_perplexity": float(s.best_perplexity),
            "top_terms": [[int(tid), str(terms)] for tid, terms in s.top_terms],
            "skipped_reason": s.skipped_reason,
        }
        for s in summaries
    ]
    topics_path.write_text(json.dumps({"labels": serialized}, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    settings_path = _write_settings(job_dir, "topic_modeling", cfg.model_dump(mode="json"))
    outputs = {"topics": str(topics_path), "settings": str(settings_path), "report": str(report_path)}
    return outputs, {"labels": len(summaries)}, [], {}


def _run_llm_job(
    job_id: str,
    job_dir: Path,
    with_cfg: dict[str, Any],
    inputs: dict[str, Any],
    runtime: RuntimeConfig,
    *,
    redact_samples: bool = False,
) -> tuple[dict[str, Any], dict[str, Any], list[dict[str, Any]], dict[str, Any]]:
    from yamelias.llm.pipeline import run_llm_finetuning
    from yamelias.report.llm import render_llm_report

    cfg = validate_settings(LLMConfig, {"enabled": True, **with_cfg}).with_data_columns()
    data_path = inputs.get("data") or (cfg.data.file if cfg.data else None)
    df = read_input_file(data_path)
    result = run_llm_finetuning(df, cfg, runtime, output_dir=job_dir)
    report_path = render_llm_report(result, cfg, job_dir, redact_samples=redact_samples)
    settings_path = _write_settings(job_dir, "llm", cfg.model_dump(mode="json"))
    lb_rows = llm_leaderboard_rows(result.metrics, job_id=job_id)
    outputs = {
        "adapter": str(result.adapter_dir) if result.adapter_dir else None,
        "metrics": str(job_dir / "llm_meta.json"),
        "settings": str(settings_path),
        "report": str(report_path),
    }
    preset = {name: value for name, value in cfg.preset_info().items() if name != "preset_description"}
    return outputs, result.metrics, lb_rows, {**preset, "settings": cfg.model_dump(mode="json")}


def _run_deep_learning_job(
    job_id: str,
    job_dir: Path,
    with_cfg: dict[str, Any],
    inputs: dict[str, Any],
    runtime: RuntimeConfig,
    *,
    redact_samples: bool = False,
) -> tuple[dict[str, Any], dict[str, Any], list[dict[str, Any]], dict[str, Any]]:
    from yamelias.deep_learning.pipeline import METRICS_FILE, run_deep_learning
    from yamelias.report.deep_learning import render_deep_learning_report

    cfg = validate_settings(DeepLearningConfig, {"enabled": True, **with_cfg})
    df = read_input_file(inputs["data"])
    result = run_deep_learning(df, cfg, runtime, output_dir=job_dir)
    report_path = render_deep_learning_report(result, cfg, job_dir, redact_samples=redact_samples)
    settings_path = _write_settings(job_dir, "deep_learning", cfg.model_dump(mode="json"))
    lb_rows = deep_learning_leaderboard_rows(result.metrics, job_id=job_id)
    outputs = {
        "checkpoint": str(result.checkpoint_dir) if result.checkpoint_dir else None,
        "metrics": str(job_dir / METRICS_FILE),
        "settings": str(settings_path),
        "report": str(report_path),
    }
    extra = {"cleaned_with": str(inputs["cleaned_with"])} if "cleaned_with" in inputs else {}
    return outputs, result.metrics, lb_rows, extra


def _run_rag_job(
    job_id: str,
    job_dir: Path,
    with_cfg: dict[str, Any],
    inputs: dict[str, Any],
    runtime: RuntimeConfig,
    *,
    redact_samples: bool = False,
) -> tuple[dict[str, Any], dict[str, Any], list[dict[str, Any]], dict[str, Any]]:
    from yamelias.rag.pipeline import run_rag_pipeline
    from yamelias.report.rag import render_rag_report

    df = read_input_file(inputs["data"])
    cfg = validate_settings(RAGConfig, {"enabled": True, **with_cfg})
    result = run_rag_pipeline(df, cfg, runtime, output_dir=job_dir)
    report_path = render_rag_report(result, job_dir, redact_samples=redact_samples)
    settings_path = _write_settings(job_dir, "rag", cfg.model_dump(mode="json"))
    lb_rows = rag_leaderboard_rows(result.metrics, job_id=job_id)
    outputs = {
        "index": str(result.index_dir) if result.index_dir else None,
        "results": str(job_dir / "rag_eval_results.csv"),
        "settings": str(settings_path),
        "report": str(report_path),
    }
    return outputs, result.metrics, lb_rows, {}


def _run_merge_reports_job(
    job_dir: Path, inputs: dict[str, Any]
) -> tuple[dict[str, Any], dict[str, Any], list[dict[str, Any]], dict[str, Any]]:
    from yamelias.report.engine import merge_reports

    report_paths = [str(p) for p in (inputs.get("reports") or []) if p]
    merged = merge_reports(report_paths, output_dir=job_dir)
    return {"report": str(merged)}, {"merged_count": len(report_paths)}, [], {}


def _run_plugin_job(
    spec: StepDescriptor,
    job_id: str,
    job_dir: Path,
    with_cfg: dict[str, Any],
    inputs: dict[str, Any],
    runtime: RuntimeConfig,
    *,
    redact_samples: bool = False,
) -> tuple[dict[str, Any], dict[str, Any], list[dict[str, Any]], dict[str, Any]]:
    cfg = validate_settings(spec.config_model, with_cfg, origin=f"jobs.{job_id}.with")
    job_dir = job_dir.resolve()
    ctx = StepRunContext(job_id, job_dir, cfg, inputs, runtime, redact_samples)
    provided = {"settings": str(job_dir / "settings.yml"), "manifest": str(job_dir / "job_manifest.json")}
    result = run_step_plugin(spec, ctx, provided=provided)
    _write_settings(job_dir, spec.name, cfg.model_dump(mode="json", by_alias=True))
    extra = {"extra": result.extra} if result.extra else {}
    return result.outputs, result.metrics, result.leaderboard_rows, extra


def execute_job_request(req: dict[str, Any]) -> dict[str, Any]:
    """Execute one job request dict and return its structured ``job_result`` payload."""
    job_id = str(req["job_id"])
    step = str(req["step"])
    run_id = str(req["run_id"])
    attempt = int(req.get("attempt", 1))
    job_dir = Path(req["job_dir"])
    job_dir.mkdir(parents=True, exist_ok=True)
    with_cfg = dict(req.get("with_config") or {})
    inputs = dict(req.get("resolved_inputs") or {})
    runtime = validate_settings(RuntimeConfig, with_cfg.pop("__runtime__", {}))
    redact_samples = bool(with_cfg.pop("__redact_samples__", False))
    plugins_cfg = validate_settings(PluginsConfig, with_cfg.pop("__plugins__", {}), origin="plugins")
    # Other built-in steps use no plugins, so their process does not even import them.
    plugins, custom_steps = PluginRegistry(), {}
    if step == "preprocessing" or step not in workflow_steps():
        plugins, custom_steps = load_step_plugins(plugins_cfg)

    if step == "preprocessing":
        outputs, metrics, lb_rows, extra = _run_preprocessing_job(
            job_dir, with_cfg, inputs, runtime, redact_samples=redact_samples, plugin_registry=plugins
        )
    elif step == "classification":
        outputs, metrics, lb_rows, extra = _run_classification_job(
            job_id, job_dir, with_cfg, inputs, runtime, redact_samples=redact_samples
        )
    elif step == "wordclouds":
        outputs, metrics, lb_rows, extra = _run_wordclouds_job(job_dir, with_cfg, inputs, runtime)
    elif step == "topic_modeling":
        outputs, metrics, lb_rows, extra = _run_topic_job(job_dir, with_cfg, inputs, runtime)
    elif step == "llm":
        outputs, metrics, lb_rows, extra = _run_llm_job(
            job_id, job_dir, with_cfg, inputs, runtime, redact_samples=redact_samples
        )
    elif step == "deep_learning":
        outputs, metrics, lb_rows, extra = _run_deep_learning_job(
            job_id, job_dir, with_cfg, inputs, runtime, redact_samples=redact_samples
        )
    elif step == "rag":
        outputs, metrics, lb_rows, extra = _run_rag_job(
            job_id, job_dir, with_cfg, inputs, runtime, redact_samples=redact_samples
        )
    elif step == "merge_reports":
        outputs, metrics, lb_rows, extra = _run_merge_reports_job(job_dir, inputs)
    elif step in custom_steps:
        outputs, metrics, lb_rows, extra = _run_plugin_job(
            custom_steps[step], job_id, job_dir, with_cfg, inputs, runtime, redact_samples=redact_samples
        )
    else:
        raise StepExecutionError(code="YAM-RUN-000", stage=step, origin=job_id, cause=f"Unsupported step '{step}'.")

    if active := plugins.active_versions():
        extra = {**extra, "plugins": active}
    manifest_path = write_job_manifest(
        job_dir, job_id=job_id, step=step, run_id=run_id, attempt=attempt, outputs=outputs, extra=extra
    )
    (job_dir / "leaderboard_rows.json").write_text(
        json.dumps(lb_rows, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    return {
        "status": "ok",
        "outputs": outputs,
        "metrics": metrics,
        "leaderboard_rows": lb_rows,
        "manifest_path": str(manifest_path),
    }


def main(argv: list[str] | None = None) -> int:
    args = sys.argv[1:] if argv is None else argv
    if len(args) != 2:
        sys.stderr.write("Usage: python -m yamelias.cli.workflow_worker <job_request.json> <job_result.json>\n")
        return 2
    req_path, res_path = Path(args[0]), Path(args[1])
    step = "workflow_worker"
    job_id = "unknown"
    try:
        req = json.loads(req_path.read_text(encoding="utf-8"))
        step = str(req.get("step") or step)
        job_id = str(req.get("job_id") or job_id)
        result = execute_job_request(req)
        res_path.write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        return 0
    except YameliasError as exc:
        payload = {"status": "failed", "error": exc.to_dict()}
        res_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        return 1
    except Exception as exc:
        traceback.print_exc(file=sys.stderr)
        err = StepExecutionError(
            code="YAM-RUN-000", stage=step, origin=job_id, cause=f"{type(exc).__name__}: {exc}"
        ).to_dict()
        res_path.write_text(json.dumps({"status": "failed", "error": err}, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
