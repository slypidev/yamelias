"""HTML/JSON report renderer for hardware and stage speed benchmarks."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from yamelias.core.benchmark import RunBenchmarkTracker
from yamelias.report.charts import build_benchmark_stage_chart
from yamelias.report.engine import ReportEngine

_LABEL = "Performance Summary"


def _add_headline(rep: ReportEngine, payload: dict[str, Any]) -> None:
    hw = payload["hardware"]
    rep.add_section(_LABEL, "Headline Telemetry", description=payload["token_metric_note"])
    compute_label = (
        f"CUDA ({hw['gpu_name']})"
        if hw["resolved_device"] == "cuda" and hw["gpu_name"]
        else f"CPU ({hw['cpu_logical_cores']} cores)"
    )
    peak_tok = payload["peak_corpus_tokens_per_sec"]
    peak_tok_val = f"{peak_tok:,.0f} tok/s" if peak_tok is not None else "n/a"
    peak_ram_val = f"{payload['peak_rss_mb']:.1f} MB" if payload["peak_rss_mb"] is not None else "n/a"
    metrics = [
        {"label": "Total Wall Time", "value": f"{payload['total_wall_seconds']:.2f}s"},
        {"label": "Active Compute", "value": compute_label, "delta": f"n_jobs={payload['n_jobs']}"},
        {"label": "Peak Corpus Throughput", "value": peak_tok_val},
        {"label": "Peak Process RSS", "value": peak_ram_val},
    ]
    if payload["peak_vram_mb"] is not None:
        metrics.append({"label": "Peak GPU VRAM", "value": f"{payload['peak_vram_mb']:.1f} MB"})
    rep.add_metrics(_LABEL, "Headline Telemetry", metrics)
    if hw.get("device_fallback_reason"):
        rep.add_text(_LABEL, "Headline Telemetry", f"Device notice: {hw['device_fallback_reason']}")


def _add_stages(rep: ReportEngine, stages: list[dict[str, Any]]) -> None:
    if not stages:
        return
    rep.add_section(_LABEL, "Stage Timing & Throughput")
    rep.add_plotly(_LABEL, "Stage Timing & Throughput", build_benchmark_stage_chart(stages), height=380)
    cols = [
        "stage",
        "wall_seconds",
        "docs_processed",
        "docs_per_sec",
        "corpus_tokens",
        "corpus_tokens_per_sec",
        "rss_mb",
        "peak_vram_mb",
    ]
    rows = [
        {col: (s[col] if s.get(col) is not None else "—") for col in cols}
        for s in stages
    ]
    rep.add_table(_LABEL, "Stage Timing & Throughput", columns=cols, rows=rows)


def _add_hardware_profile(rep: ReportEngine, payload: dict[str, Any]) -> None:
    hw = payload["hardware"]
    rep.add_section(_LABEL, "Hardware Profile", collapsed=True)
    rows = [
        {"property": "platform", "value": hw["platform"]},
        {"property": "python_version", "value": hw["python_version"]},
        {"property": "cpu_model", "value": hw["cpu_model"]},
        {"property": "cpu_logical_cores", "value": str(hw["cpu_logical_cores"])},
        {"property": "ram_total_gb", "value": str(hw["ram_total_gb"]) if hw["ram_total_gb"] is not None else "unknown"},
        {"property": "gpu_available", "value": str(hw["gpu_available"])},
        {"property": "gpu_name", "value": hw["gpu_name"] or "none"},
        {"property": "gpu_vram_gb", "value": str(hw["gpu_vram_gb"]) if hw["gpu_vram_gb"] is not None else "none"},
        {"property": "cuda_version", "value": hw["cuda_version"] or "none"},
        {"property": "torch_cuda_available", "value": str(hw["torch_cuda_available"])},
        {"property": "xgboost_cuda_available", "value": str(hw["xgboost_cuda_available"])},
        {"property": "requested_device", "value": hw["requested_device"]},
        {"property": "resolved_device", "value": hw["resolved_device"]},
        {"property": "n_jobs", "value": str(payload["n_jobs"])},
    ]
    rep.add_table(_LABEL, "Hardware Profile", columns=["property", "value"], rows=rows)


def render_benchmark_report(
    source: RunBenchmarkTracker | dict[str, Any],
    output_dir: str | Path,
) -> tuple[Path, Path]:
    """Render standalone HTML + JSON benchmark report from a tracker or serialized payload."""
    payload = source.to_dict() if isinstance(source, RunBenchmarkTracker) else source
    rep = ReportEngine(title="Hardware & Speed Benchmark Report", output_dir=output_dir)
    rep.add_label(_LABEL, hide_label_badge=True)
    _add_headline(rep, payload)
    _add_stages(rep, payload.get("stages", []))
    if payload.get("model_speeds"):
        rep.add_section(_LABEL, "Classification Inference Speed & Footprint")
        rep.add_table(
            _LABEL,
            "Classification Inference Speed & Footprint",
            columns=[
                "pipeline",
                "fit_seconds",
                "predict_seconds",
                "predict_docs_per_sec",
                "predict_ms_per_doc",
                "model_size_mb",
            ],
            rows=payload["model_speeds"],
        )
    _add_hardware_profile(rep, payload)
    return rep.render()
