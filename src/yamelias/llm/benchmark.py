"""Base-vs-Tuned LLM prompt & code benchmark harness (zero-exec static AST verification)."""

from __future__ import annotations

import ast
import contextlib
import json
import os
import re
import time
from collections import Counter
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal

import pandas as pd
import yaml

from yamelias.core.benchmark import (
    cuda_native_bf16_supported,
    detect_hardware,
    peak_cuda_vram_mb,
    resolve_backend_device,
)
from yamelias.core.config import (
    LLMBenchmarkPrompt,
    LLMPromptBenchmarkConfig,
    _validate_env_var_name,
)
from yamelias.core.errors import ConfigError, DataError, StepExecutionError
from yamelias.core.hf import disable_hub_kernels_by_default
from yamelias.core.manifest import sha256_file
from yamelias.llm.formatting import format_instruction_prompt, truncate_instruction_prompt
from yamelias.report.engine import ReportEngine

VariantName = Literal["base", "tuned"]
DeviceMode = Literal["auto", "cpu", "cuda"]

# Callable signature for injectable generation in unit tests:
# (prompt_text, variant, prompt_spec, bench_cfg) -> dict | str
BenchmarkGenerateFn = Callable[[str, VariantName, LLMBenchmarkPrompt, LLMPromptBenchmarkConfig], dict[str, Any] | str]

_FENCED_PY_RE = re.compile(r"```(?:python|py)\s*\n(.*?)```", re.DOTALL | re.IGNORECASE)
_FENCED_ANY_RE = re.compile(r"```[^\n]*\n(.*?)```", re.DOTALL)
_UNCLOSED_FENCE_RE = re.compile(r"```(?:python|py)?\s*\n(.*)$", re.DOTALL | re.IGNORECASE)
_TOKEN_RE = re.compile(r"[^\W\d_]{2,}|[0-9]+", re.UNICODE)


@dataclass(frozen=True)
class PromptEvalRecord:
    prompt_id: str
    variant: VariantName
    prompt: str
    output: str
    latency_ms: float
    prompt_tokens: int
    output_tokens: int
    decode_tokens_per_sec: float | None
    peak_vram_mb: float | None
    keyword_hit_rate: float | None
    regex_passed: bool | None
    python_syntax_valid: bool | None
    expected_functions_hit_rate: float | None
    reference_f1: float | None
    overall_score: float
    passed: bool
    syntax_error: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "prompt_id": self.prompt_id,
            "variant": self.variant,
            "prompt": self.prompt,
            "output": self.output,
            "latency_ms": self.latency_ms,
            "prompt_tokens": self.prompt_tokens,
            "output_tokens": self.output_tokens,
            "decode_tokens_per_sec": self.decode_tokens_per_sec,
            "peak_vram_mb": self.peak_vram_mb,
            "keyword_hit_rate": self.keyword_hit_rate,
            "regex_passed": self.regex_passed,
            "python_syntax_valid": self.python_syntax_valid,
            "expected_functions_hit_rate": self.expected_functions_hit_rate,
            "reference_f1": self.reference_f1,
            "overall_score": self.overall_score,
            "passed": self.passed,
            "syntax_error": self.syntax_error,
        }


@dataclass
class PromptBenchmarkSummary:
    results_df: pd.DataFrame
    comparison_df: pd.DataFrame
    summary_metrics: dict[str, Any]
    artifacts: dict[str, dict[str, str]] = field(default_factory=dict)
    report_path: Path | None = None


def extract_python_code(text: str) -> str:
    """Extract the first Python fenced code block (closed or unclosed) if present, else stripped text."""
    raw = str(text or "").strip()
    if not raw:
        return ""
    py_match = _FENCED_PY_RE.search(raw)
    if py_match:
        return py_match.group(1).strip()
    any_match = _FENCED_ANY_RE.search(raw)
    if any_match:
        return any_match.group(1).strip()
    unclosed = _UNCLOSED_FENCE_RE.search(raw)
    if unclosed:
        return unclosed.group(1).strip()
    return raw


def verify_python_ast(text: str) -> tuple[bool, str | None, set[str]]:
    """Statically parse Python code via ``ast.parse`` (ZERO execution) and collect defined names."""
    code = extract_python_code(text)
    if not code:
        return False, "Empty code output", set()
    try:
        tree = ast.parse(code)
    except SyntaxError as exc:
        msg = f"SyntaxError: {exc.msg}" + (f" (line {exc.lineno})" if exc.lineno else "")
        return False, msg, set()
    except (ValueError, RecursionError, MemoryError) as exc:
        return False, f"{type(exc).__name__}: {exc}", set()

    defined: set[str] = set()
    try:
        for node in ast.walk(tree):
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                defined.add(node.name)
    except (RecursionError, MemoryError) as exc:
        return False, f"{type(exc).__name__}: {exc}", set()
    return True, None, defined


def _token_f1(prediction: str, reference: str | None) -> float | None:
    if not reference or not reference.strip():
        return None
    pred_toks = Counter(_TOKEN_RE.findall(str(prediction).lower()))
    ref_toks = Counter(_TOKEN_RE.findall(str(reference).lower()))
    if not pred_toks or not ref_toks:
        return 0.0
    overlap = sum((pred_toks & ref_toks).values())
    if overlap == 0:
        return 0.0
    prec = overlap / sum(pred_toks.values())
    rec = overlap / sum(ref_toks.values())
    return round(2.0 * prec * rec / (prec + rec), 4)


def evaluate_prompt_response(
    spec: LLMBenchmarkPrompt,
    output: str,
) -> dict[str, Any]:
    """Score a model response against configured keyword, regex, static Python AST, and reference checks."""
    cleaned = str(output or "").strip()
    scores: list[float] = []

    keyword_hit_rate: float | None = None
    if spec.expected_keywords:
        low = cleaned.lower()
        hits = sum(1 for kw in spec.expected_keywords if kw.lower() in low)
        keyword_hit_rate = round(hits / len(spec.expected_keywords), 4)
        scores.append(keyword_hit_rate)

    regex_passed: bool | None = None
    if spec.expected_regex is not None:
        regex_passed = bool(re.search(spec.expected_regex, cleaned, flags=re.MULTILINE))
        scores.append(1.0 if regex_passed else 0.0)

    python_syntax_valid: bool | None = None
    expected_functions_hit_rate: float | None = None
    syntax_error: str | None = None
    if spec.check_python_syntax or spec.expected_functions:
        syntax_ok, syntax_error, defined_names = verify_python_ast(cleaned)
        if spec.check_python_syntax:
            python_syntax_valid = syntax_ok
            scores.append(1.0 if syntax_ok else 0.0)
        if spec.expected_functions:
            if syntax_ok:
                fn_hits = sum(1 for name in spec.expected_functions if name in defined_names)
                expected_functions_hit_rate = round(fn_hits / len(spec.expected_functions), 4)
            else:
                expected_functions_hit_rate = 0.0
            scores.append(expected_functions_hit_rate)

    ref_f1 = _token_f1(cleaned, spec.reference_output)
    if ref_f1 is not None:
        scores.append(ref_f1)

    overall_score = round(sum(scores) / len(scores), 4) if scores else (1.0 if cleaned else 0.0)
    passed = bool(cleaned)
    if keyword_hit_rate is not None and keyword_hit_rate < 1.0:
        passed = False
    if regex_passed is False:
        passed = False
    if python_syntax_valid is False:
        passed = False
    if expected_functions_hit_rate is not None and expected_functions_hit_rate < 1.0:
        passed = False

    return {
        "keyword_hit_rate": keyword_hit_rate,
        "regex_passed": regex_passed,
        "python_syntax_valid": python_syntax_valid,
        "expected_functions_hit_rate": expected_functions_hit_rate,
        "reference_f1": ref_f1,
        "overall_score": overall_score,
        "passed": passed,
        "syntax_error": syntax_error,
    }


def _assign_unique_prompt_ids(prompts: list[LLMBenchmarkPrompt]) -> list[tuple[str, LLMBenchmarkPrompt]]:
    used: set[str] = set()
    out: list[tuple[str, LLMBenchmarkPrompt]] = []
    for idx, spec in enumerate(prompts, start=1):
        base_id = spec.id or f"P{idx}"
        pid = base_id
        suffix = 2
        while pid in used:
            pid = f"{base_id}_{suffix}"
            suffix += 1
        used.add(pid)
        out.append((pid, spec))
    return out


def _generate_with_hf_model(
    model: Any,
    tokenizer: Any,
    *,
    user_prompt: str,
    bench_cfg: LLMPromptBenchmarkConfig,
    variant: VariantName,
    torch_mod: Any,
    max_length: int = 2048,
    reset_peak_memory: bool = True,
) -> dict[str, Any]:
    """Run one prompt through an already-loaded CausalLM/PeftModel with zero-extra-VRAM base toggling."""
    model_max = getattr(tokenizer, "model_max_length", None)
    eff_max_len = int(max_length)
    if isinstance(model_max, int) and 64 <= model_max <= 1_000_000:
        eff_max_len = min(eff_max_len, model_max)
    eff_new_tokens = min(int(bench_cfg.max_new_tokens), max(16, eff_max_len // 2))

    trimmed_user = truncate_instruction_prompt(
        user_prompt,
        tokenizer,
        max_length=eff_max_len,
        system_prompt=bench_cfg.system_prompt,
        reserve_tokens=eff_new_tokens,
    )
    formatted = format_instruction_prompt(trimmed_user, system_prompt=bench_cfg.system_prompt)
    pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else tokenizer.eos_token_id

    model_device = next(model.parameters()).device
    enc = tokenizer(
        formatted,
        return_tensors="pt",
        truncation=True,
        max_length=max(32, eff_max_len - eff_new_tokens),
    )
    prompt_tokens = int(enc["input_ids"].shape[1])
    enc = {k: v.to(model_device) for k, v in enc.items()}

    use_disable = variant == "base" and hasattr(model, "disable_adapter")
    ctx_mgr = model.disable_adapter() if use_disable else contextlib.nullcontext()

    stop_seqs = ["\n### System:", "\n### Prompt:"]
    gen_kwargs: dict[str, Any] = {
        "max_new_tokens": eff_new_tokens,
        "do_sample": bool(bench_cfg.temperature > 0.0),
        "pad_token_id": pad_id,
    }
    if bench_cfg.temperature > 0.0:
        gen_kwargs["temperature"] = float(bench_cfg.temperature)
    if hasattr(tokenizer, "convert_tokens_to_ids"):
        gen_kwargs["stop_strings"] = stop_seqs
        gen_kwargs["tokenizer"] = tokenizer

    if reset_peak_memory and model_device.type == "cuda":
        try:
            torch_mod.cuda.reset_peak_memory_stats()
        except Exception:
            pass

    t0 = time.perf_counter()
    with torch_mod.no_grad():
        with ctx_mgr:
            try:
                out_ids = model.generate(**enc, **gen_kwargs)
            except TypeError:
                gen_kwargs.pop("stop_strings", None)
                gen_kwargs.pop("tokenizer", None)
                out_ids = model.generate(**enc, **gen_kwargs)
    elapsed_sec = max(time.perf_counter() - t0, 1e-6)

    new_ids = out_ids[0, prompt_tokens:]
    if pad_id is not None:
        output_tokens = int((new_ids != pad_id).sum().item())
    else:
        output_tokens = int(new_ids.numel())
    text = tokenizer.decode(new_ids, skip_special_tokens=True).strip()
    for stop_marker in ("### System:", "### Prompt:"):
        idx = text.find(stop_marker)
        if idx > 0:
            text = text[:idx].strip()
    vram_mb = peak_cuda_vram_mb() if model_device.type == "cuda" else None
    return {
        "output": text,
        "latency_ms": round(elapsed_sec * 1000.0, 3),
        "prompt_tokens": prompt_tokens,
        "output_tokens": output_tokens,
        "decode_tokens_per_sec": round(output_tokens / elapsed_sec, 2) if output_tokens > 0 else 0.0,
        "peak_vram_mb": vram_mb,
    }


def _mean_opt(vals: list[float | None]) -> float | None:
    clean = [float(v) for v in vals if v is not None]
    if not clean:
        return None
    return round(sum(clean) / len(clean), 4)


def _max_opt(vals: list[float | None]) -> float | None:
    clean = [float(v) for v in vals if v is not None]
    if not clean:
        return None
    return round(max(clean), 2)


def run_prompt_benchmark(
    bench_cfg: LLMPromptBenchmarkConfig,
    *,
    variants: list[VariantName],
    output_dir: str | Path,
    model: Any = None,
    tokenizer: Any = None,
    torch_mod: Any = None,
    max_length: int = 2048,
    base_model_name: str = "",
    reset_peak_memory: bool = True,
    generate_fn: BenchmarkGenerateFn | None = None,
) -> PromptBenchmarkSummary:
    """Run all configured benchmark prompts across ``variants`` (e.g. ``['base', 'tuned']``) and persist artifacts."""
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    indexed_prompts = _assign_unique_prompt_ids(list(bench_cfg.prompts))

    records: list[PromptEvalRecord] = []
    for variant in variants:
        for pid, spec in indexed_prompts:
            if generate_fn is not None:
                t0 = time.perf_counter()
                raw = generate_fn(spec.prompt, variant, spec, bench_cfg)
                elapsed_sec = max(time.perf_counter() - t0, 1e-6)
                if isinstance(raw, dict):
                    out_text = str(raw.get("output", "")).strip()
                    lat_ms = float(raw.get("latency_ms", round(elapsed_sec * 1000.0, 3)))
                    p_toks = int(raw.get("prompt_tokens", len(spec.prompt.split())))
                    o_toks = int(raw.get("output_tokens", len(out_text.split())))
                    tps = (
                        float(raw["decode_tokens_per_sec"])
                        if raw.get("decode_tokens_per_sec") is not None
                        else (round(o_toks / max(lat_ms / 1000.0, 1e-6), 2) if o_toks > 0 else 0.0)
                    )
                    vram = raw.get("peak_vram_mb")
                else:
                    out_text = str(raw).strip()
                    lat_ms = round(elapsed_sec * 1000.0, 3)
                    p_toks = len(spec.prompt.split())
                    o_toks = len(out_text.split())
                    tps = round(o_toks / elapsed_sec, 2) if o_toks > 0 else 0.0
                    vram = None
            else:
                if model is None or tokenizer is None or torch_mod is None:
                    raise StepExecutionError(
                        code="YAM-RUN-015",
                        origin="llm.prompt_benchmark",
                        cause="Prompt benchmark requires either a loaded HF model+tokenizer or generate_fn.",
                    )
                gen = _generate_with_hf_model(
                    model,
                    tokenizer,
                    user_prompt=spec.prompt,
                    bench_cfg=bench_cfg,
                    variant=variant,
                    torch_mod=torch_mod,
                    max_length=max_length,
                    reset_peak_memory=reset_peak_memory,
                )
                out_text = gen["output"]
                lat_ms = gen["latency_ms"]
                p_toks = gen["prompt_tokens"]
                o_toks = gen["output_tokens"]
                tps = gen["decode_tokens_per_sec"]
                vram = gen["peak_vram_mb"]

            scored = evaluate_prompt_response(spec, out_text)
            records.append(
                PromptEvalRecord(
                    prompt_id=pid,
                    variant=variant,
                    prompt=spec.prompt,
                    output=out_text,
                    latency_ms=round(float(lat_ms), 3),
                    prompt_tokens=p_toks,
                    output_tokens=o_toks,
                    decode_tokens_per_sec=tps,
                    peak_vram_mb=vram,
                    keyword_hit_rate=scored["keyword_hit_rate"],
                    regex_passed=scored["regex_passed"],
                    python_syntax_valid=scored["python_syntax_valid"],
                    expected_functions_hit_rate=scored["expected_functions_hit_rate"],
                    reference_f1=scored["reference_f1"],
                    overall_score=scored["overall_score"],
                    passed=scored["passed"],
                    syntax_error=scored["syntax_error"],
                )
            )

    results_df = pd.DataFrame([r.to_dict() for r in records])

    # Build side-by-side comparison table per prompt_id
    by_pid: dict[str, dict[str, PromptEvalRecord]] = {}
    for rec in records:
        by_pid.setdefault(rec.prompt_id, {})[rec.variant] = rec

    comp_rows: list[dict[str, Any]] = []
    for pid, spec in indexed_prompts:
        pair = by_pid.get(pid, {})
        base_r = pair.get("base")
        tuned_r = pair.get("tuned")
        row: dict[str, Any] = {
            "prompt_id": pid,
            "prompt": spec.prompt,
            "base_score": base_r.overall_score if base_r else None,
            "tuned_score": tuned_r.overall_score if tuned_r else None,
            "score_delta": (
                round(tuned_r.overall_score - base_r.overall_score, 4)
                if (base_r and tuned_r)
                else None
            ),
            "base_passed": base_r.passed if base_r else None,
            "tuned_passed": tuned_r.passed if tuned_r else None,
            "base_decode_tok_s": base_r.decode_tokens_per_sec if base_r else None,
            "tuned_decode_tok_s": tuned_r.decode_tokens_per_sec if tuned_r else None,
            "base_latency_ms": base_r.latency_ms if base_r else None,
            "tuned_latency_ms": tuned_r.latency_ms if tuned_r else None,
            "base_syntax_ok": base_r.python_syntax_valid if base_r else None,
            "tuned_syntax_ok": tuned_r.python_syntax_valid if tuned_r else None,
            "base_output": base_r.output if base_r else None,
            "tuned_output": tuned_r.output if tuned_r else None,
        }
        comp_rows.append(row)
    comparison_df = pd.DataFrame(comp_rows)

    base_recs = [r for r in records if r.variant == "base"]
    tuned_recs = [r for r in records if r.variant == "tuned"]

    base_pass_rate = (
        round(sum(1 for r in base_recs if r.passed) / len(base_recs), 4) if base_recs else None
    )
    tuned_pass_rate = (
        round(sum(1 for r in tuned_recs if r.passed) / len(tuned_recs), 4) if tuned_recs else None
    )
    base_mean_score = _mean_opt([r.overall_score for r in base_recs])
    tuned_mean_score = _mean_opt([r.overall_score for r in tuned_recs])
    base_mean_tps = _mean_opt([r.decode_tokens_per_sec for r in base_recs])
    tuned_mean_tps = _mean_opt([r.decode_tokens_per_sec for r in tuned_recs])
    base_mean_ms = _mean_opt([r.latency_ms for r in base_recs])
    tuned_mean_ms = _mean_opt([r.latency_ms for r in tuned_recs])

    summary_metrics: dict[str, Any] = {
        "base_model": base_model_name,
        "variants_evaluated": list(variants),
        "prompts_evaluated": len(indexed_prompts),
        "base_pass_rate": base_pass_rate,
        "tuned_pass_rate": tuned_pass_rate,
        "pass_rate_delta": (
            round(tuned_pass_rate - base_pass_rate, 4)
            if (base_pass_rate is not None and tuned_pass_rate is not None)
            else None
        ),
        "base_mean_score": base_mean_score,
        "tuned_mean_score": tuned_mean_score,
        "score_delta": (
            round(tuned_mean_score - base_mean_score, 4)
            if (base_mean_score is not None and tuned_mean_score is not None)
            else None
        ),
        "base_mean_decode_tok_s": base_mean_tps,
        "tuned_mean_decode_tok_s": tuned_mean_tps,
        "base_mean_latency_ms": base_mean_ms,
        "tuned_mean_latency_ms": tuned_mean_ms,
        "base_peak_vram_mb": _max_opt([r.peak_vram_mb for r in base_recs]),
        "tuned_peak_vram_mb": _max_opt([r.peak_vram_mb for r in tuned_recs]),
    }

    res_csv = out_dir / "prompt_benchmark_results.csv"
    comp_csv = out_dir / "prompt_benchmark_comparison.csv"
    sum_json = out_dir / "prompt_benchmark_summary.json"
    results_df.to_csv(res_csv, index=False, encoding="utf-8")
    comparison_df.to_csv(comp_csv, index=False, encoding="utf-8")
    sum_json.write_text(json.dumps(summary_metrics, indent=2), encoding="utf-8")

    artifacts = {
        "prompt_benchmark_results.csv": {"path": str(res_csv), "sha256": sha256_file(res_csv)},
        "prompt_benchmark_comparison.csv": {"path": str(comp_csv), "sha256": sha256_file(comp_csv)},
        "prompt_benchmark_summary.json": {"path": str(sum_json), "sha256": sha256_file(sum_json)},
    }
    return PromptBenchmarkSummary(
        results_df=results_df,
        comparison_df=comparison_df,
        summary_metrics=summary_metrics,
        artifacts=artifacts,
    )


def render_prompt_benchmark_report(
    bench_summary: PromptBenchmarkSummary,
    *,
    output_dir: str | Path,
    title: str = "LLM Prompt Benchmark Report",
) -> tuple[Path, Path]:
    """Render a standalone interactive HTML + JSON report for a Base-vs-Tuned prompt benchmark."""
    from yamelias.report.charts import (
        build_llm_prompt_benchmark_score_chart,
        build_llm_prompt_benchmark_speed_chart,
    )

    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    m = bench_summary.summary_metrics
    rep = ReportEngine(title=title, output_dir=out_dir)
    rep.add_label("Prompt Benchmark", hide_label_badge=True)

    variants_str = " vs ".join(str(v) for v in m.get("variants_evaluated", []))
    rep.add_section(
        "Prompt Benchmark",
        "Base vs. Fine-Tuned Summary",
        description=f"Model: {m.get('base_model') or 'n/a'} · Variants: {variants_str} · Prompts: {m.get('prompts_evaluated', 0)}",
    )

    cards: list[dict[str, Any]] = []
    if m.get("tuned_pass_rate") is not None and m.get("base_pass_rate") is not None:
        delta_pr = float(m.get("pass_rate_delta", 0.0))
        cards.append(
            {
                "label": "Pass Rate (Base → Tuned)",
                "value": f"{float(m['base_pass_rate']) * 100:.1f}% → {float(m['tuned_pass_rate']) * 100:.1f}%",
                "delta": f"{delta_pr * 100:+.1f} pp",
                "tone": "pos" if delta_pr >= 0 else "neg",
            }
        )
    elif m.get("tuned_pass_rate") is not None or m.get("base_pass_rate") is not None:
        pr = m.get("tuned_pass_rate") if m.get("tuned_pass_rate") is not None else m.get("base_pass_rate")
        cards.append({"label": "Pass Rate", "value": f"{float(pr) * 100:.1f}%", "tone": "pos"})

    if m.get("tuned_mean_score") is not None and m.get("base_mean_score") is not None:
        delta_s = float(m.get("score_delta", 0.0))
        cards.append(
            {
                "label": "Mean Quality Score",
                "value": f"{float(m['base_mean_score']):.3f} → {float(m['tuned_mean_score']):.3f}",
                "delta": f"{delta_s:+.3f}",
                "tone": "pos" if delta_s >= 0 else "neg",
            }
        )
    elif m.get("tuned_mean_score") is not None or m.get("base_mean_score") is not None:
        sc = m.get("tuned_mean_score") if m.get("tuned_mean_score") is not None else m.get("base_mean_score")
        cards.append({"label": "Mean Quality Score", "value": f"{float(sc):.3f}"})

    base_tps = m.get("base_mean_decode_tok_s")
    tuned_tps = m.get("tuned_mean_decode_tok_s")
    if base_tps is not None and tuned_tps is not None:
        cards.append(
            {
                "label": "Decode Speed (tok/s)",
                "value": f"{float(base_tps):.1f} → {float(tuned_tps):.1f}",
                "delta": "Base → Tuned",
            }
        )
    elif tuned_tps is not None or base_tps is not None:
        tps = tuned_tps if tuned_tps is not None else base_tps
        cards.append({"label": "Decode Speed", "value": f"{float(tps):.1f} tok/s"})

    peak_vram = (
        m["tuned_peak_vram_mb"]
        if m.get("tuned_peak_vram_mb") is not None
        else m.get("base_peak_vram_mb")
    )
    if peak_vram is not None:
        cards.append({"label": "Peak GPU VRAM", "value": f"{float(peak_vram):.1f} MB"})

    if cards:
        rep.add_metrics("Prompt Benchmark", "Base vs. Fine-Tuned Summary", cards)

    comp_df = bench_summary.comparison_df
    if not comp_df.empty:
        score_fig = build_llm_prompt_benchmark_score_chart(comp_df)
        if score_fig is not None:
            rep.add_section("Prompt Benchmark", "Quality Score Comparison")
            rep.add_plotly(
                "Prompt Benchmark",
                "Quality Score Comparison",
                score_fig,
                title="Per-prompt Quality Score (Base vs. Tuned)",
            )
        speed_fig = build_llm_prompt_benchmark_speed_chart(comp_df)
        if speed_fig is not None:
            rep.add_section("Prompt Benchmark", "Decode Throughput Comparison")
            rep.add_plotly(
                "Prompt Benchmark",
                "Decode Throughput Comparison",
                speed_fig,
                title="Per-prompt Decode Speed (tokens/sec)",
            )

        rep.add_label("Prompt Outputs", hide_label_badge=True)
        rep.add_section("Prompt Outputs", "Side-by-Side Responses & Checks")
        rep.add_df_as_table("Prompt Outputs", "Side-by-Side Responses & Checks", comp_df, max_rows=100)

    return rep.render()


def load_benchmark_prompts_file(path: str | Path) -> LLMPromptBenchmarkConfig:
    """Load a YAML or JSON prompt benchmark spec file cleanly."""
    p = Path(path)
    if not p.exists():
        raise DataError(
            code="YAM-DAT-008",
            origin=str(p),
            cause=f"Prompt benchmark file not found: {p}",
            hint="Pass a valid YAML/JSON file containing a 'prompts' list.",
        )
    try:
        raw = yaml.safe_load(p.read_text(encoding="utf-8"))
    except Exception as exc:
        raise DataError(
            code="YAM-DAT-008",
            origin=str(p),
            cause=f"Failed to parse prompt benchmark file '{p}': {exc}",
        ) from None

    if isinstance(raw, list):
        raw = {"enabled": True, "prompts": raw}
    elif isinstance(raw, dict):
        raw = {**raw, "enabled": True}
    else:
        raise DataError(
            code="YAM-DAT-008",
            origin=str(p),
            cause="Prompt benchmark file must be a YAML/JSON mapping or list of prompt objects.",
        )

    cfg_err: ConfigError | None = None
    try:
        return LLMPromptBenchmarkConfig.model_validate(raw)
    except Exception as exc:
        cfg_err = ConfigError(
            code="YAM-CFG-001",
            origin=str(p),
            cause=f"Invalid prompt benchmark specification: {exc}",
        )
    raise cfg_err


def run_standalone_prompt_benchmark(
    *,
    base_model: str,
    bench_cfg: LLMPromptBenchmarkConfig,
    output_dir: str | Path,
    adapter_dir: str | Path | None = None,
    load_in_4bit: bool = False,
    requested_device: DeviceMode = "auto",
    hf_token_env: str | None = None,
    max_length: int = 2048,
    generate_fn: BenchmarkGenerateFn | None = None,
) -> PromptBenchmarkSummary:
    """Load a base CausalLM (plus optional LoRA/QLoRA adapter), run Base-vs-Tuned prompts, and render HTML report."""
    if not base_model.strip():
        raise ConfigError(
            code="YAM-CFG-001",
            origin="llm.benchmark.base_model",
            cause="base_model must be a non-empty HuggingFace model ID or local path.",
        )

    hf_token: str | None = None
    if hf_token_env:
        cleaned_env = _validate_env_var_name(
            hf_token_env,
            field_path="llm.benchmark.hf_token_env",
            example="HF_TOKEN",
        )
        hf_token = os.environ.get(cleaned_env, "").strip()
        if not hf_token:
            raise ConfigError(
                code="YAM-CFG-002",
                origin="llm.benchmark.hf_token_env",
                cause=f"Required HF token environment variable '{cleaned_env}' is not set.",
                hint=f"Export '{cleaned_env}' before running the LLM prompt benchmark.",
            )

    has_adapter = adapter_dir is not None
    if adapter_dir is not None and not Path(adapter_dir).is_dir():
        raise DataError(
            code="YAM-DAT-008",
            origin=str(adapter_dir),
            cause=f"LoRA/QLoRA adapter directory not found: {adapter_dir}",
        )

    variants: list[VariantName] = (
        ["base", "tuned"]
        if (has_adapter and bench_cfg.compare_base_vs_tuned)
        else (["tuned"] if has_adapter else ["base"])
    )

    model: Any = None
    tokenizer: Any = None
    torch_mod: Any = None

    if generate_fn is None:
        disable_hub_kernels_by_default()
        missing: list[str] = []
        mods: dict[str, Any] = {}
        for pkg in ("torch", "transformers", "accelerate"):
            try:
                mods[pkg] = __import__(pkg)
            except ImportError:
                missing.append(pkg)
        if has_adapter:
            try:
                mods["peft"] = __import__("peft")
            except ImportError:
                missing.append("peft")
        if load_in_4bit:
            try:
                mods["bitsandbytes"] = __import__("bitsandbytes")
            except ImportError:
                missing.append("bitsandbytes")
        if missing:
            raise StepExecutionError(
                code="YAM-RUN-010",
                origin="llm.benchmark",
                cause=f"Missing optional LLM dependencies: {', '.join(missing)}.",
                hint="Install with: pip install 'yamelias[llm]'",
            )

        torch_mod = mods["torch"]
        transformers = mods["transformers"]
        hw = detect_hardware(requested_device, probe_gpu=(requested_device != "cpu"))
        device = resolve_backend_device(requested_device, backend="torch", hardware=hw)

        if load_in_4bit and device != "cuda":
            raise StepExecutionError(
                code="YAM-RUN-011",
                origin="llm.benchmark",
                cause="--load-in-4bit requires a CUDA-enabled GPU.",
                hint="Run on a Colab GPU runtime or omit --load-in-4bit for CPU benchmarking.",
            )

        try:
            tokenizer = transformers.AutoTokenizer.from_pretrained(base_model, token=hf_token)
            if tokenizer.pad_token is None and tokenizer.eos_token is not None:
                tokenizer.pad_token = tokenizer.eos_token

            bf16_ok = device == "cuda" and cuda_native_bf16_supported(torch_mod)
            dtype = (
                torch_mod.bfloat16
                if bf16_ok
                else (torch_mod.float16 if device == "cuda" else torch_mod.float32)
            )
            load_kwargs: dict[str, Any] = {"token": hf_token}
            if load_in_4bit:
                load_kwargs["quantization_config"] = transformers.BitsAndBytesConfig(
                    load_in_4bit=True,
                    bnb_4bit_quant_type="nf4",
                    bnb_4bit_use_double_quant=True,
                    bnb_4bit_compute_dtype=dtype,
                )
                load_kwargs["device_map"] = "auto"
            else:
                ver_str = str(getattr(transformers, "__version__", "4.0"))
                try:
                    tf_major = int(ver_str.split(".", 1)[0])
                except ValueError:
                    tf_major = 4
                load_kwargs["dtype" if tf_major >= 5 else "torch_dtype"] = dtype

            model = transformers.AutoModelForCausalLM.from_pretrained(base_model, **load_kwargs)
            if not load_in_4bit:
                model.to(device)
            if has_adapter and adapter_dir is not None:
                peft_mod = mods["peft"]
                model = peft_mod.PeftModel.from_pretrained(model, str(adapter_dir))
            model.eval()
        except Exception as exc:
            raise StepExecutionError(
                code="YAM-RUN-015",
                origin="llm.benchmark.load_model",
                cause=f"Failed to load model/adapter for prompt benchmark: {type(exc).__name__}: {exc}",
                hint="Verify --base-model, --adapter path, GPU VRAM availability, and HF_TOKEN if gated.",
            ) from None

    summary = run_prompt_benchmark(
        bench_cfg,
        variants=variants,
        output_dir=output_dir,
        model=model,
        tokenizer=tokenizer,
        torch_mod=torch_mod,
        max_length=max_length,
        base_model_name=base_model,
        generate_fn=generate_fn,
    )
    html_p, _ = render_prompt_benchmark_report(summary, output_dir=output_dir)
    summary.report_path = html_p
    summary.artifacts["report_html"] = {"path": str(html_p), "sha256": sha256_file(html_p)}
    return summary
