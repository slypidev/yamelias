"""What every kind of LLM fine-tuning shares: libraries, training, saved files and measurements."""

from __future__ import annotations

import gc
import inspect
import json
import math
import shutil
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import pandas as pd

from yamelias.core.benchmark import cuda_native_bf16_supported
from yamelias.core.config import LLMConfig, RuntimeConfig
from yamelias.core.errors import StepExecutionError
from yamelias.core.hf import disable_hub_kernels_by_default
from yamelias.core.manifest import sha256_file
from yamelias.llm.benchmark import (
    BenchmarkGenerateFn,
    PromptBenchmarkSummary,
    VariantName,
    run_prompt_benchmark,
)

MODEL_FILES = {
    "adapter_config.json",
    "adapter_model.safetensors",
    "adapter_model.bin",
    "config.json",
    "model.safetensors",
    "pytorch_model.bin",
}
# Everything a saved model or tokenizer can consist of, big models in several parts included.
SAVED_FILES = (
    *MODEL_FILES,
    "model*.safetensors*",
    "pytorch_model*.bin*",
    "generation_config.json",
    "tokenizer*",
    "vocab.*",
    "merges.txt",
    "special_tokens_map.json",
    "added_tokens.json",
    "chat_template.jinja",
)


@dataclass
class LLMRunResult:
    metrics: dict[str, Any]
    epoch_history: list[dict[str, Any]] = field(default_factory=list)
    confusion_matrix: list[list[int]] = field(default_factory=list)
    label_classes: list[str] = field(default_factory=list)
    failures_df: pd.DataFrame = field(default_factory=pd.DataFrame)
    artifacts: dict[str, dict[str, str]] = field(default_factory=dict)
    adapter_dir: Path | None = None
    dropped_classes: dict[str, int] = field(default_factory=dict)
    hardware_stats: dict[str, Any] = field(default_factory=dict)
    prompt_benchmark: PromptBenchmarkSummary | None = None


@dataclass(frozen=True)
class TrainingContext:
    """What a backend needs besides its rows."""

    mods: dict[str, Any]  # the optional libraries, already imported
    config: LLMConfig
    runtime: RuntimeConfig
    device: str
    adapter_dir: Path
    hf_token: str | None = field(repr=False)
    save_adapter: Callable[[Any, Any, Path], None]


def _count_trainable_params(model: Any) -> tuple[int, int, float]:
    total = sum(int(p.numel()) for p in model.parameters())
    trainable = sum(int(p.numel()) for p in model.parameters() if p.requires_grad)
    pct = round((100.0 * trainable / total), 4) if total > 0 else 0.0
    return trainable, total, pct


def _release_cuda_memory(torch_mod: Any) -> None:
    """Release Python references and CUDA cached allocator blocks between heavy stages."""
    gc.collect()
    try:
        cuda = getattr(torch_mod, "cuda", None)
        if cuda is not None and hasattr(cuda, "is_available") and cuda.is_available():
            cuda.empty_cache()
    except Exception:
        pass


def _hf_dtype_kwarg(transformers_mod: Any, dtype: Any) -> dict[str, Any]:
    """Use ``dtype=`` on transformers >= 5.x and ``torch_dtype=`` on 4.x."""
    ver_str = str(getattr(transformers_mod, "__version__", "4.0"))
    try:
        major = int(ver_str.split(".", 1)[0])
    except ValueError:
        major = 4
    return {"dtype": dtype} if major >= 5 else {"torch_dtype": dtype}


def _build_training_args(
    transformers_mod: Any,
    *,
    output_dir: Path,
    config: LLMConfig,
    runtime: RuntimeConfig,
    use_fp16: bool,
    use_bf16: bool,
    device: str,
    num_train_examples: int,
    include_eval_batch_size: bool = False,
) -> Any:
    """Build ``TrainingArguments`` compatible with both transformers 4.x (warmup_ratio) and 5.x (warmup_steps)."""
    kwargs: dict[str, Any] = {
        "output_dir": str(output_dir),
        "num_train_epochs": float(config.epochs),
        "per_device_train_batch_size": int(config.batch_size),
        "gradient_accumulation_steps": int(config.gradient_accumulation_steps),
        "learning_rate": float(config.learning_rate),
        "weight_decay": float(config.weight_decay),
        "logging_strategy": "epoch",
        "save_strategy": "no",
        "fp16": use_fp16,
        "bf16": use_bf16,
        "use_cpu": (device == "cpu"),
        "dataloader_num_workers": 0,
        "seed": int(runtime.random_state),
        "report_to": [],
    }
    if include_eval_batch_size:
        kwargs["per_device_eval_batch_size"] = int(config.eval_batch_size)

    try:
        params = inspect.signature(transformers_mod.TrainingArguments.__init__).parameters
    except (TypeError, ValueError):
        params = {}

    if "warmup_ratio" in params:
        kwargs["warmup_ratio"] = float(config.warmup_ratio)
    elif "warmup_steps" in params:
        eff_bs = max(1, int(config.batch_size) * int(config.gradient_accumulation_steps))
        steps_per_epoch = max(1, math.ceil(max(1, num_train_examples) / eff_bs))
        total_steps = max(1, int(math.ceil(steps_per_epoch * float(config.epochs))))
        kwargs["warmup_steps"] = int(round(total_steps * float(config.warmup_ratio)))

    return transformers_mod.TrainingArguments(**kwargs)


def _resolve_precision(precision: str, *, torch_mod: Any, device: str) -> tuple[bool, bool, Any]:
    """Return ``(use_fp16, use_bf16, torch_dtype)`` safe for the active device."""
    if device != "cuda":
        return False, False, torch_mod.float32
    bf16_ok = cuda_native_bf16_supported(torch_mod)
    if precision == "fp32":
        return False, False, torch_mod.float32
    if precision == "fp16":
        return True, False, torch_mod.float16
    if precision == "bf16":
        if bf16_ok:
            return False, True, torch_mod.bfloat16
        return True, False, torch_mod.float16
    # auto
    if bf16_ok:
        return False, True, torch_mod.bfloat16
    return True, False, torch_mod.float16


def _require_llm_deps(mode: str, *, require_peft: bool) -> dict[str, Any]:
    """Lazily import optional LLM dependencies with an actionable install error."""
    disable_hub_kernels_by_default()
    missing: list[str] = []
    mods: dict[str, Any] = {}
    for pkg in ("torch", "transformers", "accelerate"):
        try:
            mods[pkg] = __import__(pkg)
        except ImportError:
            missing.append(pkg)
    if require_peft:
        try:
            mods["peft"] = __import__("peft")
        except ImportError:
            missing.append("peft")
    if mode == "causal_qlora":
        try:
            mods["bitsandbytes"] = __import__("bitsandbytes")
        except ImportError:
            missing.append("bitsandbytes")
    if missing:
        raise StepExecutionError(
            code="YAM-RUN-010",
            origin="llm",
            cause=f"Missing optional LLM dependency/dependencies for mode '{mode}': {', '.join(missing)}.",
            hint="Install LLM fine-tuning support with: pip install 'yamelias[llm]'",
        )
    return mods


def _extract_epoch_history(log_history: list[dict[str, Any]]) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for entry in log_history:
        if "loss" in entry or "eval_loss" in entry:
            rows.append(
                {
                    "step": int(entry.get("step", 0)),
                    "epoch": round(float(entry.get("epoch", 0.0)), 4),
                    "train_loss": round(float(entry["loss"]), 6) if "loss" in entry else None,
                    "eval_loss": round(float(entry["eval_loss"]), 6) if "eval_loss" in entry else None,
                    "learning_rate": entry.get("learning_rate"),
                }
            )
    return rows


def _apply_lora_adapter(
    model: Any,
    config: LLMConfig,
    *,
    peft_mod: Any,
    task_type_name: str,
) -> Any:
    task_type = getattr(peft_mod.TaskType, task_type_name)
    targets: Any = list(config.lora.target_modules) if config.lora.target_modules else "all-linear"
    lora_cfg = peft_mod.LoraConfig(
        task_type=task_type,
        r=config.lora.r,
        lora_alpha=config.lora.alpha,
        lora_dropout=config.lora.dropout,
        target_modules=targets,
        bias="none",
    )
    try:
        return peft_mod.get_peft_model(model, lora_cfg)
    except ValueError:
        if config.lora.target_modules:
            raise
        # Fallback for older PEFT / DistilBERT where "all-linear" may not match attention names.
        for fallback_targets in (["q_lin", "v_lin"], ["query", "value"], ["q_proj", "v_proj"]):
            try:
                fb_cfg = peft_mod.LoraConfig(
                    task_type=task_type,
                    r=config.lora.r,
                    lora_alpha=config.lora.alpha,
                    lora_dropout=config.lora.dropout,
                    target_modules=fallback_targets,
                    bias="none",
                )
                return peft_mod.get_peft_model(model, fb_cfg)
            except ValueError:
                continue
        raise


def _save_adapter(model: Any, tokenizer: Any, adapter_dir: Path) -> None:
    """Save the trained model. The files of an earlier one go first: they could be of another kind."""
    adapter_dir.mkdir(parents=True, exist_ok=True)
    for path in {path for name in SAVED_FILES for path in adapter_dir.glob(name) if path.is_file()}:
        path.unlink()
    model.save_pretrained(adapter_dir)
    tokenizer.save_pretrained(adapter_dir)


def train_model[T](
    ctx: TrainingContext,
    model: Any,
    train_dataset: Any,
    *,
    after: Callable[[Any], T],
    include_eval_batch_size: bool = False,
    **trainer_options: Any,
) -> tuple[float, list[dict[str, Any]], T]:
    """Train ``model``. Return the seconds, the loss history and what ``after`` makes with the trainer."""
    transformers = ctx.mods["transformers"]
    use_fp16, use_bf16, _dtype = _resolve_precision(
        ctx.config.precision, torch_mod=ctx.mods["torch"], device=ctx.device
    )
    train_tmp = ctx.adapter_dir.parent / "_hf_tmp"
    train_tmp.mkdir(parents=True, exist_ok=True)
    try:
        training_args = _build_training_args(
            transformers,
            output_dir=train_tmp,
            config=ctx.config,
            runtime=ctx.runtime,
            use_fp16=use_fp16,
            use_bf16=use_bf16,
            device=ctx.device,
            num_train_examples=len(train_dataset),
            include_eval_batch_size=include_eval_batch_size,
        )
        trainer = transformers.Trainer(
            model=model, args=training_args, train_dataset=train_dataset, **trainer_options
        )
        started = time.perf_counter()
        trainer.train()
        seconds = max(time.perf_counter() - started, 1e-6)
        extra = after(trainer)
        return seconds, _extract_epoch_history(list(trainer.state.log_history)), extra
    finally:
        shutil.rmtree(train_tmp, ignore_errors=True)


def _benchmark_variants(config: LLMConfig) -> list[VariantName]:
    return ["base", "tuned"] if config.prompt_benchmark.compare_base_vs_tuned else ["tuned"]


def finish_prompt_benchmark(
    raw_out: dict[str, Any], config: LLMConfig, out_path: Path, generate_fn: BenchmarkGenerateFn | None
) -> PromptBenchmarkSummary | None:
    """Return the prompt benchmark of the backend, or run it with ``generate_fn`` if there is none."""
    summary: PromptBenchmarkSummary | None = raw_out.get("prompt_benchmark")
    if summary is None and config.prompt_benchmark.enabled and generate_fn is not None:
        summary = run_prompt_benchmark(
            config.prompt_benchmark,
            variants=_benchmark_variants(config),
            output_dir=out_path / "prompt_benchmark",
            base_model_name=config.base_model,
            generate_fn=generate_fn,
        )
    return summary


def tokens_per_second(tokens: int, seconds: float) -> float | None:
    return round(tokens / seconds, 2) if tokens > 0 else None


def model_size_metrics(raw_out: dict[str, Any]) -> dict[str, Any]:
    return {
        "trainable_params": int(raw_out.get("trainable_params", 0)),
        "total_params": int(raw_out.get("total_params", 0)),
        "trainable_pct": float(raw_out.get("trainable_pct", 0.0)),
        "peak_vram_mb": raw_out.get("peak_vram_mb"),
    }


def benchmark_metrics(summary: PromptBenchmarkSummary | None) -> dict[str, Any]:
    """Return the scores of the prompt benchmark that belong in ``llm_metrics.csv``."""
    scores = summary.summary_metrics if summary is not None else {}
    names = ("base_pass_rate", "tuned_pass_rate", "score_delta")
    return {f"prompt_bench_{name}": scores.get(name) for name in names} if scores else {}


HARDWARE_STATS = (
    "device_used", "train_subword_tokens", "train_subword_tokens_per_sec", "eval_subword_tokens",
    "eval_subword_tokens_per_sec", "decode_subword_tokens", "decode_tokens_per_sec", "peak_vram_mb",
    "trainable_params", "total_params", "trainable_pct",
)  # fmt: skip


def save_run(
    out_path: Path,
    adapter_dir: Path,
    config: LLMConfig,
    metrics: dict[str, Any],
    raw_out: dict[str, Any],
    prompt_benchmark: PromptBenchmarkSummary | None,
    *,
    details: dict[str, Any] | None = None,
) -> LLMRunResult:
    """Write the metrics and the settings of a run (never the token), and list its files."""
    pd.DataFrame([metrics]).to_csv(out_path / "llm_metrics.csv", index=False, encoding="utf-8")
    history = raw_out.get("epoch_history", [])
    details = details or {}
    meta = {
        "task": metrics["task"],
        "mode": config.mode,
        "base_model": config.base_model,
        **({"label_classes": details["label_classes"]} if "label_classes" in details else {}),
        "lora": config.lora.model_dump(mode="json"),
        "qlora": config.qlora.model_dump(mode="json"),
        **{name: value for name, value in details.items() if name != "label_classes"},
        "max_length": config.max_length,
        "metrics": metrics,
        "epoch_history": history,
        "prompt_benchmark": (prompt_benchmark.summary_metrics if prompt_benchmark is not None else None) or None,
    }
    (out_path / "llm_meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    saved = adapter_dir if config.save_adapter and adapter_dir.is_dir() else None
    return LLMRunResult(
        metrics=metrics,
        epoch_history=list(history),
        artifacts=_collect_artifacts(out_path, saved, prompt_benchmark),
        adapter_dir=saved,
        hardware_stats={name: metrics[name] for name in HARDWARE_STATS if name in metrics},
        prompt_benchmark=prompt_benchmark,
    )


def _collect_artifacts(
    folder: Path, adapter_dir: Path | None, prompt_benchmark: PromptBenchmarkSummary | None
) -> dict[str, dict[str, str]]:
    """List the files of a run with their SHA-256."""
    files = {"meta": folder / "llm_meta.json", "metrics": folder / "llm_metrics.csv"}
    if adapter_dir is not None:
        files |= {f"adapter_{path.name}": path for path in sorted(adapter_dir.iterdir()) if path.is_file() and path.name in MODEL_FILES}
    artifacts = {name: {"path": str(path), "sha256": sha256_file(path)} for name, path in files.items()}
    if prompt_benchmark is not None:
        artifacts |= {f"prompt_benchmark_{name}": info for name, info in prompt_benchmark.artifacts.items()}
    return artifacts
