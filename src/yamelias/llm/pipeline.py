"""Modular HuggingFace LLM fine-tuning engine (Encoders + Causal LoRA / QLoRA).

This module plans the work and chooses who does it. Each kind of training has its own module:
``encoder``, ``causal`` and ``sft``. The libraries and the saving of the model are looked up here,
and handed over to them, so that a test can replace them in one place.
"""

from __future__ import annotations

import os
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import pandas as pd

from yamelias.core.benchmark import detect_hardware, resolve_backend_device
from yamelias.core.config import LLMConfig, RuntimeConfig
from yamelias.core.errors import ConfigError, DataError, StepExecutionError
from yamelias.core.hf import explain_model_errors, find_adapted_model
from yamelias.core.splitting import SplitBundle, split_corpus
from yamelias.llm.benchmark import BenchmarkGenerateFn
from yamelias.llm.causal import train_causal_classifier
from yamelias.llm.common import (
    LLMRunResult,
    TrainingContext,
    _build_training_args,
    _hf_dtype_kwarg,
    _require_llm_deps,
    _resolve_precision,
    _save_adapter,
    check_pissa_rank,
    check_switch_libraries,
    finish_prompt_benchmark,
    oft_config_class,
    remove_pissa_start,
    validation_rows,
)
from yamelias.llm.encoder import train_encoder
from yamelias.llm.scoring import summarize_classification
from yamelias.llm.sft import (
    _encode_sft_pairs,
    _split_instruction_sft_pairs,
    summarize_sft,
    train_instruction_sft,
)

__all__ = [
    "LLMPlan",
    "LLMRunResult",
    "_build_training_args",
    "_hf_dtype_kwarg",
    "_resolve_precision",
    "plan_llm",
    "run_llm_finetuning",
]


def _needs_peft(config: LLMConfig) -> bool:
    return config.update_method in ("lora", "oft")


def _run_hf_encoder_backend(
    split: SplitBundle,
    config: LLMConfig,
    runtime: RuntimeConfig,
    *,
    device: str,
    adapter_dir: Path,
    hf_token: str | None,
) -> dict[str, Any]:
    mods = _require_llm_deps(config.mode, require_peft=_needs_peft(config))
    return train_encoder(split, TrainingContext(mods, config, runtime, device, adapter_dir, hf_token, _save_adapter))


def _run_hf_causal_backend(
    split: SplitBundle,
    config: LLMConfig,
    runtime: RuntimeConfig,
    *,
    device: str,
    adapter_dir: Path,
    hf_token: str | None,
) -> dict[str, Any]:
    mods = _require_llm_deps(config.mode, require_peft=_needs_peft(config))
    return train_causal_classifier(split, TrainingContext(mods, config, runtime, device, adapter_dir, hf_token, _save_adapter))


def _run_hf_instruction_sft_backend(
    train_pairs: list[tuple[str, str]],
    eval_pairs: list[tuple[str, str]],
    config: LLMConfig,
    runtime: RuntimeConfig,
    *,
    device: str,
    adapter_dir: Path,
    hf_token: str | None,
) -> dict[str, Any]:
    mods = _require_llm_deps(config.mode, require_peft=_needs_peft(config))
    ctx = TrainingContext(mods, config, runtime, device, adapter_dir, hf_token, _save_adapter)
    return train_instruction_sft(train_pairs, eval_pairs, ctx)


@dataclass(frozen=True)
class LLMPlan:
    """Everything that is decided before the model is loaded."""

    device: str
    hf_token: str | None = field(default=None, repr=False)
    split: SplitBundle | None = None  # classification
    train_pairs: list[tuple[str, str]] = field(default_factory=list)  # instruction_sft
    eval_pairs: list[tuple[str, str]] = field(default_factory=list)
    validation_samples: int = 0  # training rows that only decide when to stop


def plan_llm(
    df: pd.DataFrame,
    config: LLMConfig,
    runtime: RuntimeConfig,
    *,
    check_libraries: bool = True,
    precomputed_split: SplitBundle | None = None,
) -> LLMPlan:
    """Choose the device and split the data, or explain why the model cannot be trained. Trains nothing."""
    hw = detect_hardware(runtime.device, probe_gpu=(runtime.device != "cpu"))
    device = resolve_backend_device(runtime.device, backend="torch", hardware=hw)
    hf_token: str | None = None
    if config.hf_token_env:
        hf_token = os.environ.get(config.hf_token_env, "").strip()
        if not hf_token:
            raise ConfigError(
                code="YAM-CFG-002",
                origin="llm.hf_token_env",
                cause=f"Required HF token environment variable '{config.hf_token_env}' is not set.",
                hint=f"Export '{config.hf_token_env}' before running the LLM stage (or omit llm.hf_token_env for ungated models).",
            )
    config = config.with_data_columns()
    if config.task == "instruction_sft":
        train_pairs, eval_pairs = _split_instruction_sft_pairs(df, config, runtime)
        _fit, held_out = validation_rows([prompt for prompt, _ in train_pairs], config, runtime.random_state)
        plan = LLMPlan(
            device, hf_token, train_pairs=train_pairs, eval_pairs=eval_pairs, validation_samples=len(held_out)
        )
    else:
        split = precomputed_split if precomputed_split is not None else split_corpus(df, config, runtime.random_state)
        _fit, held_out = validation_rows(
            split.x_train.tolist(), config, runtime.random_state, split.y_train.tolist(), split.train_dates
        )
        plan = LLMPlan(device, hf_token, split=split, validation_samples=len(held_out))
    if check_libraries:
        _check_model(plan, config)
    return plan


def _empty_model(model_config: Any, mods: dict[str, Any], *, encoder: bool) -> Any:
    """Build the model without its weights, or return None if it cannot be built that way."""
    transformers = mods["transformers"]
    kind = transformers.AutoModelForSequenceClassification if encoder else transformers.AutoModelForCausalLM
    try:
        with mods["torch"].device("meta"):
            return kind.from_config(model_config)
    except Exception:  # each model builds itself in its own way; the training checks the real one again
        return None


def _check_model(plan: LLMPlan, config: LLMConfig) -> None:
    """Check the libraries and the base model, reading only its small settings and tokenizer files."""
    if config.mode == "causal_qlora" and plan.device != "cuda":
        raise StepExecutionError(
            code="YAM-RUN-010",
            origin="llm.mode",
            cause="mode='causal_qlora' requires a CUDA-enabled GPU with bitsandbytes.",
            hint="Run on a GPU (e.g., Colab T4/L4/A100) or use mode='causal_lora'.",
        )
    check_switch_libraries(config, plan.device)
    mods = _require_llm_deps(config.mode, require_peft=_needs_peft(config))
    transformers = mods["transformers"]
    if config.update_method == "oft":
        oft_config_class(mods["peft"])
    with explain_model_errors(config.base_model, "llm.base_model"):
        original = find_adapted_model(transformers, config.base_model, plan.hf_token)
        if original:
            raise ConfigError(
                code="YAM-CFG-014",
                origin="llm.base_model",
                cause=f"'{config.base_model}' is an adapter: training would start again and lose what it learned.",
                hint=f"Use the model it was made from: {original}.",
            )
        model_config = transformers.AutoConfig.from_pretrained(config.base_model, token=plan.hf_token)
        if plan.train_pairs:
            tokenizer = transformers.AutoTokenizer.from_pretrained(config.base_model, token=plan.hf_token)
    encoder = config.mode == "encoder_classification"
    kind = "SEQUENCE_CLASSIFICATION" if encoder else "CAUSAL_LM"
    if type(model_config) not in getattr(transformers, f"MODEL_FOR_{kind}_MAPPING"):
        raise ConfigError(
            code="YAM-CFG-014",
            origin="llm.base_model",
            cause=f"The model '{config.base_model}' ({model_config.model_type}) cannot be trained with mode='{config.mode}'.",
            hint="Use a model that classifies text, such as distilbert-base-uncased."
            if encoder
            else "Use a model that writes text, such as Qwen/Qwen2.5-0.5B-Instruct.",
        )
    if config.lora_variant == "pissa":
        empty = _empty_model(model_config, mods, encoder=encoder)
        if empty is not None:
            check_pissa_rank(empty, config, mods)
    if plan.train_pairs and not any(_encode_sft_pairs([pair], tokenizer, config)[0] for pair in plan.train_pairs):
        raise DataError(
            code="YAM-DAT-006",
            origin="llm.instruction_sft",
            cause="Zero trainable instruction SFT examples remained within llm.max_length.",
            hint="Increase llm.max_length or shorten system_prompt / input prompts.",
        )


def _train(
    plan: LLMPlan,
    config: LLMConfig,
    runtime: RuntimeConfig,
    backend_fn: Callable[..., dict[str, Any]] | None,
    **options: Any,
) -> dict[str, Any]:
    """Train with ``backend_fn``, or with the backend for the task and mode of ``config``."""
    options |= {"device": plan.device, "hf_token": plan.hf_token}
    if backend_fn is not None:
        rows = (
            {"split": plan.split}
            if plan.split is not None
            else {"train_pairs": plan.train_pairs, "eval_pairs": plan.eval_pairs}
        )
        return backend_fn(**rows, config=config, runtime=runtime, **options)
    if plan.split is None:
        return _run_hf_instruction_sft_backend(plan.train_pairs, plan.eval_pairs, config, runtime, **options)
    if config.mode == "encoder_classification":
        return _run_hf_encoder_backend(plan.split, config, runtime, **options)
    return _run_hf_causal_backend(plan.split, config, runtime, **options)


def run_llm_finetuning(
    df: pd.DataFrame,
    config: LLMConfig,
    runtime: RuntimeConfig,
    *,
    output_dir: str | Path,
    backend_fn: Callable[..., dict[str, Any]] | None = None,
    benchmark_generate_fn: BenchmarkGenerateFn | None = None,
    precomputed_split: SplitBundle | None = None,
    shared_split_details: dict[str, Any] | None = None,
) -> LLMRunResult:
    """Fine-tune an encoder or causal LLM via LoRA/QLoRA (classification or instruction SFT) + optional prompt benchmark."""
    out_path = Path(output_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    adapter_dir = out_path / "adapter"

    plan = plan_llm(df, config, runtime, check_libraries=backend_fn is None, precomputed_split=precomputed_split)
    try:
        raw_out = _train(plan, config, runtime, backend_fn, adapter_dir=adapter_dir)
    finally:
        remove_pissa_start(adapter_dir)  # still there if the training failed
    prompt_benchmark = finish_prompt_benchmark(raw_out, config, out_path, benchmark_generate_fn)
    if plan.split is None:
        return summarize_sft(
            raw_out,
            config,
            prompt_benchmark,
            device=plan.device,
            train_samples=len(plan.train_pairs),
            test_samples=len(plan.eval_pairs),
            out_path=out_path,
            adapter_dir=adapter_dir,
        )
    return summarize_classification(
        raw_out,
        config,
        prompt_benchmark,
        device=plan.device,
        split=plan.split,
        out_path=out_path,
        adapter_dir=adapter_dir,
        shared_split_details=shared_split_details,
    )
