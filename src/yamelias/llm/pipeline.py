"""Modular HuggingFace LLM fine-tuning engine (Encoders + Causal LoRA / QLoRA)."""

from __future__ import annotations

import gc
import hashlib
import inspect
import json
import logging
import math
import os
import random
import shutil
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)

from yamelias.core.benchmark import (
    cuda_native_bf16_supported,
    detect_hardware,
    peak_cuda_vram_mb,
    resolve_backend_device,
)
from yamelias.core.config import LLMConfig, RuntimeConfig
from yamelias.core.errors import ConfigError, DataError, StepExecutionError
from yamelias.core.hf import disable_hub_kernels_by_default
from yamelias.core.manifest import sha256_file
from yamelias.core.splitting import SplitBundle, split_corpus
from yamelias.llm.benchmark import (
    BenchmarkGenerateFn,
    PromptBenchmarkSummary,
    VariantName,
    run_prompt_benchmark,
)
from yamelias.llm.formatting import (
    format_classification_prompt,
    format_instruction_sft_example,
    format_sft_example,
    parse_predicted_label,
    truncate_instruction_prompt,
    truncate_text_for_prompt,
)

_LOGGER = logging.getLogger(__name__)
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


def _run_hf_encoder_backend(
    split: SplitBundle,
    config: LLMConfig,
    runtime: RuntimeConfig,
    *,
    device: str,
    adapter_dir: Path,
    hf_token: str | None,
) -> dict[str, Any]:
    mods = _require_llm_deps(config.mode, require_peft=config.lora.enabled)
    torch = mods["torch"]
    transformers = mods["transformers"]
    use_fp16, use_bf16, _dtype = _resolve_precision(config.precision, torch_mod=torch, device=device)

    label_classes = [str(c) for c in split.label_encoder.classes_.tolist()]
    id2label = {i: lbl for i, lbl in enumerate(label_classes)}
    label2id = {lbl: i for i, lbl in enumerate(label_classes)}

    # Seed before loading: Trainer seeds too late for the new LoRA / classification head weights.
    transformers.set_seed(int(runtime.random_state))
    tokenizer = transformers.AutoTokenizer.from_pretrained(config.base_model, token=hf_token)
    if tokenizer.pad_token is None and tokenizer.eos_token is not None:
        tokenizer.pad_token = tokenizer.eos_token

    model = transformers.AutoModelForSequenceClassification.from_pretrained(
        config.base_model,
        num_labels=len(label_classes),
        id2label=id2label,
        label2id=label2id,
        token=hf_token,
    )
    if getattr(model.config, "pad_token_id", None) is None and tokenizer.pad_token_id is not None:
        model.config.pad_token_id = tokenizer.pad_token_id

    if config.lora.enabled:
        model = _apply_lora_adapter(
            model, config, peft_mod=mods["peft"], task_type_name="SEQ_CLS"
        )

    trainable_params, total_params, trainable_pct = _count_trainable_params(model)

    train_enc = tokenizer(
        split.x_train.tolist(),
        truncation=True,
        padding=True,
        max_length=config.max_length,
    )
    test_enc = tokenizer(
        split.x_test.tolist(),
        truncation=True,
        padding=True,
        max_length=config.max_length,
    )
    train_subword_tokens = int(sum(sum(mask) for mask in train_enc["attention_mask"]))
    test_subword_tokens = int(sum(sum(mask) for mask in test_enc["attention_mask"]))

    class _EncodedDataset(torch.utils.data.Dataset):
        def __init__(self, enc: dict[str, Any], labels: np.ndarray) -> None:
            self._enc = enc
            self._labels = labels.tolist()

        def __len__(self) -> int:
            return len(self._labels)

        def __getitem__(self, idx: int) -> dict[str, Any]:
            item = {k: torch.tensor(v[idx]) for k, v in self._enc.items()}
            item["labels"] = torch.tensor(int(self._labels[idx]), dtype=torch.long)
            return item

    train_ds = _EncodedDataset(train_enc, split.y_train)
    test_ds = _EncodedDataset(test_enc, split.y_test)

    train_tmp = adapter_dir.parent / "_hf_tmp"
    train_tmp.mkdir(parents=True, exist_ok=True)
    try:
        training_args = _build_training_args(
            transformers,
            output_dir=train_tmp,
            config=config,
            runtime=runtime,
            use_fp16=use_fp16,
            use_bf16=use_bf16,
            device=device,
            num_train_examples=len(train_ds),
            include_eval_batch_size=True,
        )

        trainer = transformers.Trainer(
            model=model,
            args=training_args,
            train_dataset=train_ds,
            processing_class=tokenizer,
        )

        t_train = time.perf_counter()
        trainer.train()
        train_seconds = max(time.perf_counter() - t_train, 1e-6)

        train_pred_out = trainer.predict(train_ds)
        train_logits = (
            train_pred_out.predictions[0]
            if isinstance(train_pred_out.predictions, tuple)
            else train_pred_out.predictions
        )
        y_train_pred = np.argmax(train_logits, axis=-1).tolist()

        t_eval = time.perf_counter()
        test_pred_out = trainer.predict(test_ds)
        eval_seconds = max(time.perf_counter() - t_eval, 1e-6)
        test_logits = (
            test_pred_out.predictions[0]
            if isinstance(test_pred_out.predictions, tuple)
            else test_pred_out.predictions
        )
        y_test_pred = np.argmax(test_logits, axis=-1).tolist()
        epoch_history = _extract_epoch_history(list(trainer.state.log_history))
    finally:
        shutil.rmtree(train_tmp, ignore_errors=True)

    if config.save_adapter:
        _save_adapter(model, tokenizer, adapter_dir)

    peak_vram = peak_cuda_vram_mb() if device == "cuda" else None
    del trainer, model
    _release_cuda_memory(torch)

    return {
        "y_train_pred": y_train_pred,
        "y_test_pred": y_test_pred,
        "epoch_history": epoch_history,
        "train_seconds": round(train_seconds, 4),
        "eval_seconds": round(eval_seconds, 4),
        "train_subword_tokens": int(round(train_subword_tokens * config.epochs)),
        "eval_subword_tokens": test_subword_tokens,
        "decode_subword_tokens": 0,
        "decode_seconds": 0.0,
        "unparsed_predictions": 0,
        "trainable_params": trainable_params,
        "total_params": total_params,
        "trainable_pct": trainable_pct,
        "peak_vram_mb": peak_vram,
    }


def _run_hf_causal_backend(
    split: SplitBundle,
    config: LLMConfig,
    runtime: RuntimeConfig,
    *,
    device: str,
    adapter_dir: Path,
    hf_token: str | None,
) -> dict[str, Any]:
    mods = _require_llm_deps(config.mode, require_peft=True)
    torch = mods["torch"]
    transformers = mods["transformers"]
    peft_mod = mods["peft"]
    use_fp16, use_bf16, compute_dtype = _resolve_precision(
        config.precision, torch_mod=torch, device=device
    )

    label_classes = [str(c) for c in split.label_encoder.classes_.tolist()]
    label_to_idx = {lbl: idx for idx, lbl in enumerate(label_classes)}

    # Seed before loading: Trainer seeds too late for the new LoRA / classification head weights.
    transformers.set_seed(int(runtime.random_state))
    tokenizer = transformers.AutoTokenizer.from_pretrained(config.base_model, token=hf_token)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "right"

    load_kwargs: dict[str, Any] = {"token": hf_token}
    if config.mode == "causal_qlora":
        load_kwargs["quantization_config"] = transformers.BitsAndBytesConfig(
            load_in_4bit=config.qlora.load_in_4bit,
            bnb_4bit_quant_type=config.qlora.bnb_4bit_quant_type,
            bnb_4bit_use_double_quant=config.qlora.bnb_4bit_use_double_quant,
            bnb_4bit_compute_dtype=compute_dtype,
        )
        load_kwargs["device_map"] = "auto"
    elif device == "cuda":
        load_kwargs.update(_hf_dtype_kwarg(transformers, compute_dtype))

    model = transformers.AutoModelForCausalLM.from_pretrained(config.base_model, **load_kwargs)
    if config.mode == "causal_qlora" and hasattr(peft_mod, "prepare_model_for_kbit_training"):
        model = peft_mod.prepare_model_for_kbit_training(model)
    model = _apply_lora_adapter(model, config, peft_mod=peft_mod, task_type_name="CAUSAL_LM")
    trainable_params, total_params, trainable_pct = _count_trainable_params(model)

    eos_id = tokenizer.eos_token_id
    pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else 0
    max_label_tokens = max(
        (len(tokenizer.encode(lbl, add_special_tokens=False)) for lbl in label_classes),
        default=4,
    ) + (1 if eos_id is not None else 0)

    def _encode_sft_rows(texts: list[str], y_indices: np.ndarray) -> tuple[list[dict[str, list[int]]], int]:
        rows: list[dict[str, list[int]]] = []
        tok_count = 0
        for txt, y_idx in zip(texts, y_indices.tolist()):
            lbl_str = label_classes[int(y_idx)]
            trimmed_txt = truncate_text_for_prompt(
                txt,
                tokenizer,
                label_classes,
                max_length=config.max_length,
                instruction=config.prompt.instruction,
                reserve_tokens=max_label_tokens,
            )
            prompt_str, answer_str = format_sft_example(
                trimmed_txt,
                lbl_str,
                label_classes,
                instruction=config.prompt.instruction,
            )
            prompt_ids = tokenizer.encode(prompt_str, add_special_tokens=True)
            answer_ids = tokenizer.encode(answer_str, add_special_tokens=False)
            if eos_id is not None:
                answer_ids = answer_ids + [int(eos_id)]
            input_ids = (prompt_ids + answer_ids)[: config.max_length]
            # Mask prompt tokens with -100 so SFT loss optimizes only the label completion.
            labels_ids = ([-100] * len(prompt_ids) + answer_ids)[: config.max_length]
            attn_mask = [1] * len(input_ids)
            tok_count += len(input_ids)
            rows.append(
                {
                    "input_ids": input_ids,
                    "attention_mask": attn_mask,
                    "labels": labels_ids,
                }
            )
        return rows, tok_count

    train_rows, train_subword_tokens = _encode_sft_rows(split.x_train.tolist(), split.y_train)

    class _SFTDataset(torch.utils.data.Dataset):
        def __init__(self, items: list[dict[str, list[int]]]) -> None:
            self._items = items

        def __len__(self) -> int:
            return len(self._items)

        def __getitem__(self, idx: int) -> dict[str, list[int]]:
            return self._items[idx]

    def _collate(batch: list[dict[str, list[int]]]) -> dict[str, Any]:
        max_len = max(len(item["input_ids"]) for item in batch)
        input_ids, attn_masks, labels_t = [], [], []
        for item in batch:
            pad_n = max_len - len(item["input_ids"])
            input_ids.append(item["input_ids"] + [pad_id] * pad_n)
            attn_masks.append(item["attention_mask"] + [0] * pad_n)
            labels_t.append(item["labels"] + [-100] * pad_n)
        return {
            "input_ids": torch.tensor(input_ids, dtype=torch.long),
            "attention_mask": torch.tensor(attn_masks, dtype=torch.long),
            "labels": torch.tensor(labels_t, dtype=torch.long),
        }

    train_tmp = adapter_dir.parent / "_hf_tmp"
    train_tmp.mkdir(parents=True, exist_ok=True)
    try:
        training_args = _build_training_args(
            transformers,
            output_dir=train_tmp,
            config=config,
            runtime=runtime,
            use_fp16=use_fp16,
            use_bf16=use_bf16,
            device=device,
            num_train_examples=len(train_rows),
        )

        trainer = transformers.Trainer(
            model=model,
            args=training_args,
            train_dataset=_SFTDataset(train_rows),
            data_collator=_collate,
        )
        t_train = time.perf_counter()
        trainer.train()
        train_seconds = max(time.perf_counter() - t_train, 1e-6)
        epoch_history = _extract_epoch_history(list(trainer.state.log_history))
    finally:
        shutil.rmtree(train_tmp, ignore_errors=True)

    # Greedy batched decoding on test set (and sampled train eval for overfitting check)
    model.eval()
    tokenizer.padding_side = "left"
    model_device = next(model.parameters()).device

    def _predict_causal(texts: list[str]) -> tuple[list[int], int, int, float, int]:
        preds: list[int] = []
        prompt_tok_total = 0
        gen_tok_total = 0
        unparsed = 0
        bs = max(1, int(config.eval_batch_size))
        t0 = time.perf_counter()
        with torch.no_grad():
            for i in range(0, len(texts), bs):
                batch_texts = texts[i : i + bs]
                prompts = [
                    format_classification_prompt(
                        truncate_text_for_prompt(
                            t,
                            tokenizer,
                            label_classes,
                            max_length=config.max_length,
                            instruction=config.prompt.instruction,
                            reserve_tokens=max_label_tokens,
                        ),
                        label_classes,
                        instruction=config.prompt.instruction,
                    )
                    for t in batch_texts
                ]
                enc = tokenizer(
                    prompts,
                    return_tensors="pt",
                    padding=True,
                    truncation=True,
                    max_length=config.max_length,
                )
                prompt_tok_total += int(enc["attention_mask"].sum().item())
                prompt_width = int(enc["input_ids"].shape[1])
                enc = {k: v.to(model_device) for k, v in enc.items()}
                generated = model.generate(  # noqa: F821 (deleted later to free memory)
                    **enc,
                    max_new_tokens=int(config.prompt.max_new_tokens),
                    do_sample=False,
                    pad_token_id=pad_id,
                )
                new_tokens = generated[:, prompt_width:]
                # Exclude pad tokens after early-stopping EOS when measuring decode throughput.
                gen_tok_total += int((new_tokens != pad_id).sum().item())
                decoded = tokenizer.batch_decode(new_tokens, skip_special_tokens=True)
                for text_out in decoded:
                    parsed = parse_predicted_label(text_out, label_classes)
                    if parsed is None:
                        unparsed += 1
                        preds.append(-1)
                    else:
                        preds.append(label_to_idx[parsed])
        elapsed = max(time.perf_counter() - t0, 1e-6)
        return preds, prompt_tok_total, gen_tok_total, elapsed, unparsed

    y_test_pred, test_prompt_toks, test_gen_toks, eval_seconds, unparsed_test = _predict_causal(
        split.x_test.tolist()
    )
    train_eval_cap = min(len(split.x_train), max(len(split.x_test), 64))
    y_train_pred, _, _, _, _ = _predict_causal(split.x_train.tolist()[:train_eval_cap])

    if config.save_adapter:
        _save_adapter(model, tokenizer, adapter_dir)

    # Capture peak training/eval VRAM BEFORE prompt benchmark (and never reset CUDA peak stats).
    stage_peak_vram = peak_cuda_vram_mb() if device == "cuda" else None

    prompt_bench_summary: PromptBenchmarkSummary | None = None
    if config.prompt_benchmark.enabled:
        bench_variants: list[VariantName] = (
            ["base", "tuned"] if config.prompt_benchmark.compare_base_vs_tuned else ["tuned"]
        )
        prompt_bench_summary = run_prompt_benchmark(
            config.prompt_benchmark,
            variants=bench_variants,
            output_dir=adapter_dir.parent / "prompt_benchmark",
            model=model,
            tokenizer=tokenizer,
            torch_mod=torch,
            max_length=config.max_length,
            base_model_name=config.base_model,
            reset_peak_memory=False,
        )
        post_bench_vram = peak_cuda_vram_mb() if device == "cuda" else None
        if post_bench_vram is not None:
            stage_peak_vram = (
                max(stage_peak_vram, post_bench_vram)
                if stage_peak_vram is not None
                else post_bench_vram
            )

    del trainer, model
    _release_cuda_memory(torch)

    return {
        "y_train_pred": y_train_pred,
        "y_train_true_slice": split.y_train[:train_eval_cap].tolist(),
        "y_test_pred": y_test_pred,
        "epoch_history": epoch_history,
        "train_seconds": round(train_seconds, 4),
        "eval_seconds": round(eval_seconds, 4),
        "train_subword_tokens": int(round(train_subword_tokens * config.epochs)),
        "eval_subword_tokens": test_prompt_toks,
        "decode_subword_tokens": test_gen_toks,
        "decode_seconds": round(eval_seconds, 4),
        "unparsed_predictions": unparsed_test,
        "trainable_params": trainable_params,
        "total_params": total_params,
        "trainable_pct": trainable_pct,
        "peak_vram_mb": stage_peak_vram,
        "prompt_benchmark": prompt_bench_summary,
    }


def _split_instruction_sft_pairs(
    df: pd.DataFrame,
    config: LLMConfig,
    runtime: RuntimeConfig,
) -> tuple[list[tuple[str, str]], list[tuple[str, str]]]:
    """Build deduplicated, leak-free train/eval ``(prompt, target)`` pairs for instruction SFT."""
    missing_cols = [
        col for col in (config.content_column, config.target_column) if col not in df.columns
    ]
    if missing_cols:
        raise DataError(
            code="YAM-DAT-003",
            origin="llm.instruction_sft",
            cause=f"Missing required column(s) for instruction SFT: {missing_cols}.",
            hint=f"Available columns: {list(df.columns)}. Configure llm.content_column and llm.target_column.",
        )

    seen_hashes: set[str] = set()
    pairs: list[tuple[str, str]] = []
    for _, row in df.iterrows():
        raw_p = row[config.content_column]
        raw_t = row[config.target_column]
        if pd.isna(raw_p) or pd.isna(raw_t):
            continue
        p_txt = str(raw_p).strip()
        t_txt = str(raw_t).strip()
        if not p_txt or not t_txt:
            continue
        digest = hashlib.sha256(p_txt.lower().encode("utf-8")).hexdigest()
        if digest in seen_hashes:
            continue
        seen_hashes.add(digest)
        pairs.append((p_txt, t_txt))
        if len(pairs) >= config.elements:
            break

    if len(pairs) < 4:
        raise DataError(
            code="YAM-DAT-006",
            origin="llm.instruction_sft",
            cause=f"Instruction SFT requires at least 4 unique non-empty (prompt, target) rows; found {len(pairs)}.",
            hint="Verify llm.content_column and llm.target_column contain non-empty pairs.",
        )

    rng = random.Random(int(runtime.random_state))
    rng.shuffle(pairs)
    n_eval = max(1, int(round(len(pairs) * float(config.test_size))))
    if n_eval >= len(pairs):
        n_eval = 1
    return pairs[:-n_eval], pairs[-n_eval:]


def _encode_sft_pairs(
    items: list[tuple[str, str]], tokenizer: Any, config: LLMConfig
) -> tuple[list[dict[str, list[int]]], int]:
    """Turn (prompt, answer) pairs into tokens. A pair whose answer does not fit in max_length is left out."""
    eos_id = tokenizer.eos_token_id
    sys_prompt = config.prompt_benchmark.system_prompt
    rows: list[dict[str, list[int]]] = []
    tok_count = 0
    for user_p, target_r in items:
        target_ids = tokenizer.encode(target_r, add_special_tokens=False)
        if eos_id is not None:
            target_ids = target_ids + [int(eos_id)]
        reserve = min(len(target_ids), max(16, config.max_length // 2))
        trimmed_p = truncate_instruction_prompt(
            user_p,
            tokenizer,
            max_length=config.max_length,
            system_prompt=sys_prompt,
            reserve_tokens=reserve,
        )
        prompt_str, _ = format_instruction_sft_example(
            trimmed_p, target_r, system_prompt=sys_prompt
        )
        prompt_ids = tokenizer.encode(prompt_str, add_special_tokens=True)
        input_ids = (prompt_ids + target_ids)[: config.max_length]
        labels_ids = ([-100] * len(prompt_ids) + target_ids)[: config.max_length]
        if not any(lbl != -100 for lbl in labels_ids):
            continue
        tok_count += len(input_ids)
        rows.append(
            {
                "input_ids": input_ids,
                "attention_mask": [1] * len(input_ids),
                "labels": labels_ids,
            }
        )
    return rows, tok_count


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
    mods = _require_llm_deps(config.mode, require_peft=True)
    torch = mods["torch"]
    transformers = mods["transformers"]
    peft_mod = mods["peft"]
    use_fp16, use_bf16, compute_dtype = _resolve_precision(
        config.precision, torch_mod=torch, device=device
    )

    # Seed before loading: Trainer seeds too late for the new LoRA / classification head weights.
    transformers.set_seed(int(runtime.random_state))
    tokenizer = transformers.AutoTokenizer.from_pretrained(config.base_model, token=hf_token)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "right"

    load_kwargs: dict[str, Any] = {"token": hf_token}
    if config.mode == "causal_qlora":
        load_kwargs["quantization_config"] = transformers.BitsAndBytesConfig(
            load_in_4bit=config.qlora.load_in_4bit,
            bnb_4bit_quant_type=config.qlora.bnb_4bit_quant_type,
            bnb_4bit_use_double_quant=config.qlora.bnb_4bit_use_double_quant,
            bnb_4bit_compute_dtype=compute_dtype,
        )
        load_kwargs["device_map"] = "auto"
    elif device == "cuda":
        load_kwargs.update(_hf_dtype_kwarg(transformers, compute_dtype))

    model = transformers.AutoModelForCausalLM.from_pretrained(config.base_model, **load_kwargs)
    if config.mode == "causal_qlora" and hasattr(peft_mod, "prepare_model_for_kbit_training"):
        model = peft_mod.prepare_model_for_kbit_training(model)
    model = _apply_lora_adapter(model, config, peft_mod=peft_mod, task_type_name="CAUSAL_LM")
    trainable_params, total_params, trainable_pct = _count_trainable_params(model)

    pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else 0

    train_rows, train_subword_tokens = _encode_sft_pairs(train_pairs, tokenizer, config)
    eval_rows, eval_subword_tokens = _encode_sft_pairs(eval_pairs, tokenizer, config)
    class _InstrDataset(torch.utils.data.Dataset):
        def __init__(self, items: list[dict[str, list[int]]]) -> None:
            self._items = items

        def __len__(self) -> int:
            return len(self._items)

        def __getitem__(self, idx: int) -> dict[str, list[int]]:
            return self._items[idx]

    def _collate(batch: list[dict[str, list[int]]]) -> dict[str, Any]:
        max_len = max(len(item["input_ids"]) for item in batch)
        input_ids, attn_masks, labels_t = [], [], []
        for item in batch:
            pad_n = max_len - len(item["input_ids"])
            input_ids.append(item["input_ids"] + [pad_id] * pad_n)
            attn_masks.append(item["attention_mask"] + [0] * pad_n)
            labels_t.append(item["labels"] + [-100] * pad_n)
        return {
            "input_ids": torch.tensor(input_ids, dtype=torch.long),
            "attention_mask": torch.tensor(attn_masks, dtype=torch.long),
            "labels": torch.tensor(labels_t, dtype=torch.long),
        }

    train_tmp = adapter_dir.parent / "_hf_tmp"
    train_tmp.mkdir(parents=True, exist_ok=True)
    try:
        training_args = _build_training_args(
            transformers,
            output_dir=train_tmp,
            config=config,
            runtime=runtime,
            use_fp16=use_fp16,
            use_bf16=use_bf16,
            device=device,
            num_train_examples=len(train_rows),
        )
        trainer = transformers.Trainer(
            model=model,
            args=training_args,
            train_dataset=_InstrDataset(train_rows),
            data_collator=_collate,
        )
        t_train = time.perf_counter()
        trainer.train()
        train_seconds = max(time.perf_counter() - t_train, 1e-6)
        epoch_history = _extract_epoch_history(list(trainer.state.log_history))
    finally:
        shutil.rmtree(train_tmp, ignore_errors=True)

    # Compute held-out eval loss after training (zero test leakage during training)
    model.eval()
    model_device = next(model.parameters()).device
    eval_losses: list[float] = []
    t_eval = time.perf_counter()
    with torch.no_grad():
        for item in eval_rows:
            batch = _collate([item])
            batch = {k: v.to(model_device) for k, v in batch.items()}
            out = model(**batch)
            loss_val = float(out.loss.detach().cpu().item())
            if math.isfinite(loss_val):
                eval_losses.append(loss_val)
    eval_seconds = max(time.perf_counter() - t_eval, 1e-6)
    mean_eval_loss = round(sum(eval_losses) / len(eval_losses), 6) if eval_losses else None

    if config.save_adapter:
        _save_adapter(model, tokenizer, adapter_dir)

    # Capture peak training/eval VRAM BEFORE prompt benchmark (and never reset CUDA peak stats).
    stage_peak_vram = peak_cuda_vram_mb() if device == "cuda" else None

    prompt_bench_summary: PromptBenchmarkSummary | None = None
    if config.prompt_benchmark.enabled:
        bench_variants: list[VariantName] = (
            ["base", "tuned"] if config.prompt_benchmark.compare_base_vs_tuned else ["tuned"]
        )
        prompt_bench_summary = run_prompt_benchmark(
            config.prompt_benchmark,
            variants=bench_variants,
            output_dir=adapter_dir.parent / "prompt_benchmark",
            model=model,
            tokenizer=tokenizer,
            torch_mod=torch,
            max_length=config.max_length,
            base_model_name=config.base_model,
            reset_peak_memory=False,
        )
        post_bench_vram = peak_cuda_vram_mb() if device == "cuda" else None
        if post_bench_vram is not None:
            stage_peak_vram = (
                max(stage_peak_vram, post_bench_vram)
                if stage_peak_vram is not None
                else post_bench_vram
            )

    del trainer, model
    _release_cuda_memory(torch)

    return {
        "eval_loss": mean_eval_loss,
        "epoch_history": epoch_history,
        "train_seconds": round(train_seconds, 4),
        "eval_seconds": round(eval_seconds, 4),
        "train_subword_tokens": int(round(train_subword_tokens * config.epochs)),
        "eval_subword_tokens": eval_subword_tokens,
        "trainable_params": trainable_params,
        "total_params": total_params,
        "trainable_pct": trainable_pct,
        "peak_vram_mb": stage_peak_vram,
        "prompt_benchmark": prompt_bench_summary,
    }


@dataclass(frozen=True)
class LLMPlan:
    """Everything that is decided before the model is loaded."""

    device: str
    hf_token: str | None = field(default=None, repr=False)
    split: SplitBundle | None = None  # classification
    train_pairs: list[tuple[str, str]] = field(default_factory=list)  # instruction_sft
    eval_pairs: list[tuple[str, str]] = field(default_factory=list)


def plan_llm(
    df: pd.DataFrame, config: LLMConfig, runtime: RuntimeConfig, *, check_libraries: bool = True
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
    if config.task == "instruction_sft":
        train_pairs, eval_pairs = _split_instruction_sft_pairs(df, config, runtime)
        plan = LLMPlan(device, hf_token, train_pairs=train_pairs, eval_pairs=eval_pairs)
    else:
        plan = LLMPlan(device, hf_token, split=split_corpus(df, config, runtime.random_state))
    if check_libraries:
        _check_model(plan, config)
    return plan


def _check_model(plan: LLMPlan, config: LLMConfig) -> None:
    """Check the libraries and the base model, reading only its small settings and tokenizer files."""
    if config.mode == "causal_qlora" and plan.device != "cuda":
        raise StepExecutionError(
            code="YAM-RUN-010",
            origin="llm.mode",
            cause="mode='causal_qlora' requires a CUDA-enabled GPU with bitsandbytes.",
            hint="Run on a GPU (e.g., Colab T4/L4/A100) or use mode='causal_lora'.",
        )
    needs_peft = config.lora.enabled or config.mode != "encoder_classification"
    transformers = _require_llm_deps(config.mode, require_peft=needs_peft)["transformers"]
    try:
        adapter = transformers.utils.find_adapter_config_file(config.base_model, token=plan.hf_token)
        if adapter:
            original = json.loads(Path(adapter).read_text(encoding="utf-8")).get("base_model_name_or_path")
            raise ConfigError(
                code="YAM-CFG-014",
                origin="llm.base_model",
                cause=f"'{config.base_model}' is an adapter: training would start again and lose what it learned.",
                hint=f"Use the model it was made from: {original}.",
            )
        model_config = transformers.AutoConfig.from_pretrained(config.base_model, token=plan.hf_token)
        if plan.train_pairs:
            tokenizer = transformers.AutoTokenizer.from_pretrained(config.base_model, token=plan.hf_token)
    except (OSError, ValueError) as exc:
        reason = (str(exc).strip() or type(exc).__name__).splitlines()[0]
        raise ConfigError(
            code="YAM-CFG-014",
            origin="llm.base_model",
            cause=f"Cannot open the model '{config.base_model}': {reason}",
            hint="Use the ID of a Hugging Face model or a local folder. "
            "Private and gated models also need hf_token_env.",
        ) from exc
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
    if plan.train_pairs and not any(_encode_sft_pairs([pair], tokenizer, config)[0] for pair in plan.train_pairs):
        raise DataError(
            code="YAM-DAT-006",
            origin="llm.instruction_sft",
            cause="Zero trainable instruction SFT examples remained within llm.max_length.",
            hint="Increase llm.max_length or shorten system_prompt / input prompts.",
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


def _save_adapter(model: Any, tokenizer: Any, adapter_dir: Path) -> None:
    """Save the trained model. The files of an earlier one go first: they could be of another kind."""
    adapter_dir.mkdir(parents=True, exist_ok=True)
    for path in {path for name in SAVED_FILES for path in adapter_dir.glob(name) if path.is_file()}:
        path.unlink()
    model.save_pretrained(adapter_dir)
    tokenizer.save_pretrained(adapter_dir)


def run_llm_finetuning(
    df: pd.DataFrame,
    config: LLMConfig,
    runtime: RuntimeConfig,
    *,
    output_dir: str | Path,
    backend_fn: Callable[..., dict[str, Any]] | None = None,
    benchmark_generate_fn: BenchmarkGenerateFn | None = None,
) -> LLMRunResult:
    """Fine-tune an encoder or causal LLM via LoRA/QLoRA (classification or instruction SFT) + optional prompt benchmark."""
    out_path = Path(output_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    adapter_dir = out_path / "adapter"

    plan = plan_llm(df, config, runtime, check_libraries=backend_fn is None)
    torch_device, hf_token = plan.device, plan.hf_token

    if config.task == "instruction_sft":
        train_pairs, eval_pairs = plan.train_pairs, plan.eval_pairs
        if backend_fn is not None:
            raw_out = backend_fn(
                train_pairs=train_pairs,
                eval_pairs=eval_pairs,
                config=config,
                runtime=runtime,
                device=torch_device,
                adapter_dir=adapter_dir,
                hf_token=hf_token,
            )
        else:
            raw_out = _run_hf_instruction_sft_backend(
                train_pairs,
                eval_pairs,
                config,
                runtime,
                device=torch_device,
                adapter_dir=adapter_dir,
                hf_token=hf_token,
            )

        prompt_bench: PromptBenchmarkSummary | None = raw_out.get("prompt_benchmark")
        if prompt_bench is None and config.prompt_benchmark.enabled and benchmark_generate_fn is not None:
            bench_variants: list[VariantName] = (
                ["base", "tuned"] if config.prompt_benchmark.compare_base_vs_tuned else ["tuned"]
            )
            prompt_bench = run_prompt_benchmark(
                config.prompt_benchmark,
                variants=bench_variants,
                output_dir=out_path / "prompt_benchmark",
                base_model_name=config.base_model,
                generate_fn=benchmark_generate_fn,
            )

        train_s = max(float(raw_out.get("train_seconds", 0.0)), 1e-6)
        eval_s = max(float(raw_out.get("eval_seconds", 0.0)), 1e-6)
        train_toks = int(raw_out.get("train_subword_tokens", 0))
        eval_toks = int(raw_out.get("eval_subword_tokens", 0))
        eval_loss = raw_out.get("eval_loss")
        eval_ppl = (
            round(min(math.exp(float(eval_loss)), 1e6), 4)
            if eval_loss is not None and float(eval_loss) < 50.0
            else None
        )
        train_tok_s = round(train_toks / train_s, 2) if train_toks > 0 else None
        eval_tok_s = round(eval_toks / eval_s, 2) if eval_toks > 0 else None

        bench_m = prompt_bench.summary_metrics if prompt_bench is not None else {}
        decode_tok_s = bench_m.get("tuned_mean_decode_tok_s") or bench_m.get("base_mean_decode_tok_s")

        metrics: dict[str, Any] = {
            "task": "instruction_sft",
            "mode": config.mode,
            "base_model": config.base_model,
            "lora_enabled": bool(config.lora.enabled),
            "device_used": torch_device,
            "train_samples": len(train_pairs),
            "test_samples": len(eval_pairs),
            "eval_loss": eval_loss,
            "eval_perplexity": eval_ppl,
            "train_seconds": round(train_s, 4),
            "eval_seconds": round(eval_s, 4),
            "predict_ms_per_doc": round((eval_s / max(1, len(eval_pairs))) * 1000.0, 4),
            "train_subword_tokens": train_toks,
            "train_subword_tokens_per_sec": train_tok_s,
            "eval_subword_tokens": eval_toks,
            "eval_subword_tokens_per_sec": eval_tok_s,
            "decode_tokens_per_sec": decode_tok_s,
            "trainable_params": int(raw_out.get("trainable_params", 0)),
            "total_params": int(raw_out.get("total_params", 0)),
            "trainable_pct": float(raw_out.get("trainable_pct", 0.0)),
            "peak_vram_mb": raw_out.get("peak_vram_mb"),
        }
        if bench_m:
            metrics["prompt_bench_base_pass_rate"] = bench_m.get("base_pass_rate")
            metrics["prompt_bench_tuned_pass_rate"] = bench_m.get("tuned_pass_rate")
            metrics["prompt_bench_score_delta"] = bench_m.get("score_delta")

        pd.DataFrame([metrics]).to_csv(out_path / "llm_metrics.csv", index=False, encoding="utf-8")
        meta_payload: dict[str, Any] = {
            "task": "instruction_sft",
            "mode": config.mode,
            "base_model": config.base_model,
            "lora": config.lora.model_dump(mode="json"),
            "qlora": config.qlora.model_dump(mode="json"),
            "max_length": config.max_length,
            "metrics": metrics,
            "epoch_history": raw_out.get("epoch_history", []),
            "prompt_benchmark": bench_m or None,
        }
        meta_path = out_path / "llm_meta.json"
        meta_path.write_text(json.dumps(meta_payload, indent=2), encoding="utf-8")

        saved = config.save_adapter and adapter_dir.is_dir()
        artifacts = _collect_artifacts(out_path, adapter_dir if saved else None, prompt_bench)

        hardware_stats = {
            "device_used": torch_device,
            "train_subword_tokens": train_toks,
            "train_subword_tokens_per_sec": train_tok_s,
            "eval_subword_tokens": eval_toks,
            "eval_subword_tokens_per_sec": eval_tok_s,
            "decode_tokens_per_sec": decode_tok_s,
            "peak_vram_mb": raw_out.get("peak_vram_mb"),
            "trainable_params": metrics["trainable_params"],
            "total_params": metrics["total_params"],
            "trainable_pct": metrics["trainable_pct"],
        }
        return LLMRunResult(
            metrics=metrics,
            epoch_history=list(raw_out.get("epoch_history", [])),
            artifacts=artifacts,
            adapter_dir=adapter_dir if saved else None,
            hardware_stats=hardware_stats,
            prompt_benchmark=prompt_bench,
        )

    split = plan.split
    assert split is not None
    if backend_fn is not None:
        raw_out = backend_fn(
            split=split,
            config=config,
            runtime=runtime,
            device=torch_device,
            adapter_dir=adapter_dir,
            hf_token=hf_token,
        )
    elif config.mode == "encoder_classification":
        raw_out = _run_hf_encoder_backend(
            split,
            config,
            runtime,
            device=torch_device,
            adapter_dir=adapter_dir,
            hf_token=hf_token,
        )
    else:
        raw_out = _run_hf_causal_backend(
            split,
            config,
            runtime,
            device=torch_device,
            adapter_dir=adapter_dir,
            hf_token=hf_token,
        )

    label_classes = [str(c) for c in split.label_encoder.classes_.tolist()]
    label_indices = list(range(len(label_classes)))

    y_test_true = split.y_test.tolist()
    y_test_pred = [int(v) for v in raw_out["y_test_pred"]]
    y_train_true = [int(v) for v in raw_out.get("y_train_true_slice", split.y_train.tolist())]
    y_train_pred = [int(v) for v in raw_out["y_train_pred"]]

    train_f1 = round(
        float(
            f1_score(
                y_train_true,
                y_train_pred,
                labels=label_indices,
                average="macro",
                zero_division=0,
            )
        ),
        6,
    )
    test_f1 = round(
        float(
            f1_score(
                y_test_true,
                y_test_pred,
                labels=label_indices,
                average="macro",
                zero_division=0,
            )
        ),
        6,
    )
    test_acc = round(float(accuracy_score(y_test_true, y_test_pred)), 6)
    test_prec = round(
        float(
            precision_score(
                y_test_true,
                y_test_pred,
                labels=label_indices,
                average="macro",
                zero_division=0,
            )
        ),
        6,
    )
    test_rec = round(
        float(
            recall_score(
                y_test_true,
                y_test_pred,
                labels=label_indices,
                average="macro",
                zero_division=0,
            )
        ),
        6,
    )
    cm = [
        [int(v) for v in row]
        for row in confusion_matrix(y_test_true, y_test_pred, labels=label_indices).tolist()
    ]

    failure_rows: list[dict[str, Any]] = []
    for txt, t_idx, p_idx in zip(split.x_test.tolist(), y_test_true, y_test_pred):
        if t_idx != p_idx:
            pred_lbl = label_classes[p_idx] if 0 <= p_idx < len(label_classes) else "__unparsed__"
            failure_rows.append(
                {
                    "model": f"llm_{config.mode}",
                    "true_label": label_classes[t_idx],
                    "predicted_label": pred_lbl,
                    "text": txt,
                }
            )

    train_s = max(float(raw_out.get("train_seconds", 0.0)), 1e-6)
    eval_s = max(float(raw_out.get("eval_seconds", 0.0)), 1e-6)
    decode_s = float(raw_out.get("decode_seconds", 0.0) or 0.0)
    train_toks = int(raw_out.get("train_subword_tokens", 0))
    eval_toks = int(raw_out.get("eval_subword_tokens", 0))
    decode_toks = int(raw_out.get("decode_subword_tokens", 0))
    n_test = max(1, len(y_test_true))

    train_tok_s = round(train_toks / train_s, 2) if train_toks > 0 else None
    eval_tok_s = round(eval_toks / eval_s, 2) if eval_toks > 0 else None
    decode_tok_s = round(decode_toks / max(decode_s, 1e-6), 2) if decode_toks > 0 and decode_s > 0 else None
    predict_ms_per_doc = round((eval_s / n_test) * 1000.0, 4)

    prompt_bench_cls: PromptBenchmarkSummary | None = raw_out.get("prompt_benchmark")
    if prompt_bench_cls is None and config.prompt_benchmark.enabled and benchmark_generate_fn is not None:
        bench_variants_cls: list[VariantName] = (
            ["base", "tuned"] if config.prompt_benchmark.compare_base_vs_tuned else ["tuned"]
        )
        prompt_bench_cls = run_prompt_benchmark(
            config.prompt_benchmark,
            variants=bench_variants_cls,
            output_dir=out_path / "prompt_benchmark",
            base_model_name=config.base_model,
            generate_fn=benchmark_generate_fn,
        )

    bench_m_cls = prompt_bench_cls.summary_metrics if prompt_bench_cls is not None else {}

    metrics = {
        "task": "classification",
        "mode": config.mode,
        "base_model": config.base_model,
        "lora_enabled": bool(config.lora.enabled),
        "device_used": torch_device,
        "train_samples": len(split.x_train),
        "test_samples": len(split.x_test),
        "train_f1_macro": train_f1,
        "test_accuracy": test_acc,
        "test_precision_macro": test_prec,
        "test_recall_macro": test_rec,
        "test_f1_macro": test_f1,
        "f1_gap": round(test_f1 - train_f1, 6),
        "unparsed_predictions": int(raw_out.get("unparsed_predictions", 0)),
        "train_seconds": round(train_s, 4),
        "eval_seconds": round(eval_s, 4),
        "predict_ms_per_doc": predict_ms_per_doc,
        "train_subword_tokens": train_toks,
        "train_subword_tokens_per_sec": train_tok_s,
        "eval_subword_tokens": eval_toks,
        "eval_subword_tokens_per_sec": eval_tok_s,
        "decode_subword_tokens": decode_toks,
        "decode_tokens_per_sec": decode_tok_s,
        "trainable_params": int(raw_out.get("trainable_params", 0)),
        "total_params": int(raw_out.get("total_params", 0)),
        "trainable_pct": float(raw_out.get("trainable_pct", 0.0)),
        "peak_vram_mb": raw_out.get("peak_vram_mb"),
    }
    if bench_m_cls:
        metrics["prompt_bench_base_pass_rate"] = bench_m_cls.get("base_pass_rate")
        metrics["prompt_bench_tuned_pass_rate"] = bench_m_cls.get("tuned_pass_rate")
        metrics["prompt_bench_score_delta"] = bench_m_cls.get("score_delta")

    # Persist structured metrics CSV + llm_meta.json (never includes hf_token!)
    pd.DataFrame([metrics]).to_csv(out_path / "llm_metrics.csv", index=False, encoding="utf-8")
    meta_payload = {
        "task": "classification",
        "mode": config.mode,
        "base_model": config.base_model,
        "label_classes": label_classes,
        "lora": config.lora.model_dump(mode="json"),
        "qlora": config.qlora.model_dump(mode="json"),
        "prompt": config.prompt.model_dump(mode="json"),
        "split": config.split.model_dump(mode="json"),
        "max_length": config.max_length,
        "metrics": metrics,
        "epoch_history": raw_out.get("epoch_history", []),
        "prompt_benchmark": bench_m_cls or None,
    }
    meta_path = out_path / "llm_meta.json"
    meta_path.write_text(json.dumps(meta_payload, indent=2), encoding="utf-8")

    saved = config.save_adapter and adapter_dir.is_dir()
    artifacts = _collect_artifacts(out_path, adapter_dir if saved else None, prompt_bench_cls)

    hardware_stats = {
        "device_used": torch_device,
        "train_subword_tokens": train_toks,
        "train_subword_tokens_per_sec": train_tok_s,
        "eval_subword_tokens": eval_toks,
        "eval_subword_tokens_per_sec": eval_tok_s,
        "decode_subword_tokens": decode_toks,
        "decode_tokens_per_sec": decode_tok_s,
        "peak_vram_mb": raw_out.get("peak_vram_mb"),
        "trainable_params": metrics["trainable_params"],
        "total_params": metrics["total_params"],
        "trainable_pct": metrics["trainable_pct"],
    }

    return LLMRunResult(
        metrics=metrics,
        epoch_history=list(raw_out.get("epoch_history", [])),
        confusion_matrix=cm,
        label_classes=label_classes,
        failures_df=pd.DataFrame(failure_rows),
        artifacts=artifacts,
        adapter_dir=adapter_dir if saved else None,
        dropped_classes=split.dropped_classes,
        hardware_stats=hardware_stats,
        prompt_benchmark=prompt_bench_cls,
    )
