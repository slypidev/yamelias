"""Fine-tune a model that writes text to answer prompts (instruction SFT)."""

from __future__ import annotations

import math
import random
import time
from pathlib import Path
from typing import Any

import pandas as pd

from yamelias.core.config import LLMConfig, RuntimeConfig
from yamelias.core.errors import DataError
from yamelias.core.words import normalized_text_hash
from yamelias.llm.benchmark import PromptBenchmarkSummary
from yamelias.llm.common import (
    LLMRunResult,
    TrainingContext,
    _count_trainable_params,
    _release_cuda_memory,
    benchmark_metrics,
    model_size_metrics,
    save_run,
    tokens_per_second,
    trained_epochs,
    validation_rows,
)
from yamelias.llm.formatting import format_instruction_sft_example, truncate_instruction_prompt
from yamelias.llm.generative import (
    TokenRow,
    benchmark_trained_model,
    collate_rows,
    load_generative_model,
    pad_token_id,
    token_row,
    train_on_rows,
)

Pair = tuple[str, str]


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
            hint=f"Available columns: {list(df.columns)}. Configure llm.content_column and llm.target_column "
            "(or llm.data.prompt_column and llm.data.target_column).",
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
        digest = normalized_text_hash(None, p_txt)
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
) -> tuple[list[TokenRow], int]:
    """Turn (prompt, answer) pairs into tokens. A pair whose answer does not fit in max_length is left out."""
    eos_id = tokenizer.eos_token_id
    sys_prompt = config.prompt_benchmark.system_prompt
    rows: list[TokenRow] = []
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
        row = token_row(prompt_ids, target_ids, config.max_length)
        if not any(lbl != -100 for lbl in row["labels"]):
            continue
        tok_count += len(row["input_ids"])
        rows.append(row)
    return rows, tok_count


def _mean_loss(rows: list[TokenRow], model: Any, torch: Any, *, pad_id: int) -> float | None:
    """Return the mean loss of the rows that the model has not seen."""
    model_device = next(model.parameters()).device
    losses: list[float] = []
    with torch.no_grad():
        for row in rows:
            batch = collate_rows([row], torch=torch, pad_id=pad_id)
            out = model(**{k: v.to(model_device) for k, v in batch.items()})
            loss = float(out.loss.detach().cpu().item())
            if math.isfinite(loss):
                losses.append(loss)
    return round(sum(losses) / len(losses), 6) if losses else None


def train_instruction_sft(train_pairs: list[Pair], eval_pairs: list[Pair], ctx: TrainingContext) -> dict[str, Any]:
    """Train on the training pairs, and measure the loss on the others."""
    config, torch = ctx.config, ctx.mods["torch"]
    tokenizer, model = load_generative_model(ctx)
    trainable_params, total_params, trainable_pct = _count_trainable_params(model)

    pad_id = pad_token_id(tokenizer)
    fit, held_out = validation_rows([prompt for prompt, _ in train_pairs], config, int(ctx.runtime.random_state))
    train_rows, train_subword_tokens = _encode_sft_pairs([train_pairs[i] for i in fit], tokenizer, config)
    val_rows, _ = _encode_sft_pairs([train_pairs[i] for i in held_out], tokenizer, config)
    if held_out and not (train_rows and val_rows):
        raise DataError(
            code="YAM-DAT-006",
            origin="llm.early_stopping",
            cause="Too few training pairs fit in llm.max_length to also validate with some of them.",
            hint="Increase llm.max_length, use more rows, or set llm.early_stopping.enabled=false.",
        )
    eval_rows, eval_subword_tokens = _encode_sft_pairs(eval_pairs, tokenizer, config)
    train_seconds, epoch_history = train_on_rows(ctx, model, train_rows, pad_id=pad_id, val_rows=val_rows)

    # Compute held-out eval loss after training (zero test leakage during training)
    model.eval()
    started = time.perf_counter()
    eval_loss = _mean_loss(eval_rows, model, torch, pad_id=pad_id)
    eval_seconds = max(time.perf_counter() - started, 1e-6)

    if config.save_adapter:
        ctx.save_adapter(model, tokenizer, ctx.adapter_dir)
    prompt_benchmark, peak_vram = benchmark_trained_model(ctx, model, tokenizer)
    del model
    _release_cuda_memory(torch)

    return {
        "eval_loss": eval_loss,
        "epoch_history": epoch_history,
        "train_seconds": round(train_seconds, 4),
        "eval_seconds": round(eval_seconds, 4),
        "train_subword_tokens": int(round(train_subword_tokens * trained_epochs(config, epoch_history))),
        "eval_subword_tokens": eval_subword_tokens,
        "validation_samples": len(val_rows),
        "trainable_params": trainable_params,
        "total_params": total_params,
        "trainable_pct": trainable_pct,
        "peak_vram_mb": peak_vram,
        "prompt_benchmark": prompt_benchmark,
    }


def summarize_sft(
    raw_out: dict[str, Any],
    config: LLMConfig,
    prompt_benchmark: PromptBenchmarkSummary | None,
    *,
    device: str,
    train_samples: int,
    test_samples: int,
    out_path: Path,
    adapter_dir: Path,
) -> LLMRunResult:
    """Turn what the backend returned into metrics and files."""
    train_s = max(float(raw_out.get("train_seconds", 0.0)), 1e-6)
    eval_s = max(float(raw_out.get("eval_seconds", 0.0)), 1e-6)
    train_toks = int(raw_out.get("train_subword_tokens", 0))
    eval_toks = int(raw_out.get("eval_subword_tokens", 0))
    eval_loss = raw_out.get("eval_loss")
    scores = prompt_benchmark.summary_metrics if prompt_benchmark is not None else {}
    metrics: dict[str, Any] = {
        "task": "instruction_sft",
        "mode": config.mode,
        "base_model": config.base_model,
        "lora_enabled": bool(config.lora.enabled),
        "device_used": device,
        "train_samples": train_samples,
        "test_samples": test_samples,
        "eval_loss": eval_loss,
        "eval_perplexity": (
            round(min(math.exp(float(eval_loss)), 1e6), 4)
            if eval_loss is not None and float(eval_loss) < 50.0
            else None
        ),
        "train_seconds": round(train_s, 4),
        "eval_seconds": round(eval_s, 4),
        "predict_ms_per_doc": round((eval_s / max(1, test_samples)) * 1000.0, 4),
        "train_subword_tokens": train_toks,
        "train_subword_tokens_per_sec": tokens_per_second(train_toks, train_s),
        "eval_subword_tokens": eval_toks,
        "eval_subword_tokens_per_sec": tokens_per_second(eval_toks, eval_s),
        "decode_tokens_per_sec": scores.get("tuned_mean_decode_tok_s") or scores.get("base_mean_decode_tok_s"),
        **model_size_metrics(raw_out),
        **benchmark_metrics(prompt_benchmark),
    }
    return save_run(out_path, adapter_dir, config, metrics, raw_out, prompt_benchmark)
