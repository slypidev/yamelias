"""What the models that write text share, whether they learn to classify or to answer."""

from __future__ import annotations

from typing import Any

from yamelias.core.benchmark import peak_cuda_vram_mb
from yamelias.llm.benchmark import PromptBenchmarkSummary, run_prompt_benchmark
from yamelias.llm.common import (
    TrainingContext,
    _apply_lora_adapter,
    _benchmark_variants,
    _hf_dtype_kwarg,
    _resolve_precision,
    train_model,
)

TokenRow = dict[str, list[int]]


def load_generative_model(ctx: TrainingContext) -> tuple[Any, Any]:
    """Load the tokenizer and the model, with a new LoRA adapter."""
    config, transformers, peft_mod = ctx.config, ctx.mods["transformers"], ctx.mods["peft"]
    _fp16, _bf16, compute_dtype = _resolve_precision(
        config.precision, torch_mod=ctx.mods["torch"], device=ctx.device
    )
    # Seed before loading: Trainer seeds too late for the new LoRA / classification head weights.
    transformers.set_seed(int(ctx.runtime.random_state))
    tokenizer = transformers.AutoTokenizer.from_pretrained(config.base_model, token=ctx.hf_token)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "right"

    load_kwargs: dict[str, Any] = {"token": ctx.hf_token}
    if config.mode == "causal_qlora":
        load_kwargs["quantization_config"] = transformers.BitsAndBytesConfig(
            load_in_4bit=config.qlora.load_in_4bit,
            bnb_4bit_quant_type=config.qlora.bnb_4bit_quant_type,
            bnb_4bit_use_double_quant=config.qlora.bnb_4bit_use_double_quant,
            bnb_4bit_compute_dtype=compute_dtype,
        )
        load_kwargs["device_map"] = "auto"
    elif ctx.device == "cuda":
        load_kwargs.update(_hf_dtype_kwarg(transformers, compute_dtype))

    model = transformers.AutoModelForCausalLM.from_pretrained(config.base_model, **load_kwargs)
    if config.mode == "causal_qlora" and hasattr(peft_mod, "prepare_model_for_kbit_training"):
        model = peft_mod.prepare_model_for_kbit_training(model)
    model = _apply_lora_adapter(model, config, peft_mod=peft_mod, task_type_name="CAUSAL_LM")
    return tokenizer, model


def pad_token_id(tokenizer: Any) -> int:
    return tokenizer.pad_token_id if tokenizer.pad_token_id is not None else 0


def token_row(prompt_ids: list[int], answer_ids: list[int], max_length: int) -> TokenRow:
    """Join a prompt and its answer. The prompt is masked with -100: only the answer is learned."""
    input_ids = (prompt_ids + answer_ids)[:max_length]
    return {
        "input_ids": input_ids,
        "attention_mask": [1] * len(input_ids),
        "labels": ([-100] * len(prompt_ids) + answer_ids)[:max_length],
    }


def collate_rows(batch: list[TokenRow], *, torch: Any, pad_id: int) -> dict[str, Any]:
    """Pad the rows to the longest one."""
    max_len = max(len(item["input_ids"]) for item in batch)
    padding = {"input_ids": pad_id, "attention_mask": 0, "labels": -100}
    return {
        name: torch.tensor(
            [item[name] + [filler] * (max_len - len(item[name])) for item in batch], dtype=torch.long
        )
        for name, filler in padding.items()
    }


def train_on_rows(
    ctx: TrainingContext, model: Any, rows: list[TokenRow], *, pad_id: int
) -> tuple[float, list[dict[str, Any]]]:
    """Train on rows of tokens. Return the seconds and the loss history."""
    torch = ctx.mods["torch"]

    class _RowsDataset(torch.utils.data.Dataset):
        def __len__(self) -> int:
            return len(rows)

        def __getitem__(self, idx: int) -> TokenRow:
            return rows[idx]

    seconds, history, _ = train_model(
        ctx,
        model,
        _RowsDataset(),
        after=lambda _trainer: None,
        data_collator=lambda batch: collate_rows(batch, torch=torch, pad_id=pad_id),
    )
    return seconds, history


def benchmark_trained_model(
    ctx: TrainingContext, model: Any, tokenizer: Any
) -> tuple[PromptBenchmarkSummary | None, float | None]:
    """Run the prompt benchmark if it is enabled. Return it with the peak VRAM of the whole step."""
    config, on_gpu = ctx.config, ctx.device == "cuda"
    # Capture peak training/eval VRAM BEFORE prompt benchmark (and never reset CUDA peak stats).
    peak_vram = peak_cuda_vram_mb() if on_gpu else None
    if not config.prompt_benchmark.enabled:
        return None, peak_vram
    summary = run_prompt_benchmark(
        config.prompt_benchmark,
        variants=_benchmark_variants(config),
        output_dir=ctx.adapter_dir.parent / "prompt_benchmark",
        model=model,
        tokenizer=tokenizer,
        torch_mod=ctx.mods["torch"],
        max_length=config.max_length,
        base_model_name=config.base_model,
        reset_peak_memory=False,
    )
    peaks = [peak for peak in (peak_vram, peak_cuda_vram_mb() if on_gpu else None) if peak is not None]
    return summary, max(peaks, default=None)
