"""What the models that write text share, whether they learn to classify or to answer."""

from __future__ import annotations

from typing import Any

from yamelias.core.benchmark import peak_cuda_vram_mb
from yamelias.llm.benchmark import (
    PromptBenchmarkSummary,
    _generate_with_hf_model,
    run_prompt_benchmark,
)
from yamelias.llm.common import (
    TrainingContext,
    _benchmark_variants,
    _hf_dtype_kwarg,
    _resolve_precision,
    apply_update,
    train_model,
)

TokenRow = dict[str, list[int]]


def _benchmark_answer(ctx: TrainingContext, model: Any, tokenizer: Any, prompt: str, variant: Any) -> dict[str, Any]:
    return _generate_with_hf_model(
        model,
        tokenizer,
        user_prompt=prompt,
        bench_cfg=ctx.config.prompt_benchmark,
        variant=variant,
        torch_mod=ctx.mods["torch"],
        max_length=ctx.config.max_length,
        reset_peak_memory=False,
    )


def _answer_before_training(ctx: TrainingContext, model: Any, tokenizer: Any) -> None:
    """Keep the answers of the original model, if it will not be there after the training.

    With most adapters it is enough to turn them off. The other updates replace the original weights.
    """
    config, benchmark = ctx.config, ctx.config.prompt_benchmark
    replaced = config.update_method in ("full", "freeze") or config.lora_variant == "pissa"
    if not (replaced and benchmark.enabled and benchmark.compare_base_vs_tuned):
        return
    model.to(ctx.device)  # as in the other answers, so that their speeds can be compared
    for spec in benchmark.prompts:
        ctx.base_answers[spec.prompt] = _benchmark_answer(ctx, model, tokenizer, spec.prompt, "base")
    ctx.mods["transformers"].set_seed(int(ctx.runtime.random_state))  # answering can use random numbers


def load_generative_model(ctx: TrainingContext) -> tuple[Any, Any]:
    """Load the tokenizer and the model, ready to train the weights that ``llm.update`` says."""
    config, transformers = ctx.config, ctx.mods["transformers"]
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
    if config.mode == "causal_qlora" and hasattr(ctx.mods["peft"], "prepare_model_for_kbit_training"):
        model = ctx.mods["peft"].prepare_model_for_kbit_training(model)
    _answer_before_training(ctx, model, tokenizer)
    return tokenizer, apply_update(ctx, model, task_type_name="CAUSAL_LM")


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
    ctx: TrainingContext, model: Any, rows: list[TokenRow], *, pad_id: int, val_rows: list[TokenRow] | None = None
) -> tuple[float, list[dict[str, Any]]]:
    """Train on rows of tokens, stopping early if there are validation rows. Return the seconds and the loss history."""
    torch = ctx.mods["torch"]

    class _RowsDataset(torch.utils.data.Dataset):
        def __init__(self, rows: list[TokenRow]) -> None:
            self._rows = rows

        def __len__(self) -> int:
            return len(self._rows)

        def __getitem__(self, idx: int) -> TokenRow:
            return self._rows[idx]

    seconds, history, _ = train_model(
        ctx,
        model,
        _RowsDataset(rows),
        after=lambda _trainer: None,
        eval_dataset=_RowsDataset(val_rows) if val_rows else None,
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

    def _answer(prompt: str, variant: Any, _spec: Any, _bench_cfg: Any) -> dict[str, Any]:
        if variant == "base":
            return ctx.base_answers[prompt]
        return _benchmark_answer(ctx, model, tokenizer, prompt, variant)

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
        generate_fn=_answer if ctx.base_answers else None,
    )
    peaks = [peak for peak in (peak_vram, peak_cuda_vram_mb() if on_gpu else None) if peak is not None]
    return summary, max(peaks, default=None)
