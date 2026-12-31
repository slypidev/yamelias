"""Fine-tune a model that writes text to answer with the label of each text."""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from functools import cached_property
from typing import Any

import numpy as np

from yamelias.core.config import LLMConfig
from yamelias.core.splitting import SplitBundle
from yamelias.llm.common import (
    TrainingContext,
    _count_trainable_params,
    _release_cuda_memory,
    trained_epochs,
    validation_rows,
)
from yamelias.llm.formatting import (
    format_classification_prompt,
    format_sft_example,
    parse_predicted_label,
    truncate_text_for_prompt,
)
from yamelias.llm.generative import (
    TokenRow,
    benchmark_trained_model,
    load_generative_model,
    pad_token_id,
    token_row,
    train_on_rows,
)


@dataclass(frozen=True)
class _LabelPrompts:
    """Write the prompts, leaving room for the longest label."""

    tokenizer: Any
    config: LLMConfig
    label_classes: list[str]

    def _fit(self, text: str) -> str:
        return truncate_text_for_prompt(
            text,
            self.tokenizer,
            self.label_classes,
            max_length=self.config.max_length,
            instruction=self.config.prompt.instruction,
            reserve_tokens=self._label_tokens,
        )

    @cached_property
    def _label_tokens(self) -> int:
        return max(
            (len(self.tokenizer.encode(lbl, add_special_tokens=False)) for lbl in self.label_classes),
            default=4,
        ) + (1 if self.tokenizer.eos_token_id is not None else 0)

    def question(self, text: str) -> str:
        return format_classification_prompt(
            self._fit(text), self.label_classes, instruction=self.config.prompt.instruction
        )

    def training_row(self, text: str, label: str) -> TokenRow:
        prompt, answer = format_sft_example(
            self._fit(text), label, self.label_classes, instruction=self.config.prompt.instruction
        )
        prompt_ids = self.tokenizer.encode(prompt, add_special_tokens=True)
        answer_ids = self.tokenizer.encode(answer, add_special_tokens=False)
        if self.tokenizer.eos_token_id is not None:
            answer_ids = answer_ids + [int(self.tokenizer.eos_token_id)]
        return token_row(prompt_ids, answer_ids, self.config.max_length)


@dataclass
class _Predictions:
    labels: list[int] = field(default_factory=list)  # -1: the answer is not one of the labels
    prompt_tokens: int = 0
    generated_tokens: int = 0
    seconds: float = 0.0


def _predict_labels(texts: list[str], prompts: _LabelPrompts, model: Any, torch: Any) -> _Predictions:
    """Ask the model for the label of each text, always taking its most likely answer."""
    tokenizer, config = prompts.tokenizer, prompts.config
    pad_id = pad_token_id(tokenizer)
    label_to_idx = {lbl: idx for idx, lbl in enumerate(prompts.label_classes)}
    model_device = next(model.parameters()).device
    batch_size = max(1, int(config.eval_batch_size))
    found = _Predictions()
    started = time.perf_counter()
    with torch.no_grad():
        for i in range(0, len(texts), batch_size):
            enc = tokenizer(
                [prompts.question(text) for text in texts[i : i + batch_size]],
                return_tensors="pt",
                padding=True,
                truncation=True,
                max_length=config.max_length,
            )
            found.prompt_tokens += int(enc["attention_mask"].sum().item())
            prompt_width = int(enc["input_ids"].shape[1])
            generated = model.generate(
                **{k: v.to(model_device) for k, v in enc.items()},
                max_new_tokens=int(config.prompt.max_new_tokens),
                do_sample=False,
                pad_token_id=pad_id,
            )
            new_tokens = generated[:, prompt_width:]
            # Exclude pad tokens after early-stopping EOS when measuring decode throughput.
            found.generated_tokens += int((new_tokens != pad_id).sum().item())
            for answer in tokenizer.batch_decode(new_tokens, skip_special_tokens=True):
                parsed = parse_predicted_label(answer, prompts.label_classes)
                found.labels.append(-1 if parsed is None else label_to_idx[parsed])
    found.seconds = max(time.perf_counter() - started, 1e-6)
    return found


def _training_rows(texts: list[str], labels: np.ndarray, prompts: _LabelPrompts) -> list[TokenRow]:
    return [
        prompts.training_row(text, prompts.label_classes[int(label)])
        for text, label in zip(texts, labels.tolist())
    ]


def train_causal_classifier(split: SplitBundle, ctx: TrainingContext) -> dict[str, Any]:
    """Train on the training rows, and predict the test rows and some of the training rows."""
    config, torch = ctx.config, ctx.mods["torch"]
    label_classes = [str(c) for c in split.label_encoder.classes_.tolist()]
    tokenizer, model = load_generative_model(ctx)
    trainable_params, total_params, trainable_pct = _count_trainable_params(model)

    prompts = _LabelPrompts(tokenizer, config, label_classes)
    texts = split.x_train.tolist()
    fit, held_out = validation_rows(
        texts, config, int(ctx.runtime.random_state), split.y_train.tolist(), split.train_dates
    )
    rows = _training_rows(texts, split.y_train, prompts)
    train_rows, val_rows = [rows[i] for i in fit], [rows[i] for i in held_out]
    train_subword_tokens = sum(len(row["input_ids"]) for row in train_rows)
    train_seconds, epoch_history = train_on_rows(
        ctx, model, train_rows, pad_id=pad_token_id(tokenizer), val_rows=val_rows
    )

    # Greedy batched decoding on test set (and sampled train eval for overfitting check)
    model.eval()
    tokenizer.padding_side = "left"
    test = _predict_labels(split.x_test.tolist(), prompts, model, torch)
    train_eval_cap = min(len(split.x_train), max(len(split.x_test), 64))
    train = _predict_labels(split.x_train.tolist()[:train_eval_cap], prompts, model, torch)

    if config.save_adapter:
        ctx.save_adapter(model, tokenizer, ctx.adapter_dir)
    prompt_benchmark, peak_vram = benchmark_trained_model(ctx, model, tokenizer)
    del model
    _release_cuda_memory(torch)

    return {
        "y_train_pred": train.labels,
        "y_train_true_slice": split.y_train[:train_eval_cap].tolist(),
        "y_test_pred": test.labels,
        "epoch_history": epoch_history,
        "train_seconds": round(train_seconds, 4),
        "eval_seconds": round(test.seconds, 4),
        "train_subword_tokens": int(round(train_subword_tokens * trained_epochs(config, epoch_history))),
        "eval_subword_tokens": test.prompt_tokens,
        "decode_subword_tokens": test.generated_tokens,
        "decode_seconds": round(test.seconds, 4),
        "unparsed_predictions": test.labels.count(-1),
        "validation_samples": len(val_rows),
        "trainable_params": trainable_params,
        "total_params": total_params,
        "trainable_pct": trainable_pct,
        "peak_vram_mb": peak_vram,
        "prompt_benchmark": prompt_benchmark,
    }
