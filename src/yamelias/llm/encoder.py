"""Fine-tune a model that classifies texts, such as DistilBERT."""

from __future__ import annotations

import time
from typing import Any

import numpy as np

from yamelias.core.benchmark import peak_cuda_vram_mb
from yamelias.core.splitting import SplitBundle
from yamelias.llm.common import (
    TrainingContext,
    _count_trainable_params,
    _release_cuda_memory,
    apply_update,
    train_model,
    trained_epochs,
    validation_rows,
)


def _load_encoder(ctx: TrainingContext, label_classes: list[str]) -> tuple[Any, Any]:
    """Load the tokenizer and the model, with one output for each label."""
    config, transformers = ctx.config, ctx.mods["transformers"]
    # Seed before loading: Trainer seeds too late for the new LoRA / classification head weights.
    transformers.set_seed(int(ctx.runtime.random_state))
    tokenizer = transformers.AutoTokenizer.from_pretrained(config.base_model, token=ctx.hf_token)
    if tokenizer.pad_token is None and tokenizer.eos_token is not None:
        tokenizer.pad_token = tokenizer.eos_token

    model = transformers.AutoModelForSequenceClassification.from_pretrained(
        config.base_model,
        num_labels=len(label_classes),
        id2label=dict(enumerate(label_classes)),
        label2id={lbl: i for i, lbl in enumerate(label_classes)},
        token=ctx.hf_token,
    )
    if getattr(model.config, "pad_token_id", None) is None and tokenizer.pad_token_id is not None:
        model.config.pad_token_id = tokenizer.pad_token_id
    return tokenizer, apply_update(ctx, model, task_type_name="SEQ_CLS")


def _encoded_dataset(torch: Any, enc: dict[str, Any], labels: np.ndarray) -> Any:
    class _EncodedDataset(torch.utils.data.Dataset):
        def __init__(self) -> None:
            self._labels = labels.tolist()

        def __len__(self) -> int:
            return len(self._labels)

        def __getitem__(self, idx: int) -> dict[str, Any]:
            item = {k: torch.tensor(v[idx]) for k, v in enc.items()}
            item["labels"] = torch.tensor(int(self._labels[idx]), dtype=torch.long)
            return item

    return _EncodedDataset()


def _predict_labels(trainer: Any, dataset: Any) -> list[int]:
    logits = trainer.predict(dataset).predictions
    if isinstance(logits, tuple):
        logits = logits[0]
    return np.argmax(logits, axis=-1).tolist()


def train_encoder(split: SplitBundle, ctx: TrainingContext) -> dict[str, Any]:
    """Train on the training rows, and predict the label of every row."""
    config, torch = ctx.config, ctx.mods["torch"]
    tokenizer, model = _load_encoder(ctx, [str(c) for c in split.label_encoder.classes_.tolist()])
    trainable_params, total_params, trainable_pct = _count_trainable_params(model)

    train_enc, test_enc = (
        tokenizer(texts.tolist(), truncation=True, padding=True, max_length=config.max_length)
        for texts in (split.x_train, split.x_test)
    )
    fit_rows, val_rows = validation_rows(
        split.x_train.tolist(), config, int(ctx.runtime.random_state), split.y_train.tolist(), split.train_dates
    )
    train_subword_tokens = int(sum(sum(train_enc["attention_mask"][row]) for row in fit_rows))
    test_subword_tokens = int(sum(sum(mask) for mask in test_enc["attention_mask"]))
    train_ds = _encoded_dataset(torch, train_enc, split.y_train)
    test_ds = _encoded_dataset(torch, test_enc, split.y_test)

    def _predict(trainer: Any) -> tuple[list[int], list[int], float]:
        y_train_pred = _predict_labels(trainer, train_ds)
        started = time.perf_counter()
        y_test_pred = _predict_labels(trainer, test_ds)
        return y_train_pred, y_test_pred, max(time.perf_counter() - started, 1e-6)

    train_seconds, epoch_history, (y_train_pred, y_test_pred, eval_seconds) = train_model(
        ctx,
        model,
        torch.utils.data.Subset(train_ds, fit_rows) if val_rows else train_ds,
        after=_predict,
        eval_dataset=torch.utils.data.Subset(train_ds, val_rows) if val_rows else None,
        include_eval_batch_size=True,
        processing_class=tokenizer,
    )

    if config.save_adapter:
        ctx.save_adapter(model, tokenizer, ctx.adapter_dir)

    peak_vram = peak_cuda_vram_mb() if ctx.device == "cuda" else None
    del model
    _release_cuda_memory(torch)

    return {
        "y_train_pred": y_train_pred,
        "y_test_pred": y_test_pred,
        "epoch_history": epoch_history,
        "train_seconds": round(train_seconds, 4),
        "eval_seconds": round(eval_seconds, 4),
        "train_subword_tokens": int(round(train_subword_tokens * trained_epochs(config, epoch_history))),
        "eval_subword_tokens": test_subword_tokens,
        "decode_subword_tokens": 0,
        "decode_seconds": 0.0,
        "unparsed_predictions": 0,
        "validation_samples": len(val_rows),
        "trainable_params": trainable_params,
        "total_params": total_params,
        "trainable_pct": trainable_pct,
        "peak_vram_mb": peak_vram,
    }
