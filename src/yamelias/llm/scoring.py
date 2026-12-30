"""Turn the predicted labels of a fine-tuned model into scores, failures and files."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)

from yamelias.core.config import LLMConfig
from yamelias.core.splitting import SplitBundle
from yamelias.llm.benchmark import PromptBenchmarkSummary
from yamelias.llm.common import (
    LLMRunResult,
    benchmark_metrics,
    model_size_metrics,
    save_run,
    tokens_per_second,
)


def _score_predictions(split: SplitBundle, raw_out: dict[str, Any], y_test_pred: list[int]) -> dict[str, float]:
    options = {"labels": list(range(len(split.label_encoder.classes_))), "average": "macro", "zero_division": 0}
    y_test = split.y_test.tolist()
    y_train = [int(v) for v in raw_out.get("y_train_true_slice", split.y_train.tolist())]
    y_train_pred = [int(v) for v in raw_out["y_train_pred"]]
    train_f1 = round(float(f1_score(y_train, y_train_pred, **options)), 6)
    test_f1 = round(float(f1_score(y_test, y_test_pred, **options)), 6)
    return {
        "train_f1_macro": train_f1,
        "test_accuracy": round(float(accuracy_score(y_test, y_test_pred)), 6),
        "test_precision_macro": round(float(precision_score(y_test, y_test_pred, **options)), 6),
        "test_recall_macro": round(float(recall_score(y_test, y_test_pred, **options)), 6),
        "test_f1_macro": test_f1,
        "f1_gap": round(test_f1 - train_f1, 6),
    }


def _list_failures(split: SplitBundle, y_pred: list[int], label_classes: list[str], mode: str) -> pd.DataFrame:
    return pd.DataFrame(
        [
            {
                "model": f"llm_{mode}",
                "true_label": label_classes[truth],
                "predicted_label": label_classes[pred] if 0 <= pred < len(label_classes) else "__unparsed__",
                "text": text,
            }
            for text, truth, pred in zip(split.x_test.tolist(), split.y_test.tolist(), y_pred)
            if truth != pred
        ]
    )


def _speed_metrics(raw_out: dict[str, Any], test_rows: int) -> dict[str, Any]:
    train_s = max(float(raw_out.get("train_seconds", 0.0)), 1e-6)
    eval_s = max(float(raw_out.get("eval_seconds", 0.0)), 1e-6)
    decode_s = float(raw_out.get("decode_seconds", 0.0) or 0.0)
    train_toks = int(raw_out.get("train_subword_tokens", 0))
    eval_toks = int(raw_out.get("eval_subword_tokens", 0))
    decode_toks = int(raw_out.get("decode_subword_tokens", 0))
    return {
        "train_seconds": round(train_s, 4),
        "eval_seconds": round(eval_s, 4),
        "predict_ms_per_doc": round((eval_s / max(1, test_rows)) * 1000.0, 4),
        "train_subword_tokens": train_toks,
        "train_subword_tokens_per_sec": tokens_per_second(train_toks, train_s),
        "eval_subword_tokens": eval_toks,
        "eval_subword_tokens_per_sec": tokens_per_second(eval_toks, eval_s),
        "decode_subword_tokens": decode_toks,
        "decode_tokens_per_sec": tokens_per_second(decode_toks, max(decode_s, 1e-6)) if decode_s > 0 else None,
    }


def summarize_classification(
    raw_out: dict[str, Any],
    config: LLMConfig,
    prompt_benchmark: PromptBenchmarkSummary | None,
    *,
    device: str,
    split: SplitBundle,
    out_path: Path,
    adapter_dir: Path,
    shared_split_details: dict[str, Any] | None = None,
) -> LLMRunResult:
    """Turn what the backend returned into metrics and files."""
    label_classes = [str(c) for c in split.label_encoder.classes_.tolist()]
    y_test_pred = [int(v) for v in raw_out["y_test_pred"]]
    metrics: dict[str, Any] = {
        "task": "classification",
        "mode": config.mode,
        "base_model": config.base_model,
        "lora_enabled": bool(config.lora.enabled),
        "device_used": device,
        "train_samples": len(split.x_train),
        "test_samples": len(split.x_test),
        **_score_predictions(split, raw_out, y_test_pred),
        "unparsed_predictions": int(raw_out.get("unparsed_predictions", 0)),
        **_speed_metrics(raw_out, len(split.y_test)),
        **model_size_metrics(raw_out),
        **benchmark_metrics(prompt_benchmark),
    }
    details: dict[str, Any] = {
        "label_classes": label_classes,
        "prompt": config.prompt.model_dump(mode="json"),
        "split": (
            shared_split_details["split"]
            if shared_split_details and "split" in shared_split_details
            else config.split.model_dump(mode="json")
        ),
    }
    if shared_split_details is not None:
        details["shared_split"] = shared_split_details
    result = save_run(out_path, adapter_dir, config, metrics, raw_out, prompt_benchmark, details=details)
    matrix = confusion_matrix(split.y_test.tolist(), y_test_pred, labels=list(range(len(label_classes))))
    result.confusion_matrix = [[int(v) for v in row] for row in matrix.tolist()]
    result.label_classes = label_classes
    result.failures_df = _list_failures(split, y_test_pred, label_classes, config.mode)
    result.dropped_classes = split.dropped_classes
    return result
