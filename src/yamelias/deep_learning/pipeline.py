"""Plan, train and score a neural text classifier."""

from __future__ import annotations

import json
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score
from sklearn.model_selection import train_test_split

from yamelias.core.benchmark import detect_hardware, resolve_backend_device
from yamelias.core.config import DeepLearningConfig, RuntimeConfig
from yamelias.core.errors import DataError
from yamelias.core.manifest import sha256_file
from yamelias.core.splitting import SplitBundle, split_corpus
from yamelias.deep_learning.checkpoint import (
    CHECKPOINT_FILES,
    TextClassifier,
    remove_checkpoint,
    save_checkpoint,
)
from yamelias.deep_learning.features import check_sentence_model, fit_encoder
from yamelias.deep_learning.models import build_model, require_torch
from yamelias.deep_learning.training import (
    Rows,
    predict_scores,
    resolve_precision,
    seeded,
    train_model,
)

CHECKPOINT_DIR = "checkpoint"
METRICS_FILE = "dl_metrics.csv"
META_FILE = "dl_meta.json"
HARDWARE_STATS = ("device_used", "precision_used", "peak_vram_mb", "total_params", "trainable_params")


@dataclass(frozen=True)
class DeepLearningPlan:
    """What a run will do, found out without training."""

    device: str
    split: SplitBundle
    fit_rows: np.ndarray  # positions in split.x_train
    val_rows: np.ndarray


@dataclass
class DeepLearningRunResult:
    metrics: dict[str, Any]
    epoch_history: list[dict[str, Any]] = field(default_factory=list)
    confusion_matrix: list[list[int]] = field(default_factory=list)
    label_classes: list[str] = field(default_factory=list)
    per_class: list[dict[str, Any]] = field(default_factory=list)
    failures_df: pd.DataFrame = field(default_factory=pd.DataFrame)
    artifacts: dict[str, dict[str, str]] = field(default_factory=dict)
    checkpoint_dir: Path | None = None
    dropped_classes: dict[str, int] = field(default_factory=dict)
    hardware_stats: dict[str, Any] = field(default_factory=dict)


def plan_deep_learning(
    df: pd.DataFrame,
    config: DeepLearningConfig,
    runtime: RuntimeConfig,
    *,
    precomputed_split: SplitBundle | None = None,
) -> DeepLearningPlan:
    """Choose the device and split the data, or explain why the network cannot be trained. Trains nothing."""
    split = precomputed_split if precomputed_split is not None else split_corpus(df, config, runtime.random_state)
    fit_rows, val_rows = _split_validation(split, config.val_size, runtime.random_state)
    device = _resolve_device(runtime)
    _check_libraries(config, device)
    return DeepLearningPlan(device, split, fit_rows, val_rows)


def _resolve_device(runtime: RuntimeConfig) -> str:
    hardware = detect_hardware(runtime.device, probe_gpu=runtime.device != "cpu")
    device = resolve_backend_device(runtime.device, backend="torch", hardware=hardware)
    return "mps" if device == "cpu" and runtime.device == "auto" and _has_apple_gpu() else device


def _has_apple_gpu() -> bool:
    try:
        import torch
    except ImportError:
        return False
    return torch.backends.mps.is_available()


def _check_libraries(config: DeepLearningConfig, device: str) -> None:
    resolve_precision(require_torch(), config.precision, device)
    if config.representation == "sentence_transformer":
        check_sentence_model(config.sentence_model)


def _split_validation(split: SplitBundle, val_size: float, random_state: int) -> tuple[np.ndarray, np.ndarray]:
    """Take the validation rows out of the training rows: the test rows are never seen.

    With a temporal split they are the most recent ones. Otherwise each label keeps its share, and labels
    with a single row stay in training.
    """
    y = np.asarray(split.y_train)
    rows = np.arange(len(y))
    wanted = max(1, round(len(y) * val_size))
    if split.train_dates is not None:
        order = np.argsort(split.train_dates.to_numpy(), kind="stable")
        wanted = min(wanted, len(rows) - 1)
        fit_rows, val_rows = np.sort(order[:-wanted]), np.sort(order[-wanted:])
    else:
        counts = np.bincount(y)
        shared = rows[counts[y] > 1]
        labels = len(np.unique(y[shared]))
        if not labels:
            raise _too_few_rows("Every label has a single training row, so none is left for validation.")
        wanted = min(max(wanted, labels), len(shared) - labels)
        _, val_rows = train_test_split(shared, test_size=wanted, random_state=random_state, stratify=y[shared])
        val_rows = np.sort(val_rows)
        fit_rows = np.setdiff1d(rows, val_rows)
    if len(np.unique(y[fit_rows])) < 2:
        raise _too_few_rows("The rows left for training have a single label.")
    return fit_rows, val_rows


def _too_few_rows(cause: str) -> DataError:
    return DataError(
        code="YAM-DAT-005",
        origin="deep_learning.val_size",
        cause=cause,
        hint="Add more rows of each label, raise min_class_samples, or lower val_size.",
    )


def _run_torch_backend(
    plan: DeepLearningPlan, config: DeepLearningConfig, runtime: RuntimeConfig, *, checkpoint_dir: Path
) -> dict[str, Any]:
    """Train and predict. It is the only function of a run that uses PyTorch, so a test can replace it."""
    torch = require_torch()
    device, seed = plan.device, runtime.random_state
    precision = resolve_precision(torch, config.precision, device)
    if device == "cuda":
        torch.cuda.reset_peak_memory_stats()
    texts, y = plan.split.x_train.tolist(), np.asarray(plan.split.y_train, dtype=np.int64)
    labels = [str(label) for label in plan.split.label_encoder.classes_]
    with seeded(torch, seed, device):
        started = time.perf_counter()
        fit_texts = [texts[row] for row in plan.fit_rows]
        encoder = fit_encoder(config, fit_texts, random_state=seed, device=device)
        train = Rows(encoder.transform(fit_texts), y[plan.fit_rows])
        val = Rows(encoder.transform([texts[row] for row in plan.val_rows]), y[plan.val_rows])
        encoded = time.perf_counter()
        model = build_model(torch, config, input_size=encoder.size, labels=len(labels)).to(device)
        outcome = train_model(
            torch, model, train, val, config, labels=len(labels), random_state=seed, device=device, precision=precision
        )
        fitted = time.perf_counter()
    classifier = TextClassifier(model.eval(), encoder, config, labels, device)
    test_scores = classifier.predict_proba(plan.split.x_test.tolist())
    predicted = time.perf_counter()
    train_scores = predict_scores(torch, model, train.features, batch_size=config.batch_size, device=device)
    remove_checkpoint(checkpoint_dir)
    if config.save_checkpoint:
        save_checkpoint(checkpoint_dir, classifier, input_size=encoder.size)
    return {
        "test_proba": test_scores,
        "train_pred": train_scores.argmax(dim=1).numpy(),
        "epoch_history": outcome.history,
        "best_epoch": outcome.best_epoch,
        "stopped_early": outcome.stopped_early,
        "encode_seconds": encoded - started,
        "fit_seconds": fitted - encoded,
        "predict_seconds": predicted - fitted,
        "input_size": encoder.size,
        "total_params": sum(p.numel() for p in model.parameters()),
        "trainable_params": sum(p.numel() for p in model.parameters() if p.requires_grad),
        "precision_used": precision,
        "peak_vram_mb": round(torch.cuda.max_memory_allocated() / 1024**2, 2) if device == "cuda" else None,
    }


def run_deep_learning(
    df: pd.DataFrame,
    config: DeepLearningConfig,
    runtime: RuntimeConfig,
    *,
    output_dir: str | Path,
    precomputed_split: SplitBundle | None = None,
    shared_split_details: dict[str, Any] | None = None,
) -> DeepLearningRunResult:
    """Train one network, score it on the test rows, and write its checkpoint and metrics."""
    folder = Path(output_dir)
    plan = plan_deep_learning(df, config, runtime, precomputed_split=precomputed_split)
    folder.mkdir(parents=True, exist_ok=True)
    checkpoint_dir = folder / CHECKPOINT_DIR
    raw = _run_torch_backend(plan, config, runtime, checkpoint_dir=checkpoint_dir)

    labels = [str(label) for label in plan.split.label_encoder.classes_]
    proba = np.asarray(raw["test_proba"])
    y_pred = proba.argmax(axis=1)
    result = DeepLearningRunResult(
        metrics=_summarize(raw, plan, config, y_pred),
        epoch_history=list(raw["epoch_history"]),
        confusion_matrix=confusion_matrix(plan.split.y_test, y_pred, labels=range(len(labels))).tolist(),
        label_classes=labels,
        per_class=_score_each_label(plan.split.y_test, y_pred, labels),
        failures_df=_list_failures(plan.split, proba, labels),
        checkpoint_dir=checkpoint_dir if (checkpoint_dir / CHECKPOINT_FILES[0]).is_file() else None,
        dropped_classes=plan.split.dropped_classes,
    )
    result.hardware_stats = {name: result.metrics[name] for name in HARDWARE_STATS}
    _save_results(folder, result, config, shared_split_details)
    return result


def _summarize(
    raw: dict[str, Any], plan: DeepLearningPlan, config: DeepLearningConfig, y_pred: np.ndarray
) -> dict[str, Any]:
    y_test, test_rows = plan.split.y_test, len(plan.split.y_test)
    every_label = {"labels": range(len(plan.split.label_encoder.classes_)), "zero_division": 0}

    def f1(truth: Any, guess: Any, average: str = "macro") -> float:
        return round(float(f1_score(truth, guess, average=average, **every_label)), 6)

    train_f1, test_f1 = f1(plan.split.y_train[plan.fit_rows], raw["train_pred"]), f1(y_test, y_pred)
    best = next((entry for entry in raw["epoch_history"] if entry["epoch"] == raw["best_epoch"]), {})
    predict_seconds = max(float(raw["predict_seconds"]), 1e-6)
    return {
        "architecture": config.architecture,
        "representation": config.representation,
        "device_used": plan.device,
        "precision_used": raw["precision_used"],
        "train_samples": len(plan.fit_rows),
        "val_samples": len(plan.val_rows),
        "test_samples": test_rows,
        "train_f1_macro": train_f1,
        "val_f1_macro": best.get("val_f1_macro"),
        "val_loss": best.get("val_loss"),
        "test_f1_macro": test_f1,
        "test_f1_weighted": f1(y_test, y_pred, "weighted"),
        "test_accuracy": round(float(accuracy_score(y_test, y_pred)), 6),
        "f1_gap": round(test_f1 - train_f1, 6),
        "epochs_run": len(raw["epoch_history"]),
        "best_epoch": raw["best_epoch"],
        "stopped_early": raw["stopped_early"],
        "encode_seconds": round(float(raw["encode_seconds"]), 4),
        "fit_seconds": round(float(raw["fit_seconds"]), 4),
        "predict_seconds": round(predict_seconds, 6),
        "predict_ms_per_doc": round(predict_seconds / max(1, test_rows) * 1000, 4),
        "input_size": raw["input_size"],
        "total_params": raw["total_params"],
        "trainable_params": raw["trainable_params"],
        "peak_vram_mb": raw["peak_vram_mb"],
    }


def _score_each_label(y_true: np.ndarray, y_pred: np.ndarray, labels: list[str]) -> list[dict[str, Any]]:
    # Keyed by number: a label may be called "accuracy", as one of the totals of scikit-learn.
    names = [str(number) for number in range(len(labels))]
    scores = classification_report(
        y_true, y_pred, labels=range(len(labels)), target_names=names, output_dict=True, zero_division=0
    )
    return [
        {
            "label": label,
            "precision": round(float(scores[name]["precision"]), 6),
            "recall": round(float(scores[name]["recall"]), 6),
            "f1": round(float(scores[name]["f1-score"]), 6),
            "test_rows": int(scores[name]["support"]),
        }
        for name, label in zip(names, labels)
    ]


def _list_failures(split: SplitBundle, proba: np.ndarray, labels: list[str]) -> pd.DataFrame:
    """List the wrong answers, starting with those the network was most sure of."""
    y_pred = proba.argmax(axis=1)
    rows = [
        {
            "true_label": labels[truth],
            "predicted_label": labels[guess],
            "confidence": round(float(proba[row, guess]), 4),
            "text": text,
        }
        for row, (text, truth, guess) in enumerate(zip(split.x_test.tolist(), split.y_test, y_pred))
        if truth != guess
    ]
    failures = pd.DataFrame(rows, columns=["true_label", "predicted_label", "confidence", "text"])
    return failures.sort_values("confidence", ascending=False, kind="stable").reset_index(drop=True)


def _save_results(
    folder: Path, result: DeepLearningRunResult, config: DeepLearningConfig, shared_split: dict[str, Any] | None
) -> None:
    """Write the metrics and the details of the run, which hold no texts, and list its files."""
    pd.DataFrame([result.metrics]).to_csv(folder / METRICS_FILE, index=False, encoding="utf-8")
    meta = {
        "label_classes": result.label_classes,
        "settings": config.model_dump(mode="json"),
        "metrics": result.metrics,
        "epoch_history": result.epoch_history,
        "per_class": result.per_class,
        "confusion_matrix": result.confusion_matrix,
        "dropped_classes": result.dropped_classes,
        **({"shared_split": shared_split} if shared_split else {}),
    }
    (folder / META_FILE).write_text(json.dumps(meta, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    files = {"metrics": folder / METRICS_FILE, "meta": folder / META_FILE}
    if result.checkpoint_dir is not None:
        saved = (result.checkpoint_dir / name for name in CHECKPOINT_FILES)
        files |= {f"checkpoint_{path.stem}": path for path in saved if path.is_file()}
    result.artifacts = {name: {"path": str(path), "sha256": sha256_file(path)} for name, path in files.items()}
