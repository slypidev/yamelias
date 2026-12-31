"""The training loop: batches, precision, learning rate, and stopping when the validation rows stop improving."""

from __future__ import annotations

import copy
import math
import time
from collections.abc import Iterator
from contextlib import contextmanager, nullcontext
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from yamelias.core.benchmark import cuda_native_bf16_supported
from yamelias.core.config import DeepLearningConfig
from yamelias.core.errors import ConfigError, StepExecutionError
from yamelias.deep_learning.features import make_batch


@dataclass
class Rows:
    """What the network reads for some rows, and their labels as numbers."""

    features: Any
    y: np.ndarray


@dataclass
class TrainingOutcome:
    history: list[dict[str, float]] = field(default_factory=list)
    best_epoch: int = 0
    stopped_early: bool = False


def resolve_precision(torch: Any, precision: str, device: str) -> str:
    """Return fp32, fp16 or bf16. ``auto`` always finds one, and the others fail when the device lacks them."""
    has = {"fp32"}
    if device == "cuda":
        has |= {"fp16", "bf16"} if cuda_native_bf16_supported(torch) else {"fp16"}
    elif device == "cpu":
        has.add("bf16")  # it works on every processor, but few are faster with it: only when asked
    if precision == "auto":
        return ("bf16" if "bf16" in has else "fp16") if device == "cuda" else "fp32"
    if precision not in has:
        raise ConfigError(
            code="YAM-CFG-013",
            origin="deep_learning.precision",
            cause=f"This device ({device}) cannot train with precision='{precision}'.",
            hint=f"Use precision=auto, or one of: {', '.join(sorted(has))}.",
        )
    return precision


@contextmanager
def seeded(torch: Any, random_state: int, device: str) -> Iterator[None]:
    """Repeat the same random numbers inside, and leave PyTorch as it was."""
    cudnn = torch.backends.cudnn
    before = cudnn.deterministic, cudnn.benchmark
    with torch.random.fork_rng(devices=[torch.cuda.current_device()] if device == "cuda" else []):
        torch.manual_seed(random_state)
        cudnn.deterministic, cudnn.benchmark = True, False
        try:
            yield
        finally:
            cudnn.deterministic, cudnn.benchmark = before


def _autocast(torch: Any, precision: str, device: str) -> Any:
    kinds = {"fp16": torch.float16, "bf16": torch.bfloat16}
    return torch.autocast(device, dtype=kinds[precision]) if precision in kinds else nullcontext()


def predict_scores(
    torch: Any, model: Any, features: Any, *, batch_size: int, device: str, precision: str = "fp32"
) -> Any:
    """Return the scores of every row, on the CPU and in fp32."""
    model.eval()
    found = []
    with torch.no_grad(), _autocast(torch, precision, device):
        for start in range(0, len(features), batch_size):
            rows = np.arange(start, min(start + batch_size, len(features)))
            found.append(model(*make_batch(torch, features, rows, device)).float().cpu())
    return torch.cat(found)


def _batches(order: np.ndarray, size: int, *, no_single: bool) -> list[np.ndarray]:
    """Cut the rows into batches. ``no_single`` adds a last lonely row to the batch before: batch_norm needs two."""
    parts = [order[start : start + size] for start in range(0, len(order), size)]
    if no_single and len(parts) > 1 and len(parts[-1]) == 1:
        parts[-2:] = [np.concatenate(parts[-2:])]
    return parts


def _build_optimizer(torch: Any, model: Any, config: DeepLearningConfig) -> Any:
    options: dict[str, Any] = {"lr": config.learning_rate, "weight_decay": config.weight_decay}
    if config.optimizer == "sgd":
        return torch.optim.SGD(model.parameters(), momentum=config.momentum, **options)
    kind = torch.optim.AdamW if config.optimizer == "adamw" else torch.optim.Adam
    return kind(model.parameters(), **options)


def _build_scheduler(torch: Any, optimizer: Any, config: DeepLearningConfig) -> Any:
    """Return what changes the learning rate after each epoch, or None."""
    schedulers = torch.optim.lr_scheduler
    if config.scheduler == "cosine":
        return schedulers.CosineAnnealingLR(optimizer, T_max=config.epochs)
    if config.scheduler == "linear":
        return schedulers.LambdaLR(optimizer, lambda epoch: max(0.0, 1.0 - epoch / config.epochs))
    if config.scheduler == "reduce_on_plateau":
        mode = "min" if config.early_stopping.monitor == "val_loss" else "max"
        return schedulers.ReduceLROnPlateau(optimizer, mode=mode, factor=0.5, patience=1)
    return None


def _build_losses(torch: Any, config: DeepLearningConfig, y: np.ndarray, labels: int, device: str) -> tuple[Any, Any]:
    """Return the loss for training, and the same one on the CPU for the validation scores."""
    weight = None
    if config.class_weight == "balanced":
        # A label without training rows, possible with a temporal split, counts as if it had one.
        counts = np.maximum(np.bincount(y, minlength=labels), 1)
        weight = torch.tensor(len(y) / (labels * counts), dtype=torch.float32)

    def loss(place: str) -> Any:
        here = None if weight is None else weight.to(place)
        return torch.nn.CrossEntropyLoss(weight=here, label_smoothing=config.label_smoothing)

    return loss(device), loss("cpu")


class _BestWeights:
    """Remember the weights of the best epoch, and say when to stop."""

    def __init__(self, config: DeepLearningConfig) -> None:
        self._rule = config.early_stopping
        self._best: float | None = None
        self._weights: dict[str, Any] | None = None
        self._waited = 0
        self.epoch = 0

    def update(self, model: Any, scores: dict[str, float], epoch: int) -> bool:
        """Return True when the training must stop."""
        lower_is_better = self._rule.monitor == "val_loss"
        value = -scores[self._rule.monitor] if lower_is_better else scores[self._rule.monitor]
        if self._best is None or value > self._best + self._rule.min_delta:
            self._best, self._waited, self.epoch = value, 0, epoch
            self._weights = copy.deepcopy(model.state_dict())
            return False
        self._waited += 1
        return self._waited >= self._rule.patience

    def restore(self, model: Any) -> None:
        if self._weights is not None:
            model.load_state_dict(self._weights)


def _train_epoch(
    torch: Any, model: Any, rows: Rows, config: DeepLearningConfig, optimizer: Any, scaler: Any, loss_fn: Any,
    *, order: np.ndarray, device: str, precision: str,
) -> float:  # fmt: skip
    model.train()
    total = 0.0
    for chosen in _batches(order, config.batch_size, no_single=config.batch_norm):
        target = torch.from_numpy(rows.y[chosen]).to(device)
        optimizer.zero_grad(set_to_none=True)
        with _autocast(torch, precision, device):
            scores = model(*make_batch(torch, rows.features, chosen, device))
        loss = loss_fn(scores.float(), target)
        scaler.scale(loss).backward()
        if config.grad_clip > 0:
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), config.grad_clip)
        scaler.step(optimizer)
        scaler.update()
        total += loss.item() * len(chosen)
    return total / len(order)


def _check_finite(epoch: int, **losses: float) -> None:
    bad = [name for name, value in losses.items() if not math.isfinite(value)]
    if bad:
        raise StepExecutionError(
            code="YAM-RUN-024",
            stage="deep_learning",
            origin="deep_learning.learning_rate",
            cause=f"The training diverged: {' and '.join(bad)} stopped being a number in epoch {epoch}.",
            hint="Lower learning_rate, keep grad_clip above 0, or use precision=fp32.",
        )


def train_model(
    torch: Any, model: Any, train: Rows, val: Rows, config: DeepLearningConfig,
    *, labels: int, random_state: int, device: str, precision: str,
) -> TrainingOutcome:  # fmt: skip
    """Train ``model`` in place. With early stopping, it ends with the weights of its best epoch."""
    from sklearn.metrics import accuracy_score, f1_score

    optimizer = _build_optimizer(torch, model, config)
    scheduler = _build_scheduler(torch, optimizer, config)
    scaler = torch.amp.GradScaler(device, enabled=precision == "fp16")
    train_loss_fn, val_loss_fn = _build_losses(torch, config, train.y, labels, device)
    shuffle = np.random.default_rng(random_state)
    best, outcome = _BestWeights(config), TrainingOutcome()
    for epoch in range(1, config.epochs + 1):
        started = time.perf_counter()
        learning_rate = optimizer.param_groups[0]["lr"]
        train_loss = _train_epoch(
            torch, model, train, config, optimizer, scaler, train_loss_fn,
            order=shuffle.permutation(len(train.y)), device=device, precision=precision,
        )  # fmt: skip
        scores = predict_scores(
            torch, model, val.features, batch_size=config.batch_size, device=device, precision=precision
        )
        val_loss = val_loss_fn(scores, torch.from_numpy(val.y)).item()
        _check_finite(epoch, train_loss=train_loss, val_loss=val_loss)
        guesses = scores.argmax(dim=1).numpy()
        entry = {
            "epoch": epoch,
            "train_loss": round(train_loss, 6),
            "val_loss": round(val_loss, 6),
            "val_f1_macro": round(float(f1_score(val.y, guesses, average="macro", zero_division=0)), 6),
            "val_accuracy": round(float(accuracy_score(val.y, guesses)), 6),
            "learning_rate": learning_rate,
            "seconds": round(time.perf_counter() - started, 4),
        }
        outcome.history.append(entry)
        outcome.best_epoch = epoch
        if config.scheduler == "reduce_on_plateau":
            scheduler.step(entry[config.early_stopping.monitor])
        elif scheduler is not None:
            scheduler.step()
        if config.early_stopping.enabled and best.update(model, entry, epoch):
            outcome.stopped_early = True
            break
    if config.early_stopping.enabled:
        best.restore(model)
        outcome.best_epoch = best.epoch
    return outcome
