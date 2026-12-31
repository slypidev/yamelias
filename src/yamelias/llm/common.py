"""What every kind of LLM fine-tuning shares: libraries, training, saved files and measurements."""

from __future__ import annotations

import gc
import inspect
import json
import math
import os
import random
import shutil
import sys
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from importlib.util import find_spec
from pathlib import Path
from typing import Any

import pandas as pd

from yamelias.core.benchmark import cuda_native_bf16_supported
from yamelias.core.config import LLMConfig, LLMUpdateConfig, RuntimeConfig
from yamelias.core.errors import DataError, StepExecutionError
from yamelias.core.hf import disable_hub_kernels_by_default
from yamelias.core.manifest import sha256_file
from yamelias.core.words import normalized_text_hash
from yamelias.llm.benchmark import (
    BenchmarkGenerateFn,
    PromptBenchmarkSummary,
    VariantName,
    run_prompt_benchmark,
)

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


@dataclass(frozen=True)
class TrainingContext:
    """What a backend needs besides its rows."""

    mods: dict[str, Any]  # the optional libraries, already imported
    config: LLMConfig
    runtime: RuntimeConfig
    device: str
    adapter_dir: Path
    hf_token: str | None = field(repr=False)
    save_adapter: Callable[[Any, Any, Path], None]
    # Answers to the prompt benchmark from before the training, for updates that replace the original weights.
    base_answers: dict[str, dict[str, Any]] = field(default_factory=dict)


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


def _switch_args(config: LLMConfig, params: Any) -> dict[str, Any]:
    """Translate the training switches. The ones not used are left to the library, as before they existed."""
    kwargs: dict[str, Any] = {}
    if config.optimizer != "adamw_torch":
        kwargs["optim"] = config.optimizer
    if config.lr_scheduler != "linear":
        kwargs["lr_scheduler_type"] = config.lr_scheduler
    if config.neftune_noise_alpha is not None:
        kwargs["neftune_noise_alpha"] = float(config.neftune_noise_alpha)
    if config.label_smoothing > 0:
        kwargs["label_smoothing_factor"] = float(config.label_smoothing)
    if config.gradient_checkpointing:
        kwargs |= {"gradient_checkpointing": True, "gradient_checkpointing_kwargs": {"use_reentrant": False}}
    if config.use_liger_kernel:
        kwargs["use_liger_kernel"] = True
    if config.torch_compile:
        kwargs["torch_compile"] = True
    if config.early_stopping.enabled:
        # transformers 4.46 already has the new name; the old one is for copies that only know that.
        name = "evaluation_strategy" if "evaluation_strategy" in params and "eval_strategy" not in params else "eval_strategy"
        kwargs |= {
            name: "epoch",
            "save_strategy": "epoch",
            "save_total_limit": 1,  # besides the best one
            "save_only_model": True,
            "load_best_model_at_end": True,
            "metric_for_best_model": "eval_loss",
            "greater_is_better": False,
            "label_names": ["labels"],  # with an adapter, the library cannot find it out
        }
    return kwargs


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

    kwargs |= _switch_args(config, params)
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


def check_switch_libraries(config: LLMConfig, device: str) -> None:
    """Explain which optional library or hardware a training switch lacks."""
    needs = {
        "bitsandbytes": ("optimizer", config.optimizer in ("adamw_bnb_8bit", "paged_adamw_8bit"), "optimizer=adamw_torch"),
        "liger_kernel": ("use_liger_kernel", config.use_liger_kernel, "use_liger_kernel=false"),
        "triton": ("torch_compile", config.torch_compile and device == "cuda", "torch_compile=false"),
    }
    for library, (option, used, instead) in needs.items():
        if used and find_spec(library) is None:
            package = library.replace("_", "-")
            raise StepExecutionError(
                code="YAM-RUN-007",
                stage="llm",
                origin=f"llm.{option}",
                cause=f"{option}={getattr(config, option)} needs the library {package}, which is not installed.",
                hint=f"Install it with: pip install {package}, or use {instead}.",
            )
    if config.use_liger_kernel and device != "cuda":
        raise StepExecutionError(
            code="YAM-RUN-010",
            stage="llm",
            origin="llm.use_liger_kernel",
            cause="use_liger_kernel=true requires a CUDA-enabled GPU.",
            hint="Run on a GPU, or use use_liger_kernel=false.",
        )
    compiler = os.environ.get("CXX") or {"win32": "cl", "darwin": "clang++"}.get(sys.platform, "g++")
    if config.torch_compile and device != "cuda" and shutil.which(compiler) is None:
        raise StepExecutionError(
            code="YAM-RUN-007",
            stage="llm",
            origin="llm.torch_compile",
            cause=f"torch_compile=true needs a C++ compiler on this device, and '{compiler}' was not found.",
            hint="Install one, or use torch_compile=false.",
        )


def _newest_rows(
    texts: Sequence[str], dates: Sequence[Any], val_size: float, labels: Sequence[Any] | None
) -> tuple[list[int], list[int]]:
    """Hold out the newest rows: the cut is the valid one between two dates that is closest to ``val_size``."""
    order = sorted(range(len(texts)), key=lambda row: dates[row])
    names = [normalized_text_hash(None, texts[row]) for row in order]
    last = {name: position for position, name in enumerate(names)}
    needed = 2 if labels is not None else 1
    cuts: list[int] = []
    seen: set[str] = set()
    reach = -1  # the last position of the texts seen so far: a cut before it would leave one on both sides
    for position, row in enumerate(order):
        if position and dates[order[position - 1]] < dates[row] and reach < position and len(seen) >= needed:
            cuts.append(position)
        reach = max(reach, last[names[position]])
        seen.add(str(labels[row]) if labels is not None else "")
    if not cuts:
        raise DataError(
            code="YAM-DAT-005",
            origin="llm.early_stopping",
            cause=f"No date divides the {len(texts)} training row(s) into older ones with at least 2 labels, and newer ones "
            "to validate with that repeat none of their texts.",
            hint="Use rows from more dates, change llm.split.cutoff_date, or set llm.early_stopping.enabled=false.",
        )
    wanted = len(order) - max(1, round(len(order) * val_size))
    cut = min(cuts, key=lambda position: (abs(position - wanted), -position))
    return sorted(order[:cut]), sorted(order[cut:])


def validation_rows(
    texts: Sequence[str],
    config: LLMConfig,
    seed: int,
    labels: Sequence[Any] | None = None,
    train_dates: pd.Series | None = None,
) -> tuple[list[int], list[int]]:
    """Split the positions of the training rows: the ones to learn from, and the ones that decide when to stop.

    Equal texts stay on the same side. With ``train_dates``, from a temporal split, the newest rows are held out,
    and at least two labels keep rows to learn from. Otherwise they are chosen at random, and every label does.
    """
    if not config.early_stopping.enabled:
        return list(range(len(texts))), []
    if train_dates is not None:
        return _newest_rows(texts, train_dates.tolist(), config.early_stopping.val_size, labels)
    groups: dict[str, list[int]] = {}
    for row, text in enumerate(texts):
        groups.setdefault(normalized_text_hash(None, text), []).append(row)
    by_label: dict[str, list[list[int]]] = {}
    for rows in groups.values():
        by_label.setdefault(str(labels[rows[0]]) if labels is not None else "", []).append(rows)
    rng, chosen = random.Random(seed), []
    for _label, same in sorted(by_label.items()):
        rng.shuffle(same)
        chosen += same[: min(round(len(same) * config.early_stopping.val_size), len(same) - 1)]
    if not chosen:
        biggest = max(by_label.values(), key=len, default=[])
        if len(biggest) < 2:
            raise DataError(
                code="YAM-DAT-006",
                origin="llm.early_stopping",
                cause=f"Early stopping needs rows to validate with, and {len(texts)} training row(s) are too few to spare any.",
                hint="Use more rows, or set llm.early_stopping.enabled=false.",
            )
        chosen = biggest[:1]
    held_out = {row for rows in chosen for row in rows}
    return [row for row in range(len(texts)) if row not in held_out], sorted(held_out)


def trained_epochs(config: LLMConfig, history: list[dict[str, Any]]) -> float:
    """Return the epochs that really ran: early stopping can leave some out."""
    if not config.early_stopping.enabled:
        return float(config.epochs)
    return max((float(row["epoch"]) for row in history), default=float(config.epochs))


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


def _lora_variant_options(config: LLMConfig) -> dict[str, Any]:
    options: dict[str, dict[str, Any]] = {
        "standard": {},
        "dora": {"use_dora": True},
        "rslora": {"use_rslora": True},
        "pissa": {"init_lora_weights": "pissa"},
    }
    return options[config.lora_variant]


def oft_config_class(peft_mod: Any) -> Any:
    """Return the OFT settings class of PEFT, or explain that the installed version is too old."""
    found = getattr(peft_mod, "OFTConfig", None)
    if found is None or "oft_block_size" not in inspect.signature(found).parameters:
        raise StepExecutionError(
            code="YAM-RUN-007",
            stage="llm",
            origin="llm.update.method",
            cause=f"update.method='oft' needs a newer peft than {getattr(peft_mod, '__version__', 'the installed one')}.",
            hint="Install it with: pip install -U 'peft>=0.18', or use llm.update.method=lora.",
        )
    return found


def _adapter_builder(config: LLMConfig, peft_mod: Any, task_type: Any) -> tuple[Callable[[Any], Any], list[str]]:
    """Return what makes the adapter settings for some target layers, and the layers that the user chose."""
    if config.update_method == "oft":
        update, oft_class = config.update, oft_config_class(peft_mod)
        assert update is not None  # only llm.update can ask for OFT
        # PEFT works out one from the other, and wants a 0 in the one to work out.
        size = {"r": update.oft_r, "oft_block_size": 0} if update.oft_r else {"r": 0, "oft_block_size": update.oft_block_size or 32}
        limit = {"coft": True, "eps": update.oft_eps} if update.oft_eps is not None else {}
        return (
            lambda targets: oft_class(task_type=task_type, target_modules=targets, bias="none", **size, **limit),
            update.target_modules,
        )
    variant = _lora_variant_options(config)
    return (
        lambda targets: peft_mod.LoraConfig(
            task_type=task_type,
            r=config.lora.r,
            lora_alpha=config.lora.alpha,
            lora_dropout=config.lora.dropout,
            target_modules=targets,
            bias="none",
            **variant,
        ),
        config.lora.target_modules,
    )


def _apply_adapter(model: Any, config: LLMConfig, *, peft_mod: Any, task_type_name: str) -> Any:
    """Add a new LoRA or OFT adapter. Only its weights, and the classification head, are trained."""
    build, chosen = _adapter_builder(config, peft_mod, getattr(peft_mod.TaskType, task_type_name))
    try:
        return peft_mod.get_peft_model(model, build(list(chosen) if chosen else "all-linear"))
    except ValueError:
        if chosen:
            raise
        # Fallback for older PEFT / DistilBERT where "all-linear" may not match attention names.
        for fallback_targets in (["q_lin", "v_lin"], ["query", "value"], ["q_proj", "v_proj"]):
            try:
                return peft_mod.get_peft_model(model, build(fallback_targets))
            except ValueError:
                continue
        raise


def check_pissa_rank(model: Any, config: LLMConfig, mods: dict[str, Any]) -> None:
    """Refuse a PiSSA rank above the smaller side of a layer: PEFT would cut it, and could not save the result.

    Only names and shapes are read, so the model can be an empty one, on the ``meta`` device.
    """
    if config.lora_variant != "pissa":
        return
    chosen, encoder = config.lora.target_modules, config.mode == "encoder_classification"
    output = None if chosen else model.get_output_embeddings()
    smallest: tuple[int, str, str] | None = None
    for name, layer in model.named_modules():
        if not isinstance(layer, (mods["torch"].nn.Linear, mods["transformers"].pytorch_utils.Conv1D)):
            continue
        # As PEFT does: the head of a classifier is trained whole, and "all-linear" leaves out the output layer.
        if layer is output or (encoder and {"classifier", "score", "pre_classifier"} & set(name.split("."))):
            continue
        if chosen and not any(name == wanted or name.endswith(f".{wanted}") for wanted in chosen):
            continue
        limit = min(layer.weight.shape)
        if smallest is None or limit < smallest[0]:
            smallest = limit, name, " x ".join(str(side) for side in layer.weight.shape)
    if smallest is not None and config.lora.r > smallest[0]:
        limit, name, shape = smallest
        raise StepExecutionError(
            code="YAM-RUN-025",
            stage="llm",
            origin="llm.lora.r",
            cause=f"lora_variant='pissa' cannot use lora.r={config.lora.r}: the layer '{name}' of '{config.base_model}' "
            f"is {shape}, so the largest valid lora.r is {limit}.",
            hint=f"Use llm.lora.r={limit} or lower, or leave that layer out with llm.lora.target_modules.",
        )


def _transformer_blocks(model: Any, torch_mod: Any) -> list[Any]:
    """Return the blocks of the model in order: its biggest list of modules."""
    lists = [module for module in model.modules() if isinstance(module, torch_mod.nn.ModuleList)]
    biggest = max(lists, key=lambda blocks: sum(p.numel() for p in blocks.parameters()), default=[])
    return list(biggest)


def _freeze_all_but(model: Any, config: LLMConfig, torch_mod: Any) -> None:
    """Leave trainable only the last blocks, the modules that the user named and the classification head."""
    update = config.update
    assert update is not None  # only llm.update can ask for it
    named = dict(model.named_modules())
    chosen: list[Any] = []
    for wanted in update.trainable_modules:
        found = [module for name, module in named.items() if name == wanted or name.endswith(f".{wanted}")]
        if not found:
            raise StepExecutionError(
                code="YAM-RUN-025",
                stage="llm",
                origin="llm.update.trainable_modules",
                cause=f"The model '{config.base_model}' has no module '{wanted}'.",
                hint=f"Its main modules are: {', '.join(name for name in named if name and name.count('.') < 2)}.",
            )
        chosen += found
    if config.mode == "encoder_classification":  # its head is new: without training, it answers at random
        chosen += [module for name, module in model.named_children() if name != model.base_model_prefix]
    if update.unfreeze_last_n_layers:
        chosen += _transformer_blocks(model, torch_mod)[-update.unfreeze_last_n_layers :]
    for param in model.parameters():
        param.requires_grad = False
    for module in chosen:
        for param in module.parameters():
            param.requires_grad = True
    if not any(param.requires_grad for param in model.parameters()):
        raise StepExecutionError(
            code="YAM-RUN-025",
            stage="llm",
            origin="llm.update",
            cause="update.method='freeze' leaves no weights to train in this model.",
            hint="Increase llm.update.unfreeze_last_n_layers, or name modules that have weights in llm.update.trainable_modules.",
        )


def _pissa_start_dir(adapter_dir: Path) -> Path:
    return adapter_dir.parent / "_pissa_start"


def remove_pissa_start(adapter_dir: Path) -> None:
    """Delete the PiSSA adapter from before the training, which is only needed to save the trained one."""
    shutil.rmtree(_pissa_start_dir(adapter_dir), ignore_errors=True)


def apply_update(ctx: TrainingContext, model: Any, *, task_type_name: str) -> Any:
    """Choose which weights are trained, as ``llm.update`` says. Return the model to train."""
    config, method = ctx.config, ctx.config.update_method
    remove_pissa_start(ctx.adapter_dir)  # left by a run that was interrupted
    if method == "full":
        return model
    if method == "freeze":
        _freeze_all_but(model, config, ctx.mods["torch"])
        return model
    check_pissa_rank(model, config, ctx.mods)
    model = _apply_adapter(model, config, peft_mod=ctx.mods["peft"], task_type_name=task_type_name)
    if config.lora_variant == "pissa" and config.save_adapter:
        model.save_pretrained(_pissa_start_dir(ctx.adapter_dir))
    return model


def _save_pissa_as_lora(model: Any, adapter_dir: Path, start: Path) -> None:
    """Save a PiSSA adapter as an ordinary LoRA one, given the adapter from before the training."""
    from peft import get_peft_model_state_dict
    from safetensors.torch import load_file, save_file

    model.save_pretrained(adapter_dir, path_initial_model_for_weight_conversion=str(start))
    # PEFT only converts the LoRA weights, and leaves out the others that were trained: the classification head.
    file = adapter_dir / "adapter_model.safetensors"
    weights = load_file(file)
    others = {name: value for name, value in get_peft_model_state_dict(model).items() if "lora_" not in name}
    save_file(weights | {name: value.contiguous().cpu() for name, value in others.items()}, file, metadata={"format": "pt"})


def _save_adapter(model: Any, tokenizer: Any, adapter_dir: Path) -> None:
    """Save the trained model. The files of an earlier one go first: they could be of another kind.

    PiSSA changes the original weights, so its adapter only works on the model in memory. It is saved as an
    ordinary LoRA adapter, with twice the rank, that works on the original model like any other.
    """
    adapter_dir.mkdir(parents=True, exist_ok=True)
    for path in {path for name in SAVED_FILES for path in adapter_dir.glob(name) if path.is_file()}:
        path.unlink()
    start = _pissa_start_dir(adapter_dir)
    if start.is_dir():
        try:
            _save_pissa_as_lora(model, adapter_dir, start)
        finally:
            remove_pissa_start(adapter_dir)
    else:
        model.save_pretrained(adapter_dir)
    tokenizer.save_pretrained(adapter_dir)


def _widen_trainable(model: Any, ctx: TrainingContext) -> list[tuple[Any, Any]]:
    """Train original weights in 32 bits, as adapters are: in 16, small steps are lost and fp16 fails.

    Return the weights that changed, with the type that they had.
    """
    if ctx.config.update is None or ctx.config.update_method not in ("full", "freeze"):
        return []
    torch = ctx.mods["torch"]
    half = [(p, p.dtype) for p in model.parameters() if p.requires_grad and p.dtype in (torch.float16, torch.bfloat16)]
    for param, _dtype in half:
        param.data = param.data.to(torch.float32)
    return half


def train_model[T](
    ctx: TrainingContext,
    model: Any,
    train_dataset: Any,
    *,
    after: Callable[[Any], T],
    eval_dataset: Any = None,
    include_eval_batch_size: bool = False,
    **trainer_options: Any,
) -> tuple[float, list[dict[str, Any]], T]:
    """Train ``model``. Return the seconds, the loss history and what ``after`` makes with the trainer.

    ``eval_dataset`` holds the validation rows of early stopping.
    """
    transformers = ctx.mods["transformers"]
    use_fp16, use_bf16, _dtype = _resolve_precision(
        ctx.config.precision, torch_mod=ctx.mods["torch"], device=ctx.device
    )
    train_tmp = ctx.adapter_dir.parent / "_hf_tmp"
    train_tmp.mkdir(parents=True, exist_ok=True)
    try:
        training_args = _build_training_args(
            transformers,
            output_dir=train_tmp,
            config=ctx.config,
            runtime=ctx.runtime,
            use_fp16=use_fp16,
            use_bf16=use_bf16,
            device=ctx.device,
            num_train_examples=len(train_dataset),
            include_eval_batch_size=include_eval_batch_size or eval_dataset is not None,
        )
        if eval_dataset is not None:
            stopping = ctx.config.early_stopping
            stop = transformers.EarlyStoppingCallback(stopping.patience, stopping.threshold)
            trainer_options |= {"eval_dataset": eval_dataset, "callbacks": [stop]}
        widened = _widen_trainable(model, ctx)
        trainer = transformers.Trainer(
            model=model, args=training_args, train_dataset=train_dataset, **trainer_options
        )
        started = time.perf_counter()
        trainer.train()
        seconds = max(time.perf_counter() - started, 1e-6)
        for param, dtype in widened:
            param.data = param.data.to(dtype)
        extra = after(trainer)
        return seconds, _extract_epoch_history(list(trainer.state.log_history)), extra
    finally:
        shutil.rmtree(train_tmp, ignore_errors=True)


def _benchmark_variants(config: LLMConfig) -> list[VariantName]:
    return ["base", "tuned"] if config.prompt_benchmark.compare_base_vs_tuned else ["tuned"]


def finish_prompt_benchmark(
    raw_out: dict[str, Any], config: LLMConfig, out_path: Path, generate_fn: BenchmarkGenerateFn | None
) -> PromptBenchmarkSummary | None:
    """Return the prompt benchmark of the backend, or run it with ``generate_fn`` if there is none."""
    summary: PromptBenchmarkSummary | None = raw_out.get("prompt_benchmark")
    if summary is None and config.prompt_benchmark.enabled and generate_fn is not None:
        summary = run_prompt_benchmark(
            config.prompt_benchmark,
            variants=_benchmark_variants(config),
            output_dir=out_path / "prompt_benchmark",
            base_model_name=config.base_model,
            generate_fn=generate_fn,
        )
    return summary


def tokens_per_second(tokens: int, seconds: float) -> float | None:
    return round(tokens / seconds, 2) if tokens > 0 else None


def model_size_metrics(raw_out: dict[str, Any]) -> dict[str, Any]:
    validation = raw_out.get("validation_samples")
    return {
        **({"validation_samples": int(validation)} if validation else {}),
        "trainable_params": int(raw_out.get("trainable_params", 0)),
        "total_params": int(raw_out.get("total_params", 0)),
        "trainable_pct": float(raw_out.get("trainable_pct", 0.0)),
        "peak_vram_mb": raw_out.get("peak_vram_mb"),
    }


def benchmark_metrics(summary: PromptBenchmarkSummary | None) -> dict[str, Any]:
    """Return the scores of the prompt benchmark that belong in ``llm_metrics.csv``."""
    scores = summary.summary_metrics if summary is not None else {}
    names = ("base_pass_rate", "tuned_pass_rate", "score_delta")
    return {f"prompt_bench_{name}": scores.get(name) for name in names} if scores else {}


HARDWARE_STATS = (
    "device_used", "train_subword_tokens", "train_subword_tokens_per_sec", "eval_subword_tokens",
    "eval_subword_tokens_per_sec", "decode_subword_tokens", "decode_tokens_per_sec", "peak_vram_mb",
    "trainable_params", "total_params", "trainable_pct",
)  # fmt: skip


def _training_setup(config: LLMConfig) -> dict[str, Any]:
    """Say how the model was trained: the preset, the weights, and every setting with its final value."""
    resolved = config.update or LLMUpdateConfig(method=config.update_method)
    return {
        **config.preset_info(),
        "update": resolved.model_dump(mode="json"),
        "settings": config.model_dump(mode="json"),
    }


def save_run(
    out_path: Path,
    adapter_dir: Path,
    config: LLMConfig,
    metrics: dict[str, Any],
    raw_out: dict[str, Any],
    prompt_benchmark: PromptBenchmarkSummary | None,
    *,
    details: dict[str, Any] | None = None,
) -> LLMRunResult:
    """Write the metrics and the settings of a run (never the token), and list its files."""
    pd.DataFrame([metrics]).to_csv(out_path / "llm_metrics.csv", index=False, encoding="utf-8")
    history = raw_out.get("epoch_history", [])
    details = details or {}
    meta = {
        "task": metrics["task"],
        "mode": config.mode,
        "base_model": config.base_model,
        **({"label_classes": details["label_classes"]} if "label_classes" in details else {}),
        "lora": config.lora.model_dump(mode="json"),
        "qlora": config.qlora.model_dump(mode="json"),
        **_training_setup(config),
        **{name: value for name, value in details.items() if name != "label_classes"},
        "max_length": config.max_length,
        "metrics": metrics,
        "epoch_history": history,
        "prompt_benchmark": (prompt_benchmark.summary_metrics if prompt_benchmark is not None else None) or None,
    }
    (out_path / "llm_meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    saved = adapter_dir if config.save_adapter and adapter_dir.is_dir() else None
    return LLMRunResult(
        metrics=metrics,
        epoch_history=list(history),
        artifacts=_collect_artifacts(out_path, saved, prompt_benchmark),
        adapter_dir=saved,
        hardware_stats={name: metrics[name] for name in HARDWARE_STATS if name in metrics},
        prompt_benchmark=prompt_benchmark,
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
