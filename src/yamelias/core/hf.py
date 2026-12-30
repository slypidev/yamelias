"""Shared settings for code that loads HuggingFace models."""

from __future__ import annotations

import json
import os
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Any

from yamelias.core.errors import ConfigError


def disable_hub_kernels_by_default() -> None:
    """Keep transformers from downloading extra GPU code, unless the user set ``USE_HUB_KERNELS``.

    Recent transformers 5.x releases turn this on by default, and training then crashes where the
    kernels' own dependencies (such as ``triton``) are missing. Call this before every model load.

    The variable stays set for the whole process on purpose: transformers also reads it later, when
    a running model asks for a kernel. Set ``USE_HUB_KERNELS=YES`` beforehand to keep kernels on.
    """
    os.environ.setdefault("USE_HUB_KERNELS", "NO")


@contextmanager
def explain_model_errors(model: str, origin: str, *, token_from: str = "hf_token_env") -> Iterator[None]:
    """Turn the library's errors about a model that cannot be opened into one clear error."""
    try:
        yield
    except (OSError, ValueError) as exc:
        reason = (str(exc).strip() or type(exc).__name__).splitlines()[0]
        raise ConfigError(
            code="YAM-CFG-014",
            origin=origin,
            cause=f"Cannot open the model '{model}': {reason}",
            hint="Use the ID of a Hugging Face model or a local folder. "
            f"Private and gated models also need {token_from}.",
        ) from exc


def find_adapted_model(transformers: Any, model: str, token: str | None) -> str | None:
    """Return the model that an adapter was made from, or None when ``model`` is not an adapter."""
    adapter = transformers.utils.find_adapter_config_file(model, token=token)
    if not adapter:
        return None
    original = json.loads(Path(adapter).read_text(encoding="utf-8")).get("base_model_name_or_path")
    if not original:
        raise ValueError("its adapter_config.json has no base_model_name_or_path.")
    return str(original)


def load_tokenizer(transformers: Any, model: str, token: str | None) -> Any:
    """Load the tokenizer of a model. An adapter saved without one uses that of its original model."""
    try:
        return transformers.AutoTokenizer.from_pretrained(model, token=token)
    except (OSError, ValueError):
        original = find_adapted_model(transformers, model, token)
        if original is None:
            raise
        return transformers.AutoTokenizer.from_pretrained(original, token=token)
