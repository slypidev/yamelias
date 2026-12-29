"""Shared settings for code that loads HuggingFace models."""

from __future__ import annotations

import os


def disable_hub_kernels_by_default() -> None:
    """Keep transformers from downloading extra GPU code, unless the user set ``USE_HUB_KERNELS``.

    Recent transformers 5.x releases turn this on by default, and training then crashes where the
    kernels' own dependencies (such as ``triton``) are missing. Call this before every model load.

    The variable stays set for the whole process on purpose: transformers also reads it later, when
    a running model asks for a kernel. Set ``USE_HUB_KERNELS=YES`` beforehand to keep kernels on.
    """
    os.environ.setdefault("USE_HUB_KERNELS", "NO")
