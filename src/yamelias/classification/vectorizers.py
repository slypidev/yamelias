"""Custom sklearn-compatible text vectorizers (including optional SentenceTransformers)."""

from __future__ import annotations

import logging
from collections.abc import Callable, Iterable
from typing import Any

import numpy as np
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.feature_extraction import text as sklearn_text

from yamelias.core.errors import StepExecutionError
from yamelias.core.hf import disable_hub_kernels_by_default
from yamelias.core.words import split_tokens

_LOGGER = logging.getLogger(__name__)
# It cuts the words of Hindi or Thai.
_DEFAULT_TOKEN_PATTERN = sklearn_text.TfidfVectorizer().token_pattern


class _AnyScript:
    """Split words in any script, unless the user chooses a ``tokenizer`` or a ``token_pattern``."""

    def build_tokenizer(self) -> Callable[[str], list[str]]:
        if self.tokenizer is None and self.token_pattern == _DEFAULT_TOKEN_PATTERN:
            return split_tokens
        return super().build_tokenizer()


class TfidfVectorizer(_AnyScript, sklearn_text.TfidfVectorizer):
    pass


class CountVectorizer(_AnyScript, sklearn_text.CountVectorizer):
    pass


class HashingVectorizer(_AnyScript, sklearn_text.HashingVectorizer):
    pass


class SentenceTransformerVectorizer(BaseEstimator, TransformerMixin):
    """Sklearn-compatible dense embedding vectorizer backed by ``sentence-transformers``.

    The underlying transformer model is loaded lazily on first ``transform()`` and
    excluded from pickled state so saved ``.joblib`` artifacts stay compact.
    """

    def __init__(
        self,
        model_name: str = "all-MiniLM-L6-v2",
        batch_size: int = 32,
        normalize_embeddings: bool = True,
        device: str | None = None,
        encoder_fn: Callable[[list[str]], np.ndarray] | None = None,
    ) -> None:
        self.model_name = model_name
        self.batch_size = batch_size
        self.normalize_embeddings = normalize_embeddings
        self.device = device
        self.encoder_fn = encoder_fn
        self._model: Any = None

    def __getstate__(self) -> dict[str, Any]:
        state = super().__getstate__()
        state["_model"] = None
        return state

    def __setstate__(self, state: dict[str, Any]) -> None:
        super().__setstate__(state)
        self._model = None

    def _get_model(self) -> Any:
        if self._model is not None:
            return self._model
        disable_hub_kernels_by_default()
        try:
            from sentence_transformers import SentenceTransformer
        except ImportError as exc:
            raise StepExecutionError(
                code="YAM-RUN-007",
                origin="classification.vectorizers.SentenceTransformerVectorizer",
                cause="Optional dependency 'sentence-transformers' is not installed.",
                hint="Install embeddings support with: pip install 'yamelias[embeddings]'",
            ) from exc

        kwargs: dict[str, Any] = {}
        if self.device is not None:
            effective_device = self.device
            if str(effective_device).lower().startswith("cuda"):
                cuda_ok = False
                try:
                    import torch

                    cuda_ok = bool(torch.cuda.is_available())
                except Exception:
                    cuda_ok = False
                if not cuda_ok:
                    _LOGGER.warning(
                        "SentenceTransformerVectorizer was saved with device='%s' but CUDA is unavailable; "
                        "falling back to 'cpu'.",
                        effective_device,
                    )
                    effective_device = "cpu"
            kwargs["device"] = effective_device
        self._model = SentenceTransformer(self.model_name, **kwargs)
        return self._model

    def fit(self, X: Iterable[Any], y: Any = None) -> SentenceTransformerVectorizer:
        return self

    def transform(self, X: Iterable[Any]) -> np.ndarray:
        texts = ["" if item is None else str(item) for item in X]
        if not texts:
            return np.empty((0, 0), dtype=np.float32)

        if self.encoder_fn is not None:
            arr = np.asarray(self.encoder_fn(texts), dtype=np.float32)
        else:
            model = self._get_model()
            arr = np.asarray(
                model.encode(
                    texts,
                    batch_size=self.batch_size,
                    normalize_embeddings=self.normalize_embeddings,
                    show_progress_bar=False,
                    convert_to_numpy=True,
                ),
                dtype=np.float32,
            )

        if arr.ndim == 1:
            arr = arr.reshape(-1, 1)
        return arr
