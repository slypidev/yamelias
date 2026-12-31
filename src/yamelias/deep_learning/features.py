"""Turn texts into what each network reads. What is learned here only comes from the training rows."""

from __future__ import annotations

import json
from collections import Counter
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np

from yamelias.core.config import DeepLearningConfig
from yamelias.core.errors import ConfigError, DataError, StepExecutionError
from yamelias.core.hf import disable_hub_kernels_by_default, explain_model_errors
from yamelias.core.words import split_tokens
from yamelias.deep_learning.models import PAD

UNKNOWN = 1
RESERVED = ("[PAD]", "[UNK]")
VOCAB_FILE = "vocab.json"
ARRAYS_FILE = "features.npz"
_MODEL_ORIGIN = "deep_learning.sentence_model"


class TokenEncoder:
    """Give each word a number: the most frequent words of the training texts, and one number for the rest."""

    def __init__(self, config: DeepLearningConfig, words: Sequence[str] = ()) -> None:
        self._config = config
        self.words = list(words)

    @property
    def size(self) -> int:
        return len(self.words)

    def _split(self, text: str) -> list[str]:
        return split_tokens(text.lower() if self._config.lowercase else text)

    def fit(self, texts: Sequence[str]) -> TokenEncoder:
        counts = Counter(token for text in texts for token in self._split(text))
        frequent = [(word, n) for word, n in counts.items() if n >= self._config.min_token_freq]
        if not frequent:
            raise DataError(
                code="YAM-DAT-010",
                origin="deep_learning.min_token_freq",
                cause=f"No word appears {self._config.min_token_freq} or more times in the training texts.",
                hint="Lower min_token_freq, or check content_column.",
            )
        frequent.sort(key=lambda item: (-item[1], item[0]))
        self.words = [*RESERVED, *(word for word, _ in frequent[: self._config.max_vocab_size])]
        return self

    def transform(self, texts: Sequence[str]) -> list[list[int]]:
        numbers = {word: number for number, word in enumerate(self.words) if number > UNKNOWN}
        return [
            [numbers.get(token, UNKNOWN) for token in self._split(text)[: self._config.max_seq_len]] or [UNKNOWN]
            for text in texts
        ]

    def save(self, folder: Path) -> None:
        _write_words(folder, self.words)

    @classmethod
    def load(cls, folder: Path, config: DeepLearningConfig) -> TokenEncoder:
        return cls(config, _read_words(folder))


class TfidfSvdEncoder:
    """TF-IDF reduced to a few dimensions, each with mean 0 and deviation 1 in the training texts.

    It is saved as plain numbers and words, without pickle, so opening a checkpoint cannot run code.
    """

    def __init__(self, config: DeepLearningConfig) -> None:
        self._config = config
        self._vectorizer: Any = None
        self._arrays: dict[str, np.ndarray] = {}

    @property
    def size(self) -> int:
        return len(self._arrays["components"])

    def _new_vectorizer(self, **options: Any) -> Any:
        from sklearn.feature_extraction.text import TfidfVectorizer

        return TfidfVectorizer(
            lowercase=self._config.lowercase,
            tokenizer=split_tokens,
            token_pattern=None,
            ngram_range=self._config.tfidf_ngram_range,
            **options,
        )

    def fit(self, texts: Sequence[str], random_state: int) -> TfidfSvdEncoder:
        from sklearn.decomposition import TruncatedSVD

        self._vectorizer = self._new_vectorizer(max_features=self._config.tfidf_max_features)
        try:
            weights = self._vectorizer.fit_transform(texts)
        except ValueError as exc:  # scikit-learn found no words
            raise DataError(
                code="YAM-DAT-010",
                origin="deep_learning.content_column",
                cause="The training texts have no words.",
                hint="Check content_column.",
            ) from exc
        size = min(self._config.svd_components, *weights.shape)
        svd = TruncatedSVD(n_components=size, random_state=random_state).fit(weights)
        vectors = weights @ svd.components_.T
        scale = vectors.std(axis=0)
        self._arrays = {
            "idf": self._vectorizer.idf_,
            "components": svd.components_,
            "mean": vectors.mean(axis=0),
            "scale": np.where(scale > 1e-8, scale, 1.0),
        }
        return self

    def transform(self, texts: Sequence[str]) -> np.ndarray:
        vectors = self._vectorizer.transform(texts) @ self._arrays["components"].T
        return ((vectors - self._arrays["mean"]) / self._arrays["scale"]).astype(np.float32)

    def save(self, folder: Path) -> None:
        vocabulary = self._vectorizer.vocabulary_
        _write_words(folder, sorted(vocabulary, key=vocabulary.get))
        np.savez_compressed(folder / ARRAYS_FILE, **self._arrays)

    @classmethod
    def load(cls, folder: Path, config: DeepLearningConfig) -> TfidfSvdEncoder:
        encoder = cls(config)
        with np.load(folder / ARRAYS_FILE, allow_pickle=False) as arrays:
            encoder._arrays = {name: arrays[name] for name in ("idf", "components", "mean", "scale")}
        encoder._vectorizer = encoder._new_vectorizer(vocabulary=_read_words(folder))
        encoder._vectorizer.idf_ = encoder._arrays["idf"]
        return encoder


class SentenceEncoder:
    """Vectors of a pretrained sentence model, which is not trained further. Only its name is saved."""

    def __init__(self, config: DeepLearningConfig, device: str) -> None:
        self._name = config.sentence_model
        self._model = _load_sentence_model(self._name, device)
        self.size = 0

    def transform(self, texts: Sequence[str]) -> np.ndarray:
        vectors = self._model.encode(
            list(texts), normalize_embeddings=True, show_progress_bar=False, convert_to_numpy=True
        )
        vectors = np.asarray(vectors, dtype=np.float32)
        self.size = vectors.shape[1]
        return vectors

    def save(self, folder: Path) -> None:
        """Nothing to save: ``config.json`` already names the model."""


Encoder = TokenEncoder | TfidfSvdEncoder | SentenceEncoder


def fit_encoder(config: DeepLearningConfig, texts: Sequence[str], *, random_state: int, device: str) -> Encoder:
    if config.representation == "embedding":
        return TokenEncoder(config).fit(texts)
    if config.representation == "tfidf_svd":
        return TfidfSvdEncoder(config).fit(texts, random_state)
    return SentenceEncoder(config, device)


def load_encoder(folder: Path, config: DeepLearningConfig, *, device: str) -> Encoder:
    if config.representation == "embedding":
        return TokenEncoder.load(folder, config)
    if config.representation == "tfidf_svd":
        return TfidfSvdEncoder.load(folder, config)
    return SentenceEncoder(config, device)


def make_batch(torch: Any, features: Any, rows: Any, device: str) -> tuple[Any, ...]:
    """Return the arguments of a network for some rows: their vectors, or their padded words and lengths."""
    if isinstance(features, np.ndarray):
        return (torch.from_numpy(features[rows]).to(device),)
    chosen = [features[row] for row in rows]
    lengths = [len(words) for words in chosen]
    longest = max(lengths)
    padded = [words + [PAD] * (longest - len(words)) for words in chosen]
    return torch.tensor(padded, device=device), torch.tensor(lengths, device=device)


def check_sentence_model(model: str) -> None:
    """Check the library and the model, reading only a small file of it."""
    transformers = _require_sentence_transformers()[1]
    with explain_model_errors(model, _MODEL_ORIGIN, token_from="the HF_TOKEN variable"):
        if Path(model).is_dir():
            if not any((Path(model) / name).is_file() for name in ("modules.json", "config.json")):
                raise OSError("the folder has no modules.json or config.json.")
            return
        problem: Exception | None = None
        # As the library does, a short name such as all-MiniLM-L6-v2 is first looked up among its own models.
        names = [model] if "/" in model or "\\" in model else [f"sentence-transformers/{model}", model]
        for name in names:
            for file in ("modules.json", "config.json"):
                try:
                    if transformers.utils.cached_file(name, file):
                        return
                except (OSError, ValueError) as exc:
                    problem = problem or exc
        raise problem or OSError("it has no config.json.")


def _require_sentence_transformers() -> tuple[Any, Any]:
    disable_hub_kernels_by_default()
    try:
        import sentence_transformers
        import transformers
    except ImportError as exc:
        raise StepExecutionError(
            code="YAM-RUN-007",
            stage="deep_learning",
            origin="deep_learning.representation",
            cause="representation='sentence_transformer' needs sentence-transformers.",
            hint='Install it with: pip install -e ".[dl,embeddings]", or use representation=tfidf_svd.',
        ) from exc
    return sentence_transformers, transformers


def _load_sentence_model(model: str, device: str) -> Any:
    library = _require_sentence_transformers()[0]
    with explain_model_errors(model, _MODEL_ORIGIN, token_from="the HF_TOKEN variable"):
        return library.SentenceTransformer(model, device=device)


def _write_words(folder: Path, words: Sequence[str]) -> None:
    (folder / VOCAB_FILE).write_text(json.dumps(list(words), ensure_ascii=False), encoding="utf-8")


def _read_words(folder: Path) -> list[str]:
    words = json.loads((folder / VOCAB_FILE).read_text(encoding="utf-8"))
    if not isinstance(words, list) or not words:
        raise ConfigError(code="YAM-CFG-014", origin=str(folder / VOCAB_FILE), cause="It is not a list of words.")
    return words
