"""Save and open a trained classifier: ``model.pt`` (weights), ``config.json`` and the files of its encoder.

No file holds pickled objects: the weights are opened with ``weights_only=True``, and the rest is JSON and numbers.
"""

from __future__ import annotations

import json
import pickle
import zipfile
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np

from yamelias.core.config import DeepLearningConfig
from yamelias.core.errors import ConfigError
from yamelias.core.options import validate_settings
from yamelias.deep_learning.features import ARRAYS_FILE, VOCAB_FILE, Encoder, load_encoder
from yamelias.deep_learning.models import build_model, require_torch
from yamelias.deep_learning.training import predict_scores

FORMAT_VERSION = 1
WEIGHTS_FILE = "model.pt"
CONFIG_FILE = "config.json"
CHECKPOINT_FILES = (WEIGHTS_FILE, CONFIG_FILE, VOCAB_FILE, ARRAYS_FILE)


class TextClassifier:
    """A trained network with everything it needs to read a text. Texts must be clean, as the training ones."""

    def __init__(self, model: Any, encoder: Encoder, config: DeepLearningConfig, labels: list[str], device: str) -> None:
        self.model, self.encoder, self.config, self.labels, self.device = model, encoder, config, labels, device

    def predict_proba(self, texts: Sequence[str]) -> np.ndarray:
        """Return one row per text, with the probability of each of ``labels``."""
        if not len(texts):
            return np.empty((0, len(self.labels)), dtype=np.float32)
        torch = require_torch()
        features = self.encoder.transform([str(text) for text in texts])
        scores = predict_scores(torch, self.model, features, batch_size=self.config.batch_size, device=self.device)
        return scores.softmax(dim=1).numpy()

    def predict(self, texts: Sequence[str]) -> list[str]:
        return [self.labels[best] for best in self.predict_proba(texts).argmax(axis=1)] if len(texts) else []


def remove_checkpoint(folder: Path) -> None:
    """Remove the files of an earlier run in the same folder, which may not be replaced by the new ones."""
    for name in CHECKPOINT_FILES:
        (folder / name).unlink(missing_ok=True)


def save_checkpoint(folder: Path, classifier: TextClassifier, *, input_size: int) -> None:
    folder.mkdir(parents=True, exist_ok=True)
    torch = require_torch()
    weights = {name: value.detach().cpu() for name, value in classifier.model.state_dict().items()}
    torch.save(weights, folder / WEIGHTS_FILE)
    classifier.encoder.save(folder)
    about = {
        "format_version": FORMAT_VERSION,
        "label_classes": classifier.labels,
        "input_size": input_size,
        "settings": classifier.config.model_dump(mode="json"),
    }
    (folder / CONFIG_FILE).write_text(json.dumps(about, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def load_checkpoint(folder: str | Path, *, device: str = "cpu") -> TextClassifier:
    """Open the ``checkpoint/`` folder of a run."""
    torch = require_torch()
    path = Path(folder)
    try:
        about = json.loads((path / CONFIG_FILE).read_text(encoding="utf-8"))
        if about["format_version"] != FORMAT_VERSION:
            raise ValueError(f"its format is version {about['format_version']}, not {FORMAT_VERSION}")
        config = validate_settings(DeepLearningConfig, about["settings"], origin="deep_learning")
        labels = [str(label) for label in about["label_classes"]]
        model = build_model(torch, config, input_size=int(about["input_size"]), labels=len(labels))
        model.load_state_dict(torch.load(path / WEIGHTS_FILE, map_location="cpu", weights_only=True))
        encoder = load_encoder(path, config, device=device)
    except (OSError, EOFError, KeyError, TypeError, ValueError, RuntimeError, pickle.UnpicklingError, zipfile.BadZipFile) as exc:
        raise ConfigError(
            code="YAM-CFG-014",
            origin=str(path),
            cause=f"Cannot open the checkpoint: {(str(exc).strip() or type(exc).__name__).splitlines()[0]}",
            hint="Use the checkpoint folder that the deep_learning step wrote.",
        ) from exc
    return TextClassifier(model.to(device).eval(), encoder, config, labels, device)
