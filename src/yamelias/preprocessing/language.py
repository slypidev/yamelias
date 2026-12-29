"""Language detection for the English filter, with interchangeable detectors."""

from __future__ import annotations

import logging
from functools import lru_cache
from typing import Callable

_LOGGER = logging.getLogger(__name__)

Detector = Callable[[str], str]

# The start of a text is enough to tell its language, and long articles stay fast.
_FASTTEXT_MAX_CHARS = 500


def _load_fasttext() -> Detector:
    from fast_langdetect import LangDetectConfig, LangDetector

    # 'lite' is the model inside the package, so nothing is downloaded.
    detector = LangDetector(LangDetectConfig(model="lite", max_input_length=None))

    def detect(text: str) -> str:
        # fastText rejects broken characters (lone surrogates), which scraped text can contain.
        start = text[:_FASTTEXT_MAX_CHARS].encode("utf-8", "ignore").decode("utf-8")
        return str(detector.detect(start)[0]["lang"])

    detect("load the model now, so that a broken one is noticed here")
    return detect


def _load_langdetect() -> Detector:
    from langdetect import DetectorFactory, detect

    DetectorFactory.seed = 0
    return lambda text: str(detect(text))


def _load_langid() -> Detector:
    from langid.langid import LanguageIdentifier, model

    identifier = LanguageIdentifier.from_modelstring(model, norm_probs=True)
    return lambda text: str(identifier.classify(text)[0])


# In order of preference: when the chosen detector does not load, the next one that does is used.
DETECTOR_LOADERS: dict[str, Callable[[], Detector]] = {
    "fasttext": _load_fasttext,
    "langdetect": _load_langdetect,
    "langid": _load_langid,
}


@lru_cache(maxsize=None)
def _get_detector(backend: str) -> Detector | None:
    for name in (backend, *(other for other in DETECTOR_LOADERS if other != backend)):
        try:
            detector = DETECTOR_LOADERS[name]()
        except Exception as exc:  # not installed, or its model is missing or broken
            _LOGGER.warning("Language detector '%s' is not available: %s", name, exc)
            continue
        if name != backend:
            _LOGGER.warning(
                "Using language detector '%s' instead of '%s': it may keep different rows. "
                "Install them all with: pip install 'yamelias[preprocessing]'",
                name,
                backend,
            )
        return detector
    _LOGGER.warning("No language detector is available: the English filter keeps every row.")
    return None


def detect_language_code(text: str, *, backend: str = "fasttext") -> str | None:
    """Return the ISO language code, or None when the language cannot be told."""
    detector = _get_detector(backend)
    if detector is None:
        return None
    try:
        return detector(text)
    except Exception:
        return None


def is_english_text(text: str, *, backend: str = "fasttext") -> bool:
    """Detect whether cleaned text is English (short/numeric strings default to True)."""
    letter_count = 0
    for ch in text:
        if ch.isalpha():
            letter_count += 1
            if letter_count >= 4:
                break
    if letter_count < 4:
        return True
    lang = detect_language_code(text, backend=backend)
    return True if lang is None else lang == "en"
