"""Language detection for the language filter, with interchangeable detectors."""

from __future__ import annotations

import logging
from collections.abc import Callable, Iterable
from dataclasses import dataclass
from functools import cache

from yamelias.core.language import main_code

_LOGGER = logging.getLogger(__name__)


@dataclass(frozen=True)
class Detector:
    detect: Callable[[str], str]
    languages: frozenset[str]  # the ones it can tell apart

    def __call__(self, text: str) -> str:
        return self.detect(text)


# The start of a text is enough to tell its language, and long articles stay fast.
_FASTTEXT_MAX_CHARS = 500


def _codes(languages: Iterable[str]) -> frozenset[str]:
    return frozenset(map(main_code, languages))


def _load_fasttext() -> Detector:
    from fast_langdetect import LangDetectConfig, LangDetector

    # 'lite' is the model inside the package, so nothing is downloaded.
    detector = LangDetector(LangDetectConfig(model="lite", max_input_length=None))

    def detect(text: str) -> str:
        # fastText rejects broken characters (lone surrogates), which scraped text can contain.
        start = text[:_FASTTEXT_MAX_CHARS].encode("utf-8", "ignore").decode("utf-8")
        return str(detector.detect(start)[0]["lang"])

    # Asking for every guess lists its languages, and loads the model now so that a broken one is noticed here.
    guesses = detector.detect("any text", k=500, threshold=-1.0)
    return Detector(detect, _codes(guess["lang"] for guess in guesses))


def _load_langdetect() -> Detector:
    from langdetect import DetectorFactory, detect, detector_factory

    DetectorFactory.seed = 0
    detector_factory.init_factory()
    return Detector(lambda text: str(detect(text)), _codes(detector_factory._factory.get_lang_list()))


def _load_langid() -> Detector:
    from langid.langid import LanguageIdentifier, model

    identifier = LanguageIdentifier.from_modelstring(model, norm_probs=True)
    return Detector(lambda text: str(identifier.classify(text)[0]), _codes(identifier.nb_classes))


# In order of preference: when the chosen detector does not load, the next one that does is used.
DETECTOR_LOADERS: dict[str, Callable[[], Detector]] = {
    "fasttext": _load_fasttext,
    "langdetect": _load_langdetect,
    "langid": _load_langid,
}


@cache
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
    _LOGGER.warning("No language detector is available: the language filter keeps every row.")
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


def has_detector(backend: str = "fasttext") -> bool:
    return _get_detector(backend) is not None


def can_detect(code: str, *, backend: str = "fasttext") -> bool:
    """Tell whether the detector knows a language. Without any detector every row is kept, so nothing is wrong."""
    detector = _get_detector(backend)
    return detector is None or code in detector.languages


def matches_language(text: str, code: str, *, backend: str = "fasttext") -> bool:
    """Tell whether a text is in a language. Very short or numeric ones always count as being in it."""
    letter_count = 0
    for ch in text:
        if ch.isalpha():
            letter_count += 1
            if letter_count >= 4:
                break
    if letter_count < 4:
        return True
    lang = detect_language_code(text, backend=backend)
    return True if lang is None else main_code(lang) == code
