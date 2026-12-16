"""Atomic, single-responsibility text-cleaning transforms."""

from __future__ import annotations

import hashlib
import re
from functools import lru_cache
from typing import Iterable

from yamelias.core.config import DatasetCleaningConfig

_URL_RE = re.compile(
    r"(?:https?://\S+|www\.\S+|pic\.twitter\.com/\S+|t\.co/\S+)",
    re.IGNORECASE,
)
_EMAIL_RE = re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b")
_HASHTAG_RE = re.compile(r"#[A-Za-z0-9_]+")
_MENTION_RE = re.compile(r"@[A-Za-z0-9_]+")
_WHITESPACE_RE = re.compile(r"\s+")
_NON_ASCII_ALLOWED_RE = re.compile(r"[^A-Za-z0-9' ]+")

NEGATION_WORDS: frozenset[str] = frozenset(
    {"no", "not", "nor", "never", "neither", "cannot", "n't"}
)


def extract_hashtags(text: str) -> list[str]:
    return _HASHTAG_RE.findall(text)


def extract_mentions(text: str) -> list[str]:
    return _MENTION_RE.findall(text)


def strip_urls_and_emails(text: str) -> str:
    text = _URL_RE.sub(" ", text)
    return _EMAIL_RE.sub(" ", text)


def strip_mentions(text: str) -> str:
    return _MENTION_RE.sub(" ", text)


def strip_hashtags(text: str) -> str:
    return _HASHTAG_RE.sub(" ", text)


def replace_newlines_and_tabs(text: str, *, clean_n: bool = True, clean_t: bool = True) -> str:
    if clean_n:
        text = text.replace("\r", " ").replace("\n", " ")
    if clean_t:
        text = text.replace("\t", " ")
    return text


@lru_cache(maxsize=1)
def _get_emoji_checker():
    try:
        import emoji

        return emoji.is_emoji
    except Exception:
        return lambda ch: ord(ch) >= 0x1F300


def _is_emoji_char(ch: str) -> bool:
    if ord(ch) < 128:
        return False
    return bool(_get_emoji_checker()(ch))


def normalize_characters(text: str, *, preserve_emojis: bool = True) -> str:
    """Replace non-alphanumeric punctuation with spaces so words never glue together."""
    if not preserve_emojis or text.isascii():
        return _NON_ASCII_ALLOWED_RE.sub(" ", text)

    is_emoji = _get_emoji_checker()

    def _replace_span(match: re.Match[str]) -> str:
        span = match.group(0)
        if span.isascii():
            return " "
        parts: list[str] = []
        for ch in span:
            if ord(ch) >= 128 and is_emoji(ch):
                parts.append(f" {ch} ")
            else:
                parts.append(" ")
        return "".join(parts)

    return _NON_ASCII_ALLOWED_RE.sub(_replace_span, text)


@lru_cache(maxsize=1)
def _get_langdetect_fn():
    try:
        from langdetect import DetectorFactory, detect

        DetectorFactory.seed = 0
        return detect
    except Exception:
        return None


@lru_cache(maxsize=1)
def _get_langid_identifier():
    try:
        from langid.langid import LanguageIdentifier, model

        return LanguageIdentifier.from_modelstring(model, norm_probs=True)
    except Exception:
        return None


def detect_language_code(text: str, *, backend: str = "langdetect") -> str | None:
    """Detect ISO language code using configured backend ('langdetect' default or fast 'langid')."""
    if backend == "langid":
        ident = _get_langid_identifier()
        if ident is not None:
            try:
                lang, _prob = ident.classify(text)
                return str(lang)
            except Exception:
                pass
    detect_fn = _get_langdetect_fn()
    if detect_fn is not None:
        try:
            return str(detect_fn(text))
        except Exception:
            return None
    if backend != "langid":
        ident = _get_langid_identifier()
        if ident is not None:
            try:
                lang, _prob = ident.classify(text)
                return str(lang)
            except Exception:
                pass
    return None


def is_english_text(text: str, *, backend: str = "langdetect") -> bool:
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


def fix_contractions_text(text: str) -> str:
    try:
        import contractions

        return contractions.fix(text)
    except Exception:
        return text


@lru_cache(maxsize=1)
def get_base_english_stopwords() -> frozenset[str]:
    """Lazily load NLTK English stopwords without downloading at module import time."""
    import nltk

    try:
        nltk.data.find("corpora/stopwords")
    except LookupError:
        nltk.download("stopwords", quiet=True)
    from nltk.corpus import stopwords

    return frozenset(stopwords.words("english"))


@lru_cache(maxsize=64)
def _resolve_default_stopwords(
    extra_tuple: tuple[str, ...],
    extend_with_extra: bool,
    keep_negations: bool,
) -> frozenset[str]:
    stop_set = set(get_base_english_stopwords())
    if extend_with_extra and extra_tuple:
        stop_set.update(w.strip().lower() for w in extra_tuple if str(w).strip())
    if keep_negations:
        stop_set -= NEGATION_WORDS
    return frozenset(stop_set)


def remove_stopwords_text(
    text: str,
    *,
    base_stopwords: Iterable[str] | None = None,
    extra_stopwords: Iterable[str] = (),
    extend_with_extra: bool = False,
    keep_negations: bool = True,
) -> str:
    if base_stopwords is None:
        extra_key = tuple(str(w) for w in extra_stopwords) if extend_with_extra else ()
        stop_set: frozenset[str] | set[str] = _resolve_default_stopwords(
            extra_key,
            extend_with_extra,
            keep_negations,
        )
    else:
        stop_set = set(base_stopwords)
        if extend_with_extra:
            stop_set.update(w.strip().lower() for w in extra_stopwords if str(w).strip())
        if keep_negations:
            stop_set -= NEGATION_WORDS
    return " ".join(tok for tok in text.split() if tok.lower() not in stop_set)


def collapse_whitespace(text: str) -> str:
    return _WHITESPACE_RE.sub(" ", text).strip()


def normalized_text_hash(title: str | None, content: str | None) -> str:
    """Return deterministic SHA-256 over normalized title + content for deduplication."""
    joined = collapse_whitespace(f"{title or ''} {content or ''}").lower()
    return hashlib.sha256(joined.encode("utf-8")).hexdigest()


def clean_text_pipeline(
    text: object,
    config: DatasetCleaningConfig,
    *,
    extra_stopwords: Iterable[str] = (),
    base_stopwords: Iterable[str] | None = None,
    detect_language: bool = True,
    plugin_registry: object | None = None,
) -> str:
    """Apply canonical cleaning order or an explicit YAML transform sequence."""
    if text is None or (isinstance(text, float) and text != text):
        return ""
    value = str(text)
    if not value.strip():
        return ""

    if config.transforms is not None:
        from yamelias.preprocessing.registry import TransformContext, apply_transform_sequence

        ctx = TransformContext(
            config=config,
            extra_stopwords=tuple(extra_stopwords),
            base_stopwords=base_stopwords,
            detect_language=detect_language,
        )
        return apply_transform_sequence(
            value,
            config.transforms,
            ctx,
            plugin_registry=plugin_registry,  # type: ignore[arg-type]
        )

    # 1. Strip URLs, emails, and mentions/hashtags (optional) BEFORE language detection.
    if config.clean_links:
        value = strip_urls_and_emails(value)
    if config.strip_hashtags_mentions_from_text:
        value = strip_mentions(strip_hashtags(value))

    # 2. Replace newlines/tabs with spaces.
    value = replace_newlines_and_tabs(value, clean_n=config.clean_n, clean_t=config.clean_t)

    # 3. Language check runs on URL-free raw text before punctuation stripping.
    if config.filter_english and detect_language:
        lang_probe = strip_mentions(value)
        if not is_english_text(lang_probe, backend=config.language_detector):
            return ""

    # 4. Normalize curly apostrophes before character filtering so contractions like "don’t" survive.
    value = value.replace("\u2019", "'").replace("\u2018", "'").replace("\u02bc", "'")
    if config.filter_english:
        value = normalize_characters(value, preserve_emojis=config.preserve_emojis)

    # 5. Lowercase.
    if config.lowercase:
        value = value.lower()

    # 6. Contractions.
    if config.fix_contractions:
        value = fix_contractions_text(value)

    # 7. Stopwords (additive custom list + optional negation preservation).
    if config.remove_stopwords:
        value = remove_stopwords_text(
            value,
            base_stopwords=base_stopwords,
            extra_stopwords=extra_stopwords,
            extend_with_extra=config.custom_stopwords,
            keep_negations=config.keep_negations,
        )

    # 8. Collapse whitespace LAST.
    if config.remove_whitespace:
        value = collapse_whitespace(value)

    return value
