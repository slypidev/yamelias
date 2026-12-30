"""Atomic, single-responsibility text-cleaning transforms."""

from __future__ import annotations

import hashlib
import logging
import re
import unicodedata
from collections.abc import Collection, Iterable
from functools import lru_cache
from typing import Any

from yamelias.core.config import DatasetCleaningConfig
from yamelias.core.errors import ConfigError, StepExecutionError
from yamelias.core.language import (
    DEFAULT_LANGUAGE,
    Language,
    expand_contractions,
    expand_english_contractions,
    get_language,
    load_english_contractions,
    load_stopwords,
    lowercase,
    normalize_words,
    straighten_apostrophes,
    word_characters,
)
from yamelias.preprocessing.language import can_detect, matches_language

_LOGGER = logging.getLogger(__name__)

_URL_RE = re.compile(
    r"(?:https?://\S+|www\.\S+|pic\.twitter\.com/\S+|t\.co/\S+)",
    re.IGNORECASE,
)
_EMAIL_RE = re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b")
_HASHTAG_RE = re.compile(r"#[A-Za-z0-9_]+")
_MENTION_RE = re.compile(r"@[A-Za-z0-9_]+")
_WHITESPACE_RE = re.compile(r"\s+")
_NON_ASCII_ALLOWED_RE = re.compile(r"[^A-Za-z0-9' ]+")

# The transforms that do the work of an option. In a ``transforms`` list, naming one asks for it.
_TRANSFORMS_OF_OPTION = {
    "filter_language": {"filter_language", "filter_english_language"},
    "fix_contractions": {"fix_contractions"},
    "remove_stopwords": {"remove_stopwords"},
    "lowercase": {"lowercase"},
}


def chosen(config: DatasetCleaningConfig, option: str) -> Any:
    """Return what the settings ask for: ``"auto"``, ``True``, ``False`` or the user's own words."""
    value = getattr(config, option)
    if config.transforms is None:
        return value
    if _TRANSFORMS_OF_OPTION[option].isdisjoint(config.transforms):
        return False
    return value if isinstance(value, (list, dict)) else True


@lru_cache(maxsize=1)
def _any_script_hashtag_re() -> re.Pattern[str]:
    return re.compile(f"#[{word_characters()}]+")


def _hashtag_re(language: str) -> re.Pattern[str]:
    return _HASHTAG_RE if get_language(language).ascii_only else _any_script_hashtag_re()


def extract_hashtags(text: str, *, language: str = DEFAULT_LANGUAGE) -> list[str]:
    return _hashtag_re(language).findall(_one_accent_form(text, language))


def extract_mentions(text: str) -> list[str]:
    return _MENTION_RE.findall(text)


def strip_urls_and_emails(text: str) -> str:
    text = _URL_RE.sub(" ", text)
    return _EMAIL_RE.sub(" ", text)


def strip_mentions(text: str) -> str:
    return _MENTION_RE.sub(" ", text)


def strip_hashtags(text: str, *, language: str = DEFAULT_LANGUAGE) -> str:
    return _hashtag_re(language).sub(" ", text)


def _one_accent_form(text: str, language: str) -> str:
    """The same accent can be written in two ways that look the same but do not compare as equal."""
    return text if get_language(language).ascii_only else unicodedata.normalize("NFC", text)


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


class _KeepLetters(dict[int, str]):
    """Table for ``str.translate``: keeps the letters and digits of any script. It fills itself as it is used."""

    def __init__(self, preserve_emojis: bool) -> None:
        super().__init__()
        self.preserve_emojis = preserve_emojis

    def __missing__(self, code: int) -> str:
        ch = chr(code)
        kind = unicodedata.category(ch)
        if kind in ("Cf", "Me") or unicodedata.name(ch, "").startswith("VARIATION SELECTOR"):
            new = ""  # invisible, or drawn around another character
        elif ch in "' " or kind[0] in "LMN":
            new = ch
        else:
            new = f" {ch} " if self.preserve_emojis and _is_emoji_char(ch) else " "
        self[code] = new
        return new


_keep_letters = lru_cache(maxsize=2)(_KeepLetters)


def normalize_characters(text: str, *, preserve_emojis: bool = True, language: str = DEFAULT_LANGUAGE) -> str:
    """Replace non-alphanumeric punctuation with spaces so words never glue together."""
    if not get_language(language).ascii_only:
        return text.translate(_keep_letters(preserve_emojis))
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
def _warn_contractions_kept(problem: str) -> None:
    """Tell it only once, and not for every text."""
    _LOGGER.warning("English contractions such as don't are kept as they are. %s", problem)


def expands_english(config: DatasetCleaningConfig) -> bool:
    """Tell whether English contractions are expanded. Raises when that was asked for and the library is missing."""
    choice = chosen(config, "fix_contractions")
    if choice is not True and not (choice == "auto" and get_language(config.language).contractions):
        return False
    try:
        load_english_contractions()
    except StepExecutionError as exc:
        if choice is True:
            raise
        _warn_contractions_kept(f"{exc.cause} {exc.hint}")
        return False
    return True


def fix_contractions_text(text: str, config: DatasetCleaningConfig) -> str:
    choice = chosen(config, "fix_contractions")
    if isinstance(choice, dict):
        if chosen(config, "lowercase"):  # the user's own words may have capitals
            choice = {short: lowercase(long, config.language) for short, long in choice.items()}
        return expand_contractions(text, choice, config.language)
    return expand_english_contractions(text) if expands_english(config) else text


def negations_to_keep(config: DatasetCleaningConfig) -> frozenset[str]:
    choice = config.keep_negations
    if choice is False:
        return frozenset()
    if isinstance(choice, list):
        return normalize_words(tuple(choice), config.language)
    language = get_language(config.language)
    if choice is True and not language.negations:
        raise ConfigError(
            code="YAM-CFG-001",
            origin="preprocessing.config.keep_negations",
            cause=f"There is no list of negations for {language}.",
            hint="Write your own, as in keep_negations: [word, word], or use auto or false.",
        )
    return normalize_words(language.negations, config.language)


def has_own_stopwords(language: Language) -> bool:
    """Without spaces between words, a stopword list has nothing to compare with."""
    return language.stopwords is not None and language.spaces


@lru_cache(maxsize=64)
def _stopword_set(
    language: str, base: tuple[str, ...] | None, extra: tuple[str, ...], negations: frozenset[str]
) -> frozenset[str]:
    words = load_stopwords(language) if base is None else normalize_words(base, language)
    return (words | normalize_words(extra, language)) - negations


def stopwords_to_remove(
    config: DatasetCleaningConfig, extra: Iterable[str] = (), *, base: Iterable[str] | None = None
) -> frozenset[str]:
    """Return ``(the list + the user's extra words) - negations``. ``base`` replaces the list."""
    choice = chosen(config, "remove_stopwords")
    if choice is False:
        return frozenset()
    if base is None and isinstance(choice, list):
        base = choice
    elif base is None and choice == "auto" and not has_own_stopwords(get_language(config.language)):
        base = ()
    return _stopword_set(
        config.language,
        None if base is None else tuple(base),
        tuple(map(str, extra)) if config.custom_stopwords else (),
        negations_to_keep(config),
    )


def remove_words(text: str, words: Collection[str], language: str = DEFAULT_LANGUAGE) -> str:
    if text.isascii() and not get_language(language).dotless_i:
        return " ".join(token for token in text.split() if token.lower() not in words)
    return " ".join(
        token for token in text.split() if lowercase(unicodedata.normalize("NFC", token), language) not in words
    )


def filters_language(config: DatasetCleaningConfig) -> bool:
    """Tell whether texts in other languages are dropped, which needs a detector that knows the language."""
    choice = chosen(config, "filter_language")
    if choice is False:
        return False
    if can_detect(config.language, backend=config.language_detector):
        return True
    if choice == "auto":
        return False
    raise ConfigError(
        code="YAM-CFG-001",
        origin="preprocessing.config.filter_language",
        cause=f"The language detector does not know {get_language(config.language)}, so it would drop every text.",
        hint="Use filter_language: auto or false, or try another language_detector.",
    )


def is_in_language(text: str, config: DatasetCleaningConfig) -> bool:
    return matches_language(strip_mentions(text), config.language, backend=config.language_detector)


def collapse_whitespace(text: str) -> str:
    return _WHITESPACE_RE.sub(" ", text).strip()


def normalized_text_hash(title: str | None, content: str | None) -> str:
    """Return deterministic SHA-256 over normalized title + content for deduplication."""
    joined = unicodedata.normalize("NFC", collapse_whitespace(f"{title or ''} {content or ''}")).lower()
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
    value = _one_accent_form(str(text), config.language)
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
        value = strip_mentions(strip_hashtags(value, language=config.language))

    # 2. Replace newlines/tabs with spaces.
    value = replace_newlines_and_tabs(value, clean_n=config.clean_n, clean_t=config.clean_t)

    # 3. Language check runs on URL-free raw text before punctuation stripping.
    if detect_language and filters_language(config) and not is_in_language(value, config):
        return ""

    # 4. Normalize curly apostrophes before character filtering so contractions like "don’t" survive.
    value = straighten_apostrophes(value)
    if config.filter_language is not False:
        value = normalize_characters(value, preserve_emojis=config.preserve_emojis, language=config.language)

    # 5. Lowercase.
    if config.lowercase:
        value = lowercase(value, config.language)

    # 6. Contractions.
    value = fix_contractions_text(value, config)

    # 7. Stopwords (additive custom list + optional negation preservation).
    if config.remove_stopwords is not False:
        value = remove_words(value, stopwords_to_remove(config, extra_stopwords, base=base_stopwords), config.language)

    # 8. Collapse whitespace LAST.
    if config.remove_whitespace:
        value = collapse_whitespace(value)

    return value
