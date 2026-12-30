"""How a text is split into words and sentences. Every step that counts or looks up words uses this module.

It works for any script that separates its words with spaces, and gives the same words as always for English.
"""

from __future__ import annotations

import hashlib
import re
import unicodedata
from functools import lru_cache

from yamelias.core.language import combining_marks

# Bump it when split_words changes: what was saved with other words must be built again.
WORDS_VERSION = 2

# Full stops of Hindi, Arabic, Urdu, Armenian and Amharic, besides the usual ones.
_SENTENCE_END_RE = re.compile(r"(?<=[.!?।॥؟۔։።])\s+|\n+")
_ASCII_TOKENS_RE = re.compile(r"\w\w+")


def _one_form(text: str) -> str:
    """Write each word in one single way: accents inside their letter, and without the invisible joiners.

    The lowercase of the Turkish İ has two characters in Python, an i and its dot, so the dot is left out too.
    """
    return unicodedata.normalize("NFC", text).replace("\u200c", "").replace("\u200d", "").replace("i\u0307", "i")


def _marks() -> str:
    # The first part only makes it fast: the marks start at U+0300, and most characters come before.
    return rf"(?![\x00-\u02ff])[{combining_marks()}]+"


@lru_cache(maxsize=4)
def _words_pattern(min_digits: int) -> re.Pattern[str]:
    letter = r"[^\W\d_]"
    number = rf"|[0-9]{{{min_digits},}}" if min_digits else ""
    return re.compile(rf"{letter}(?:{letter}+|{_marks()})+{number}")


@lru_cache(maxsize=4)
def _ascii_words_pattern(min_digits: int) -> re.Pattern[str]:
    return re.compile(r"[a-z]{2,}" + (rf"|[0-9]{{{min_digits},}}" if min_digits else ""))


def split_words(text: object, *, min_digits: int = 0) -> list[str]:
    """Return the words of two or more letters, in lowercase.

    ``min_digits`` also returns the numbers with that many digits. By default they are left out.
    """
    lowered = str(text).lower()
    if lowered.isascii():
        return _ascii_words_pattern(min_digits).findall(lowered)
    return _words_pattern(min_digits).findall(_one_form(lowered))


@lru_cache(maxsize=1)
def _tokens_pattern() -> re.Pattern[str]:
    return re.compile(rf"\w(?:\w+|{_marks()})+")


def split_tokens(text: str) -> list[str]:
    r"""Split like scikit-learn's ``\w\w+``, where digits and ``_`` are part of a word, but in any script."""
    return _ASCII_TOKENS_RE.findall(text) if text.isascii() else _tokens_pattern().findall(_one_form(text))


def has_word(text: str, word: str) -> bool:
    """Say whether ``word`` is in the text, whatever its capitals, and not as a part of a longer word."""
    text, word = _one_form(text), _one_form(word)
    if not word.strip():
        return False
    pattern = re.compile(rf"(?<!\w){re.escape(word)}(?!\w)", re.IGNORECASE)
    start = 0
    while start <= len(text) and (match := pattern.search(text, start)):
        # \w leaves out the marks, so a letter with one of them may be next to the word.
        around = text[max(match.start() - 1, 0) : match.start()] + text[match.end() : match.end() + 1]
        if not any(sign in combining_marks() for sign in around):
            return True
        start = match.start() + 1
    return False


def split_sentences(text: str) -> list[str]:
    return [sentence for part in _SENTENCE_END_RE.split(text) if (sentence := part.strip())]


_WS_RE = re.compile(r"\s+")


def normalized_text_hash(title: str | None, content: str | None) -> str:
    """Return deterministic SHA-256 over normalized title + content for deduplication."""
    joined = unicodedata.normalize("NFC", _WS_RE.sub(" ", f"{title or ''} {content or ''}").strip()).lower()
    return hashlib.sha256(joined.encode("utf-8")).hexdigest()
