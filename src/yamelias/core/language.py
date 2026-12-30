"""What each language has for cleaning texts. The data is in ``languages.yml``.

Any step can use this module: ``get_language("es")`` tells what there is, and the other functions load it.
"""

from __future__ import annotations

import re
import sys
import unicodedata
from collections.abc import Callable, Mapping
from dataclasses import asdict, dataclass
from functools import lru_cache
from importlib.resources import files
from typing import Any

import yaml

from yamelias.core.errors import DataError, StepExecutionError
from yamelias.core.nlp import ensure_nltk_resource

DEFAULT_LANGUAGE = "en"
_CODE_RE = re.compile(r"[a-z]{2,3}")


@dataclass(frozen=True)
class Language:
    code: str
    name: str
    other_codes: tuple[str, ...] = ()
    stopwords: str | None = None
    negations: tuple[str, ...] = ()
    contractions: bool = False
    ascii_only: bool = False
    dotless_i: bool = False
    spaces: bool = True
    spacy_model: str | None = None

    def __str__(self) -> str:
        return self.code if self.name == self.code else f"{self.name} ({self.code})"


@lru_cache(maxsize=1)
def known_languages() -> Mapping[str, Language]:
    data = yaml.safe_load(files("yamelias.core").joinpath("languages.yml").read_text(encoding="utf-8"))
    return {
        code: Language(code, **{key: tuple(value) if isinstance(value, list) else value for key, value in entry.items()})
        for code, entry in data.items()
    }


def get_language(code: str) -> Language:
    """Return what there is for a language. One that is not in the file has nothing of its own."""
    return known_languages().get(code) or Language(code, name=code)


@lru_cache(maxsize=1)
def _main_codes() -> Mapping[str, str]:
    return {other: language.code for language in known_languages().values() for other in language.other_codes}


def main_code(code: str) -> str:
    """Leave out regions and variants: ``pt-BR``, ``zh_cn`` and ``nb`` are ``pt``, ``zh`` and ``no``."""
    code = re.split("[-_]", code.strip().lower(), maxsplit=1)[0]
    return _main_codes().get(code, code)


def parse_language(value: object) -> str:
    """Return the code of a language, or explain how to write it."""
    if isinstance(value, bool):
        raise ValueError("YAML reads no as false. For Norwegian, write it in quotes: language: 'no'.")
    code = main_code(str(value))
    if _CODE_RE.fullmatch(code):
        return code
    named = [language.code for language in known_languages().values() if language.name.lower() == code]
    hint = f"Did you mean '{named[0]}'?" if named else "For example: en, es or fr."
    raise ValueError(f"'{value}' is not a language code of two or three letters. {hint}")


def describe_languages() -> list[dict[str, Any]]:
    """List what there is for each language. Any other language works too, with your own words."""
    return [asdict(language) for language in known_languages().values()]


_CURLY_APOSTROPHES = "\u2019\u2018\u02bc"


def straighten_apostrophes(text: str) -> str:
    for sign in _CURLY_APOSTROPHES:
        text = text.replace(sign, "'")
    return text


def lowercase(text: str, language: str = DEFAULT_LANGUAGE) -> str:
    if get_language(language).dotless_i:
        text = text.replace("I", "ı").replace("İ", "i")
    return text.lower()


def normalize_word(word: object, language: str = DEFAULT_LANGUAGE) -> str:
    """Write a word as it is compared: lowercase, and with accents and apostrophes in one single form."""
    return lowercase(straighten_apostrophes(unicodedata.normalize("NFC", str(word))).strip(), language)


@lru_cache(maxsize=64)
def normalize_words(words: tuple[str, ...], language: str = DEFAULT_LANGUAGE) -> frozenset[str]:
    return frozenset(filter(None, (normalize_word(word, language) for word in words)))


@lru_cache(maxsize=1)
def combining_marks() -> str:
    """Return the signs that are written on a letter, such as the vowels of Hindi, Thai or Arabic.

    The two signs that choose how an emoji looks are left out, because they are not part of words.
    """
    marks = (chr(code) for code in range(sys.maxunicode + 1) if unicodedata.category(chr(code)) in ("Mn", "Mc"))
    return "".join(mark for mark in marks if mark not in "\ufe0e\ufe0f")


def word_characters() -> str:
    """The inside of a regex ``[...]`` for letters in any script. ``\\w`` leaves out the marks."""
    return r"\w" + combining_marks()


@lru_cache(maxsize=16)
def load_stopwords(code: str) -> frozenset[str]:
    """Load the stopword list of a language, downloading NLTK's lists the first time."""
    language = get_language(code)
    if language.stopwords is None:
        raise DataError(
            code="YAM-DAT-009",
            origin="stopwords",
            cause=f"There is no stopword list for {language}.",
            hint="Write your own words, as in remove_stopwords: [word, word], or set it to false.",
        )
    try:
        ensure_nltk_resource("corpora/stopwords", "stopwords")
        from nltk.corpus import stopwords

        return normalize_words(tuple(stopwords.words(language.stopwords)), code)
    except (LookupError, OSError) as exc:  # no lists at all, or old ones without this language
        raise DataError(
            code="YAM-DAT-009",
            origin="stopwords",
            cause=f"The {language.name} stopword list is not installed and could not be downloaded.",
            hint="Go online and run: python -m nltk.downloader stopwords. Or set remove_stopwords to false.",
        ) from exc


def load_english_contractions() -> Callable[[str], str]:
    """Return the function that expands them, or explain that its library is missing."""
    try:
        import contractions
    except ImportError as exc:
        raise StepExecutionError(
            code="YAM-RUN-007",
            origin="fix_contractions",
            cause="Optional dependency 'contractions' is not installed.",
            hint="Install it with: pip install contractions. Or set fix_contractions to false.",
        ) from exc
    return contractions.fix


def expand_english_contractions(text: str) -> str:
    expand = load_english_contractions()
    try:
        return expand(text)
    except IndexError:  # the library cannot read some texts with a Turkish İ, whose lowercase is longer
        return text


@lru_cache(maxsize=16)
def _contractions_pattern(keys: tuple[str, ...]) -> re.Pattern[str]:
    letter = f"[{word_characters()}]"

    def whole_word(key: str) -> str:
        # A key such as l' ends in the middle of a word, so only its other side needs a limit.
        start = f"(?<!{letter})" if re.match(letter, key) else ""
        end = f"(?!{letter})" if re.match(letter, key[-1]) else ""
        any_apostrophe = re.escape(key).replace("'", f"['{_CURLY_APOSTROPHES}]")
        return f"{start}{any_apostrophe}{end}"

    return re.compile("|".join(map(whole_word, sorted(keys, key=len, reverse=True))), re.IGNORECASE)


def expand_contractions(text: str, replacements: Mapping[str, str], language: str = DEFAULT_LANGUAGE) -> str:
    """Replace whole words with the ones given, such as ``{pa: para}``."""
    if not replacements:
        return text
    table = {normalize_word(key, language): value for key, value in replacements.items()}
    pattern = _contractions_pattern(tuple(table))
    return pattern.sub(lambda match: table.get(normalize_word(match[0], language), match[0]), unicodedata.normalize("NFC", text))
