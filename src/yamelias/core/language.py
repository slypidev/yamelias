"""What each language has for cleaning texts. The data is in ``languages.yml``.

Any step can use this module: ``get_language("es")`` tells what there is, and the other functions load it.
"""

from __future__ import annotations

import re
import sys
import unicodedata
from collections.abc import Iterable, Mapping
from dataclasses import asdict, dataclass
from functools import lru_cache
from importlib.resources import files
from typing import Any

import yaml

from yamelias.core.errors import DataError
from yamelias.core.nlp import ensure_nltk_resource

DEFAULT_LANGUAGE = "en"
_CODE_RE = re.compile(r"[a-z]{2,3}")


@dataclass(frozen=True)
class Language:
    code: str
    name: str
    stopwords: str | None = None
    negations: tuple[str, ...] = ()
    contractions: bool = False
    ascii_only: bool = False
    spaces: bool = True
    spacy_model: str | None = None

    def __str__(self) -> str:
        return self.code if self.name == self.code else f"{self.name} ({self.code})"


@lru_cache(maxsize=1)
def known_languages() -> Mapping[str, Language]:
    data = yaml.safe_load(files("yamelias.core").joinpath("languages.yml").read_text(encoding="utf-8"))
    return {
        code: Language(code, **{**entry, "negations": tuple(entry.get("negations", ()))})
        for code, entry in data.items()
    }


def get_language(code: str) -> Language:
    """Return what there is for a language. One that is not in the file has nothing of its own."""
    return known_languages().get(code) or Language(code, name=code)


def main_code(code: str) -> str:
    """Leave out the region: ``pt-BR`` and ``zh_cn`` are ``pt`` and ``zh``."""
    return re.split("[-_]", code.strip().lower(), maxsplit=1)[0]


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


def straighten_apostrophes(text: str) -> str:
    return text.replace("\u2019", "'").replace("\u2018", "'").replace("\u02bc", "'")


def normalize_word(word: object) -> str:
    """Write a word as it is compared: lowercase, and with accents and apostrophes in one single form."""
    return straighten_apostrophes(unicodedata.normalize("NFC", str(word))).strip().lower()


def normalize_words(words: Iterable[object]) -> frozenset[str]:
    return frozenset(filter(None, map(normalize_word, words)))


@lru_cache(maxsize=1)
def word_characters() -> str:
    """The inside of a regex ``[...]`` for letters in any script. ``\\w`` leaves out the vowel signs of Hindi or Thai."""
    marks = (chr(code) for code in range(sys.maxunicode + 1) if unicodedata.category(chr(code)) in ("Mn", "Mc"))
    return r"\w" + "".join(marks)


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

        return normalize_words(stopwords.words(language.stopwords))
    except (LookupError, OSError) as exc:  # no lists at all, or old ones without this language
        raise DataError(
            code="YAM-DAT-009",
            origin="stopwords",
            cause=f"The {language.name} stopword list is not installed and could not be downloaded.",
            hint="Go online and run: python -m nltk.downloader stopwords. Or set remove_stopwords to false.",
        ) from exc


def expand_english_contractions(text: str) -> str:
    try:
        import contractions

        return contractions.fix(text)
    except Exception:
        return text


@lru_cache(maxsize=16)
def _contractions_pattern(keys: tuple[str, ...]) -> re.Pattern[str]:
    letter = f"[{word_characters()}]"

    def whole_word(key: str) -> str:
        # A key such as l' ends in the middle of a word, so only its other side needs a limit.
        start = f"(?<!{letter})" if re.match(letter, key) else ""
        end = f"(?!{letter})" if re.match(letter, key[-1]) else ""
        return f"{start}{re.escape(key)}{end}"

    return re.compile("|".join(map(whole_word, sorted(keys, key=len, reverse=True))), re.IGNORECASE)


def expand_contractions(text: str, replacements: Mapping[str, str]) -> str:
    """Replace whole words with the ones given, such as ``{pa: para}``."""
    if not replacements:
        return text
    table = {normalize_word(key): value for key, value in replacements.items()}
    return _contractions_pattern(tuple(table)).sub(lambda match: table.get(match[0].lower(), match[0]), text)
