"""What the cleaning will do with the language of a dataset, told before any text is cleaned."""

from __future__ import annotations

import logging
from collections.abc import Iterator
from typing import Any

from yamelias.core.config import DatasetEntryConfig
from yamelias.core.language import get_language, normalize_words
from yamelias.preprocessing import transforms as tx
from yamelias.preprocessing.language import has_detector

_LOGGER = logging.getLogger(__name__)


def plan_language(entry: DatasetEntryConfig, *, detect_language: bool = True) -> dict[str, Any]:
    """Return what will be used for the language of a dataset. Warn about what does not suit it.

    Raises when something that was asked for with ``true`` cannot work.
    """
    config = entry.config
    language = get_language(config.language)
    stopwords = tx.stopwords_to_remove(config, entry.variables.stopwords)
    filters = detect_language and tx.filters_language(config)
    for warning in _warnings(entry, stopwords=bool(stopwords), filters=filters or not detect_language):
        _LOGGER.warning("%s: %s", entry.file, warning)

    contractions = tx.chosen(config, "fix_contractions")
    if contractions == "auto":
        contractions = language.contractions
    return {
        "code": language.code,
        "name": language.name,
        "stopwords_removed": len(stopwords),
        "negations_kept": sorted(tx.negations_to_keep(config)) if tx.chosen(config, "remove_stopwords") is not False else [],
        "contractions": "yours" if isinstance(contractions, dict) else "English" if contractions else "none",
        "other_languages_dropped": filters and has_detector(config.language_detector),
    }


def _warnings(entry: DatasetEntryConfig, *, stopwords: bool, filters: bool) -> Iterator[str]:
    config = entry.config
    language = get_language(config.language)
    remove = tx.chosen(config, "remove_stopwords")
    contractions = tx.chosen(config, "fix_contractions")

    if not language.spaces and (stopwords or contractions not in (False, "auto")):
        yield (
            f"{language} is written without spaces between words, so stopwords and contractions "
            "are only found where the texts do have spaces."
        )
    elif remove == "auto" and not tx.has_own_stopwords(language):
        result = "only your own stopwords are" if config.custom_stopwords and entry.variables.stopwords else "none are"
        yield f"There is no stopword list that works for {language}, so {result} removed. Add one with remove_stopwords: [word, word]."

    if isinstance(remove, list):
        if saved := normalize_words(tuple(remove), language.code) & tx.negations_to_keep(config):
            yield f"keep_negations keeps these words of your stopword list: {', '.join(sorted(saved))}."
    elif remove and tx.has_own_stopwords(language) and not language.negations and config.keep_negations == "auto":
        yield (
            f"There is no list of negations for {language}, so its stopword list may remove words such as 'not'. "
            "Add them with keep_negations: [word, word]."
        )

    if contractions is True and not language.contractions:
        yield (
            f"fix_contractions: true expands English contractions, which can change correct words in {language}. "
            "Use auto, or your own, as in fix_contractions: {short: long}."
        )
    if not filters and tx.chosen(config, "filter_language") is not False:
        yield f"The language detector does not know {language}, so texts in other languages are kept."
