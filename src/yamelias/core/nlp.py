"""Lazy, cached NLP model and corpus loaders (zero import-time side effects)."""

from __future__ import annotations

import re
from functools import lru_cache
from typing import Any

from yamelias.core.errors import StepExecutionError


def ensure_nltk_resource(resource_path: str, download_name: str) -> None:
    """Check local NLTK data cache before downloading a resource."""
    import nltk

    try:
        nltk.data.find(resource_path)
    except LookupError:
        nltk.download(download_name, quiet=True)


@lru_cache(maxsize=2)
def get_spacy_nlp(model_name: str = "en_core_web_sm", *, with_emoji: bool = True) -> Any:
    """Load a spaCy pipeline once per process and cache it."""
    import spacy
    from spacy.tokenizer import _get_regex_pattern

    try:
        nlp = spacy.load(model_name)
    except OSError as exc:
        raise StepExecutionError(
            code="YAM-RUN-016",
            origin=model_name,
            cause=f"The spaCy language model '{model_name}' is not installed.",
            hint=f"Run: python -m spacy download {model_name}",
        ) from exc
    re_token_match = _get_regex_pattern(nlp.Defaults.token_match)
    re_token_match = rf"({re_token_match}|#\S+|\w+-\w+)"
    nlp.tokenizer.token_match = re.compile(re_token_match).match

    if with_emoji and "emoji" not in nlp.pipe_names:
        try:
            nlp.add_pipe("emoji", first=True)
        except Exception:
            pass
    return nlp
