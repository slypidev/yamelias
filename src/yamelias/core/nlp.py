"""Lazy, cached NLP model and corpus loaders (zero import-time side effects)."""

from __future__ import annotations

import re
from functools import lru_cache
from typing import Any

from yamelias.core.errors import StepExecutionError


def ensure_nltk_resource(resource_path: str, download_name: str) -> None:
    """Check local NLTK data cache before downloading a resource, and verify it is present."""
    import nltk

    try:
        nltk.data.find(resource_path)
    except LookupError:
        nltk.download(download_name, quiet=True)
        nltk.data.find(resource_path)


def has_spacy_model(model_name: str) -> bool:
    try:
        import spacy
    except ImportError:
        return False
    return model_name in spacy.util.get_installed_models()


@lru_cache(maxsize=4)
def get_spacy_nlp(model_name: str, *, with_emoji: bool = True) -> Any:
    """Load a spaCy pipeline once per process and cache it."""
    import spacy
    from spacy.tokenizer import _get_regex_pattern

    try:
        # spaCy would also open a folder with this name: only installed models are accepted.
        if not has_spacy_model(model_name):
            raise OSError(f"no installed package is called '{model_name}'")
        nlp = spacy.load(model_name)
    except OSError as exc:
        raise StepExecutionError(
            code="YAM-RUN-016",
            origin=model_name,
            cause=f"The spaCy language model '{model_name}' is not installed.",
            hint=f"Run: python -m spacy download {model_name}",
        ) from exc
    own_pattern = _get_regex_pattern(nlp.Defaults.token_match)  # many languages have none
    patterns = [*([own_pattern] if own_pattern else []), r"#\S+", r"\w+-\w+"]
    nlp.tokenizer.token_match = re.compile(f"({'|'.join(patterns)})").match

    if with_emoji and "emoji" not in nlp.pipe_names:
        try:
            nlp.add_pipe("emoji", first=True)
        except Exception:
            pass
    return nlp
