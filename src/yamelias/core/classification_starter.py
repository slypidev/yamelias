"""The classifiers to try when nobody chooses them, for `yamelias-classify` and for workflow jobs."""

from __future__ import annotations

from typing import Any

# What to try when nobody says: fast, and hard to beat on short texts.
CLASSIFICATION_STARTER: dict[str, Any] = {
    "models": {
        "lr": {
            "name": "Logistic Regression",
            "class": "LogisticRegression",
            "parameters": {"clf__C": [0.1, 0.3, 1.0, 3.0, 10.0]},
        },
        "nb": {
            "name": "Complement Naive Bayes",
            "class": "ComplementNB",
            "parameters": {"clf__alpha": [0.03, 0.1, 0.3, 1.0, 3.0]},
        },
    },
    "vectorizers": {
        "TfidfVectorizer": {"parameters": {"TfidfVectorizer__ngram_range": [[1, 1], [1, 2]]}},
    },
}


def with_starter(settings: dict[str, Any], starter: dict[str, Any] = CLASSIFICATION_STARTER) -> dict[str, Any]:
    """Return ``settings`` with the groups of ``starter`` that they leave out or empty."""
    return {**settings, **{name: value for name, value in starter.items() if settings.get(name) in (None, {})}}
