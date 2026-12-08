"""Classification stage with safe thread budgeting and leak-free evaluation."""

from yamelias.classification.pipeline import (
    ClassificationRunResult,
    DenseTransformer,
    build_cv_splitter,
    build_search_pipelines,
    run_classification,
)

__all__ = [
    "ClassificationRunResult",
    "DenseTransformer",
    "build_cv_splitter",
    "build_search_pipelines",
    "run_classification",
]
