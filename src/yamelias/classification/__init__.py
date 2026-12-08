"""Classification stage with safe thread budgeting, leak-free evaluation, and verified predict."""

from yamelias.classification.pipeline import (
    ClassificationRunResult,
    DenseTransformer,
    build_cv_splitter,
    build_search_pipelines,
    run_classification,
)
from yamelias.classification.predict import (
    predict_file,
    predict_texts,
    verify_and_load_model,
)

__all__ = [
    "ClassificationRunResult",
    "DenseTransformer",
    "build_cv_splitter",
    "build_search_pipelines",
    "predict_file",
    "predict_texts",
    "run_classification",
    "verify_and_load_model",
]
