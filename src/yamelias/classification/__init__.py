"""Classification stage with safe thread budgeting, leak-free evaluation, and verified predict."""

from yamelias.classification.ensemble import (
    BaseCandidate,
    EnsembleTournamentResult,
    resolve_ensemble_sets,
    run_ensemble_tournament,
)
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
    "BaseCandidate",
    "ClassificationRunResult",
    "DenseTransformer",
    "EnsembleTournamentResult",
    "build_cv_splitter",
    "build_search_pipelines",
    "predict_file",
    "predict_texts",
    "resolve_ensemble_sets",
    "run_classification",
    "run_ensemble_tournament",
    "verify_and_load_model",
]
