"""Modular sklearn classification pipelines with safe CPU budgeting and ML invariants."""

from __future__ import annotations

import copy
import logging
import tempfile
import time
from dataclasses import dataclass, field
from difflib import get_close_matches
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.calibration import CalibratedClassifierCV
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import (
    AdaBoostClassifier,
    ExtraTreesClassifier,
    GradientBoostingClassifier,
    RandomForestClassifier,
)
from sklearn.feature_extraction.text import CountVectorizer, HashingVectorizer, TfidfVectorizer
from sklearn.linear_model import LogisticRegression, RidgeClassifier, SGDClassifier
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    get_scorer,
    precision_score,
    recall_score,
)
from sklearn.model_selection import (
    GridSearchCV,
    GroupKFold,
    KFold,
    LeaveOneOut,
    RandomizedSearchCV,
    RepeatedStratifiedKFold,
    StratifiedGroupKFold,
    StratifiedKFold,
    TimeSeriesSplit,
)
from sklearn.naive_bayes import BernoulliNB, ComplementNB, GaussianNB, MultinomialNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.svm import SVC, LinearSVC
from sklearn.tree import DecisionTreeClassifier

from yamelias.classification.ensemble import (
    BaseCandidate,
    EnsembleTournamentResult,
    run_ensemble_tournament,
)
from yamelias.classification.search import OptunaSearchRunner, build_halving_searcher
from yamelias.classification.vectorizers import SentenceTransformerVectorizer
from yamelias.core.benchmark import detect_hardware, resolve_backend_device
from yamelias.core.config import (
    ClassificationConfig,
    CVConfig,
    ModelSpecConfig,
    RuntimeConfig,
    SearchConfig,
    VectorizerSpecConfig,
)
from yamelias.core.errors import ConfigError, DataError, StepExecutionError
from yamelias.core.manifest import sha256_file
from yamelias.core.splitting import (
    SplitBundle,
    split_train_test_leak_free,
    split_train_test_temporal,
)


class DenseTransformer(BaseEstimator, TransformerMixin):
    """Convert sparse feature matrices into dense numpy arrays when a model requires it."""

    def fit(self, X: Any, y: Any = None) -> DenseTransformer:
        return self

    def transform(self, X: Any) -> Any:
        return X.toarray() if hasattr(X, "toarray") else X


@dataclass
class PipelineSpec:
    model_id: str
    model_name: str
    vectorizer_name: str
    pipeline: Pipeline
    param_grid: dict[str, list[Any]]

    @property
    def slug(self) -> str:
        """Name of the model's file."""
        return f"{self.vectorizer_name}_{self.model_id}".replace(" ", "_")


@dataclass
class ClassificationRunResult:
    results_df: pd.DataFrame
    model_artifacts: dict[str, dict[str, str]] = field(default_factory=dict)
    failures_df: pd.DataFrame = field(default_factory=pd.DataFrame)
    label_classes: list[str] = field(default_factory=list)
    best_model_slug: str | None = None
    best_confusion_matrix: list[list[int]] | None = None
    confusion_matrices: dict[str, list[list[int]]] = field(default_factory=dict)
    dropped_classes: dict[str, int] = field(default_factory=dict)
    ensemble_result: EnsembleTournamentResult | None = None

    def saved_models(self) -> dict[str, dict[str, str]]:
        """Return the path and SHA-256 of every model, under the name it has in ``manifest.json``."""
        models = {f"model:{slug}": info for slug, info in self.model_artifacts.items()}
        if self.ensemble_result is not None:
            models |= {f"ensemble:{slug}": info for slug, info in self.ensemble_result.model_artifacts.items()}
        return models


VECTORIZER_MAP: dict[str, Any] = {
    "TfidfVectorizer": TfidfVectorizer,
    "CountVectorizer": CountVectorizer,
    "HashingVectorizer": lambda: HashingVectorizer(alternate_sign=False),
    "SentenceTransformerVectorizer": SentenceTransformerVectorizer,
}

CV_MAP: dict[str, tuple[type[Any], bool]] = {
    # (splitter_class, accepts_random_state_when_shuffled)
    "stratified_kfold": (StratifiedKFold, True),
    "kfold": (KFold, True),
    "repeated_stratified_kfold": (RepeatedStratifiedKFold, True),
    "stratified_group_kfold": (StratifiedGroupKFold, True),
    "group_kfold": (GroupKFold, False),
    "leave_one_out": (LeaveOneOut, False),
    "time_series_split": (TimeSeriesSplit, False),
}


def _make_model(
    class_name: str,
    *,
    num_classes: int,
    random_state: int,
    device: str = "cpu",
) -> BaseEstimator:
    """Instantiate a classifier with safe single-thread defaults to prevent oversubscription."""
    if class_name == "XGBClassifier":
        from xgboost import XGBClassifier

        objective = "binary:logistic" if num_classes <= 2 else "multi:softprob"
        eval_metric = "logloss" if num_classes <= 2 else "mlogloss"
        xgb_kwargs: dict[str, Any] = {
            "objective": objective,
            "n_jobs": 1,
            "random_state": random_state,
            "eval_metric": eval_metric,
            "tree_method": "hist",
        }
        if device == "cuda":
            xgb_kwargs["device"] = "cuda"
        return XGBClassifier(**xgb_kwargs)
    if class_name == "LGBMClassifier":
        from lightgbm import LGBMClassifier

        return LGBMClassifier(n_jobs=1, random_state=random_state, verbose=-1)

    registry: dict[str, Any] = {
        "KNeighborsClassifier": lambda: KNeighborsClassifier(n_jobs=1),
        "SVC": lambda: SVC(random_state=random_state),
        "LinearSVC": lambda: LinearSVC(random_state=random_state),
        "CalibratedClassifierCV": lambda: CalibratedClassifierCV(
            estimator=LinearSVC(random_state=random_state),
            cv=3,
        ),
        "DecisionTreeClassifier": lambda: DecisionTreeClassifier(random_state=random_state),
        "RandomForestClassifier": lambda: RandomForestClassifier(n_jobs=1, random_state=random_state),
        "ExtraTreesClassifier": lambda: ExtraTreesClassifier(n_jobs=1, random_state=random_state),
        "GradientBoostingClassifier": lambda: GradientBoostingClassifier(random_state=random_state),
        "AdaBoostClassifier": lambda: AdaBoostClassifier(random_state=random_state),
        "LogisticRegression": lambda: LogisticRegression(random_state=random_state),
        "RidgeClassifier": lambda: RidgeClassifier(random_state=random_state),
        "SGDClassifier": lambda: SGDClassifier(random_state=random_state),
        "MultinomialNB": lambda: MultinomialNB(),
        "BernoulliNB": lambda: BernoulliNB(),
        "ComplementNB": lambda: ComplementNB(),
        "GaussianNB": lambda: GaussianNB(),
        "MLPClassifier": lambda: MLPClassifier(random_state=random_state),
        "DummyClassifier": lambda: DummyClassifier(random_state=random_state),
    }
    factory = registry.get(class_name)
    if factory is None:
        raise ConfigError(
            code="YAM-CFG-007",
            origin=f"classification.models.{class_name}",
            cause=f"Unknown classifier class '{class_name}'.",
            hint=f"Supported classifiers: {', '.join(sorted(registry))}, XGBClassifier, LGBMClassifier.",
        )
    return factory()


def build_cv_splitter(cv_cfg: CVConfig, *, random_state: int) -> Any:
    """Instantiate a cross-validation splitter without illegal random_state injection."""
    entry = CV_MAP.get(cv_cfg.method)
    if entry is None:
        raise ConfigError(
            code="YAM-CFG-008",
            origin="classification.cv.method",
            cause=f"Unknown CV method '{cv_cfg.method}'.",
            hint=f"Supported CV methods: {', '.join(sorted(CV_MAP))}.",
        )
    cls, supports_rs = entry
    kwargs = copy.deepcopy(cv_cfg.parameters)
    if cls in (GroupKFold, LeaveOneOut, TimeSeriesSplit, RepeatedStratifiedKFold):
        kwargs.pop("shuffle", None)
    if cls is LeaveOneOut:
        kwargs.pop("n_splits", None)
    if supports_rs:
        if cls is RepeatedStratifiedKFold:
            kwargs.setdefault("random_state", random_state)
        elif kwargs.get("shuffle", False) is True:
            kwargs.setdefault("random_state", random_state)
        else:
            kwargs.pop("random_state", None)
    else:
        kwargs.pop("random_state", None)
    return cls(**kwargs)


def _normalize_param_grid(raw_params: dict[str, list[Any]]) -> dict[str, list[Any]]:
    """Deep-copy parameters and convert any ``*__ngram_range`` list pairs into tuples."""
    normalized = copy.deepcopy(raw_params)
    for key, values in list(normalized.items()):
        if key.endswith("__ngram_range") and isinstance(values, list):
            normalized[key] = [
                tuple(item) if isinstance(item, list) else item for item in values
            ]
    return normalized


def _spec_uses_gpu_or_st(spec: PipelineSpec) -> bool:
    """Return True when a pipeline uses SentenceTransformers or a CUDA classifier (avoid fork/loky contention)."""
    if spec.vectorizer_name == "SentenceTransformerVectorizer":
        return True
    clf = spec.pipeline.named_steps.get("clf") if hasattr(spec.pipeline, "named_steps") else None
    if clf is not None and getattr(clf, "device", None) == "cuda":
        return True
    return False


def build_search_pipelines(
    *,
    models: dict[str, ModelSpecConfig],
    vectorizers: dict[str, VectorizerSpecConfig],
    num_classes: int,
    random_state: int,
    device: str = "cpu",
    torch_device: str | None = None,
    xgboost_device: str | None = None,
    memory: Any = None,
) -> list[PipelineSpec]:
    """Build vectorizer x model sklearn Pipelines without mutating caller configs."""
    eff_torch_device = torch_device if torch_device is not None else device
    eff_xgb_device = xgboost_device if xgboost_device is not None else device
    specs: list[PipelineSpec] = []
    for vec_name, vec_cfg in vectorizers.items():
        vec_cls = VECTORIZER_MAP.get(vec_name)
        if vec_cls is None:
            raise ConfigError(
                code="YAM-CFG-009",
                origin=f"classification.vectorizers.{vec_name}",
                cause=f"Unknown vectorizer '{vec_name}'.",
                hint=f"Supported vectorizers: {', '.join(sorted(VECTORIZER_MAP))}.",
            )
        vec_params = _normalize_param_grid(vec_cfg.parameters)
        for model_id, model_cfg in models.items():
            if model_id in vec_cfg.incompatible_models:
                continue
            if vec_name == "SentenceTransformerVectorizer" and eff_torch_device == "cuda":
                vec_instance = SentenceTransformerVectorizer(device="cuda")
            elif vec_name == "CountVectorizer" and model_cfg.class_name == "LGBMClassifier":
                # LightGBM requires float32/float64 CSR matrices; CountVectorizer defaults to int64.
                vec_instance = CountVectorizer(dtype=np.float32)
            else:
                vec_instance = vec_cls()
            steps: list[tuple[str, Any]] = [(vec_name, vec_instance)]
            if model_id in vec_cfg.needs_dense:
                steps.append(("to_dense", DenseTransformer()))
            steps.append(
                (
                    "clf",
                    _make_model(
                        model_cfg.class_name,
                        num_classes=num_classes,
                        random_state=random_state,
                        device=eff_xgb_device,
                    ),
                )
            )
            param_grid = {**vec_params, **_normalize_param_grid(model_cfg.parameters)}
            spec_memory = memory
            if spec_memory is not None:
                try:
                    joblib.hash((steps, param_grid))
                except Exception:
                    logging.getLogger(__name__).warning(
                        "Disabling pipeline cache for '%s_%s' because one or more steps or params are not picklable.",
                        vec_name,
                        model_id,
                    )
                    spec_memory = None
            specs.append(
                PipelineSpec(
                    model_id=model_id,
                    model_name=model_cfg.name,
                    vectorizer_name=vec_name,
                    pipeline=Pipeline(steps, memory=spec_memory),
                    param_grid=param_grid,
                )
            )
    return specs


@dataclass(frozen=True)
class ClassificationPlan:
    """Everything that is decided before training."""

    split: SplitBundle
    specs: list[PipelineSpec]
    cv_splitter: Any
    groups: np.ndarray | None = None


def plan_classification(
    df: pd.DataFrame, config: ClassificationConfig, runtime: RuntimeConfig, *, memory: Any = None
) -> ClassificationPlan:
    """Split the data and prepare every model, or explain why they do not fit together. Trains nothing."""
    split = _split_corpus(df, config, runtime.random_state)
    hw = detect_hardware(runtime.device, probe_gpu=(runtime.device != "cpu"))
    specs = build_search_pipelines(
        models=config.models,
        vectorizers=config.vectorizers,
        num_classes=len(split.label_encoder.classes_),
        random_state=runtime.random_state,
        torch_device=resolve_backend_device(runtime.device, backend="torch", hardware=hw),
        xgboost_device=resolve_backend_device(runtime.device, backend="xgboost", hardware=hw),
        memory=memory,
    )
    if not specs:
        raise StepExecutionError(
            code="YAM-RUN-003",
            origin="classification",
            cause="No compatible vectorizer/model pairs were configured.",
        )
    for spec in specs:
        _check_param_names(spec)
    try:
        groups = _cv_groups(split, config.cv)
        cv_splitter = build_cv_splitter(config.cv, random_state=runtime.random_state)
        next(iter(cv_splitter.split(split.x_train, split.y_train, groups)))
    except (TypeError, ValueError) as exc:
        raise DataError(
            code="YAM-DAT-005",
            origin="classification.cv",
            cause=f"The training rows cannot be divided for cross-validation: {exc}",
            hint="Check cv.parameters: lower n_splits, or add more rows of each label.",
        ) from exc
    try:
        for spec in specs:
            searcher = _build_searcher(spec, config, runtime, cv_splitter)
            if isinstance(searcher, BaseEstimator):
                searcher._validate_params()
        _check_scoring(config.search)
    except (TypeError, ValueError) as exc:
        raise ConfigError(
            code="YAM-CFG-013", origin="classification.search.parameters", cause=str(exc).splitlines()[0]
        ) from exc
    return ClassificationPlan(split, specs, cv_splitter, groups)


def _split_corpus(df: pd.DataFrame, config: ClassificationConfig, random_state: int) -> SplitBundle:
    if config.split.strategy == "temporal":
        return split_train_test_temporal(
            df,
            title_column=config.title_column,
            content_column=config.content_column,
            label_column=config.label_column,
            date_column=config.split.date_column,
            cutoff_date=config.split.cutoff_date,
            test_size=config.test_size,
            missing_date_policy=config.split.missing_date_policy,
            random_state=random_state,
            balance_scope=config.balance_scope,
            balance_strategy=config.balance_strategy,
            min_class_samples=config.min_class_samples,
            max_elements=config.elements,
        )
    return split_train_test_leak_free(
        df,
        title_column=config.title_column,
        content_column=config.content_column,
        label_column=config.label_column,
        test_size=config.test_size,
        random_state=random_state,
        balance_scope=config.balance_scope,
        balance_strategy=config.balance_strategy,
        min_class_samples=config.min_class_samples,
        max_elements=config.elements,
    )


def _check_scoring(search: SearchConfig) -> None:
    """Raise ``ValueError`` when a metric does not exist, or no metric chooses the best model."""
    scoring, refit = search.parameters.get("scoring"), search.parameters.get("refit", True)
    several = isinstance(scoring, (dict, list)) and search.method != "optuna"
    for metric in (scoring.values() if isinstance(scoring, dict) else scoring) if several else [scoring]:
        get_scorer(metric)
    if (several and refit not in scoring) or not refit:
        raise ValueError("'refit' must name the metric that chooses the best model.")


def _check_param_names(spec: PipelineSpec) -> None:
    empty = sorted(name for name, values in spec.param_grid.items() if not values)
    if empty:
        raise ConfigError(
            code="YAM-CFG-013",
            origin=f"{spec.vectorizer_name} + {spec.model_id}",
            cause=f"No values to try for: {', '.join(empty)}.",
        )
    valid = spec.pipeline.get_params()
    unknown = sorted(set(spec.param_grid) - set(valid))
    if unknown:
        close = get_close_matches(unknown[0], valid, n=1)
        raise ConfigError(
            code="YAM-CFG-013",
            origin=f"{spec.vectorizer_name} + {spec.model_id}",
            cause=f"Unknown parameter(s): {', '.join(unknown)}.",
            hint=(f"Did you mean '{close[0]}'? " if close else "")
            + "Model parameters start with 'clf__', and vectorizer parameters with its name and '__'.",
        )


def _cv_groups(split: SplitBundle, cv: CVConfig) -> np.ndarray | None:
    """Return the group of each training row when the CV method needs one."""
    if cv.method not in {"group_kfold", "stratified_group_kfold"}:
        return None
    if split.train_groups is None:
        raise DataError(
            code="YAM-DAT-005",
            origin="classification.cv",
            cause=f"CV method '{cv.method}' requires a 'source_dataset' column for groups.",
            hint="Run preprocessing so 'source_dataset' is populated, or choose a non-grouped CV method.",
        )
    unique_groups = len(set(split.train_groups.tolist()))
    n_splits = int(cv.parameters.get("n_splits", 5))
    if unique_groups < n_splits:
        raise DataError(
            code="YAM-DAT-005",
            origin="classification.cv",
            cause=f"CV method '{cv.method}' needs at least {n_splits} groups; found {unique_groups}.",
            hint="Lower cv.parameters.n_splits or include more source datasets.",
        )
    return split.train_groups


def _build_searcher(
    spec: PipelineSpec, config: ClassificationConfig, runtime: RuntimeConfig, cv_splitter: Any
) -> Any:
    requested_jobs = int(config.search.parameters.get("n_jobs", runtime.n_jobs))
    n_jobs = runtime.n_jobs if requested_jobs < 1 else min(requested_jobs, runtime.n_jobs)
    search_kwargs = copy.deepcopy(config.search.parameters)
    search_kwargs["n_jobs"] = 1 if _spec_uses_gpu_or_st(spec) else n_jobs
    search_kwargs.setdefault("scoring", "f1_macro")

    if config.search.method == "randomized":
        search_kwargs.setdefault("random_state", runtime.random_state)
        return RandomizedSearchCV(
            estimator=spec.pipeline,
            param_distributions=spec.param_grid,
            cv=cv_splitter,
            **search_kwargs,
        )
    if config.search.method in {"halving_grid", "halving_random"}:
        return build_halving_searcher(
            config.search.method,
            estimator=spec.pipeline,
            param_grid=spec.param_grid,
            cv=cv_splitter,
            search_kwargs=search_kwargs,
            random_state=runtime.random_state,
        )
    if config.search.method == "optuna":
        optuna_kwargs = copy.deepcopy(config.search.parameters)
        return OptunaSearchRunner(
            estimator=spec.pipeline,
            param_grid=spec.param_grid,
            cv=cv_splitter,
            scoring=optuna_kwargs.get("scoring"),
            n_trials=int(optuna_kwargs.get("n_trials", optuna_kwargs.get("n_iter", 10))),
            pruner=str(optuna_kwargs.get("pruner", "median")),
            random_state=int(optuna_kwargs.get("random_state", runtime.random_state)),
            timeout=optuna_kwargs.get("timeout"),
        )
    search_kwargs.pop("n_iter", None)
    search_kwargs.pop("random_state", None)
    return GridSearchCV(
        estimator=spec.pipeline,
        param_grid=spec.param_grid,
        cv=cv_splitter,
        **search_kwargs,
    )


def run_classification(
    df: pd.DataFrame,
    config: ClassificationConfig,
    runtime: RuntimeConfig,
    *,
    output_dir: str | Path,
) -> ClassificationRunResult:
    """Run leak-free classification search, persist models + SHA-256 + results.csv."""
    cache_tmp_dir: tempfile.TemporaryDirectory[str] | None = None
    pipe_memory: Any = None
    if runtime.cache_pipelines:
        cache_tmp_dir = tempfile.TemporaryDirectory(
            prefix="yamelias_pipe_cache_",
            ignore_cleanup_errors=True,
        )
        pipe_memory = joblib.Memory(location=cache_tmp_dir.name, verbose=0)

    try:
        plan = plan_classification(df, config, runtime, memory=pipe_memory)
        split, cv_splitter = plan.split, plan.cv_splitter
        fit_kwargs = {} if plan.groups is None else {"groups": plan.groups}

        out_path = Path(output_dir)
        out_path.mkdir(parents=True, exist_ok=True)

        records: list[dict[str, Any]] = []
        artifacts: dict[str, dict[str, str]] = {}
        failure_rows: list[dict[str, Any]] = []
        confusion_matrices: dict[str, list[list[int]]] = {}
        base_candidates: list[BaseCandidate] = []
        label_indices = list(range(len(split.label_encoder.classes_)))

        for spec in plan.specs:
            searcher = _build_searcher(spec, config, runtime, cv_splitter)
            t0 = time.perf_counter()
            searcher.fit(split.x_train, split.y_train, **fit_kwargs)
            elapsed = round(time.perf_counter() - t0, 4)

            best_model = searcher.best_estimator_
            if hasattr(best_model, "memory"):
                best_model.memory = None
            clf_step = (
                best_model.named_steps.get("clf")
                if hasattr(best_model, "named_steps")
                else None
            )
            if clf_step is not None and type(clf_step).__name__ == "XGBClassifier":
                if getattr(clf_step, "device", None) == "cuda":
                    try:
                        clf_step.set_params(device="cpu")
                    except Exception:
                        pass

            y_train_pred = best_model.predict(split.x_train)
            t_pred = time.perf_counter()
            y_pred = best_model.predict(split.x_test)
            pred_elapsed = max(time.perf_counter() - t_pred, 1e-6)
            n_test_docs = max(1, len(split.x_test))
            pred_docs_per_sec = round(n_test_docs / pred_elapsed, 2)
            pred_ms_per_doc = round((pred_elapsed / n_test_docs) * 1000.0, 4)

            train_f1 = round(float(f1_score(split.y_train, y_train_pred, average="macro", zero_division=0)), 6)
            test_f1 = round(float(f1_score(split.y_test, y_pred, average="macro", zero_division=0)), 6)

            slug = spec.slug
            confusion_matrices[slug] = [
                [int(v) for v in row]
                for row in confusion_matrix(split.y_test, y_pred, labels=label_indices).tolist()
            ]
            model_file = out_path / f"{slug}.joblib"
            joblib.dump(best_model, model_file)
            model_size_mb = round(model_file.stat().st_size / (1024 * 1024), 4)
            artifacts[slug] = {
                "path": str(model_file),
                "sha256": sha256_file(model_file),
            }
            base_candidates.append(
                BaseCandidate(
                    slug=slug,
                    model_id=spec.model_id,
                    model_name=spec.model_name,
                    vectorizer=spec.vectorizer_name,
                    cv_best_score=round(float(searcher.best_score_), 6),
                    test_f1_macro=test_f1,
                    estimator=best_model,
                )
            )

            records.append(
                {
                    "model_id": spec.model_id,
                    "model_name": spec.model_name,
                    "vectorizer": spec.vectorizer_name,
                    "cv_best_score": round(float(searcher.best_score_), 6),
                    "train_f1_macro": train_f1,
                    "test_accuracy": round(float(accuracy_score(split.y_test, y_pred)), 6),
                    "test_precision_macro": round(
                        float(precision_score(split.y_test, y_pred, average="macro", zero_division=0)),
                        6,
                    ),
                    "test_recall_macro": round(
                        float(recall_score(split.y_test, y_pred, average="macro", zero_division=0)),
                        6,
                    ),
                    "test_f1_macro": test_f1,
                    "f1_gap": round(test_f1 - train_f1, 6),
                    "fit_seconds": elapsed,
                    "predict_seconds": round(pred_elapsed, 6),
                    "predict_docs_per_sec": pred_docs_per_sec,
                    "predict_ms_per_doc": pred_ms_per_doc,
                    "model_size_mb": model_size_mb,
                    "best_params": str(searcher.best_params_),
                }
            )

            # Record misclassified test samples for failure analysis reports.
            y_true_labels = split.label_encoder.inverse_transform(split.y_test)
            y_pred_labels = split.label_encoder.inverse_transform(y_pred)
            for text, true_lbl, pred_lbl in zip(split.x_test.tolist(), y_true_labels, y_pred_labels):
                if true_lbl != pred_lbl:
                    failure_rows.append(
                        {
                            "model": slug,
                            "true_label": str(true_lbl),
                            "predicted_label": str(pred_lbl),
                            "text": text,
                        }
                    )
    finally:
        if cache_tmp_dir is not None:
            cache_tmp_dir.cleanup()

    results_df = (
        pd.DataFrame(records).sort_values(by="test_f1_macro", ascending=False).reset_index(drop=True)
        if records
        else pd.DataFrame()
    )
    results_df.to_csv(out_path / "results.csv", index=False, encoding="utf-8")
    failures_df = pd.DataFrame(failure_rows)
    ordered_cms: dict[str, list[list[int]]] = {}
    best_slug: str | None = None
    if not results_df.empty:
        for _, row in results_df.iterrows():
            s = f"{row['vectorizer']}_{row['model_id']}".replace(" ", "_")
            if s in confusion_matrices:
                ordered_cms[s] = confusion_matrices[s]
        top = results_df.iloc[0]
        best_slug = f"{top['vectorizer']}_{top['model_id']}".replace(" ", "_")

    ensemble_result: EnsembleTournamentResult | None = None
    if config.ensembles.enabled and base_candidates:
        scoring = str(config.search.parameters.get("scoring", "f1_macro"))
        ensemble_result = run_ensemble_tournament(
            base_candidates,
            split,
            config=config.ensembles,
            cv_splitter=cv_splitter,
            scoring=scoring,
            runtime=runtime,
            output_dir=out_path / "ensembles",
            groups=plan.groups,
        )

    return ClassificationRunResult(
        results_df=results_df,
        model_artifacts=artifacts,
        failures_df=failures_df,
        label_classes=split.label_encoder.classes_.tolist(),
        best_model_slug=best_slug,
        best_confusion_matrix=ordered_cms.get(best_slug) if best_slug else None,
        confusion_matrices=ordered_cms,
        dropped_classes=split.dropped_classes,
        ensemble_result=ensemble_result,
    )
