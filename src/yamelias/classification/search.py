"""Hyperparameter search builders: HalvingGrid/RandomSearchCV and Optuna TPE + pruning."""

from __future__ import annotations

import copy
from typing import Any

import numpy as np
from sklearn.base import BaseEstimator, clone
from sklearn.metrics import get_scorer

from yamelias.core.errors import StepExecutionError


def _is_optuna_primitive(value: Any) -> bool:
    return value is None or isinstance(value, (bool, int, float, str))


def _suggest_from_candidates(trial: Any, name: str, candidates: list[Any]) -> Any:
    if not candidates:
        raise StepExecutionError(
            code="YAM-RUN-007",
            origin=f"classification.search.optuna.{name}",
            cause=f"Parameter '{name}' has an empty candidate list.",
        )
    if len(candidates) == 1:
        return candidates[0]
    if all(_is_optuna_primitive(v) for v in candidates):
        return trial.suggest_categorical(name, candidates)
    # Non-primitive candidates (e.g. ngram_range tuples) are indexed cleanly to avoid Optuna warnings.
    idx = int(trial.suggest_int(f"{name}__idx", 0, len(candidates) - 1))
    return candidates[idx]


class OptunaSearchRunner:
    """Sklearn-compatible Optuna TPE hyperparameter search with mid-CV pruning."""

    def __init__(
        self,
        estimator: BaseEstimator,
        param_grid: dict[str, list[Any]],
        *,
        cv: Any,
        scoring: str | None = "f1_macro",
        n_trials: int = 10,
        pruner: str = "median",
        random_state: int = 42,
        timeout: float | None = None,
        optuna_module: Any | None = None,
    ) -> None:
        self.estimator = estimator
        self.param_grid = copy.deepcopy(param_grid)
        self.cv = cv
        self.scoring = scoring or "f1_macro"
        self.n_trials = max(1, int(n_trials))
        self.pruner = pruner
        self.random_state = random_state
        self.timeout = None if timeout is None else float(timeout)
        self._optuna_module = optuna_module

        self.best_estimator_: BaseEstimator | None = None
        self.best_score_: float = float("-inf")
        self.best_params_: dict[str, Any] = {}
        self.trials_: list[dict[str, Any]] = []

    def _load_optuna(self) -> Any:
        if self._optuna_module is not None:
            return self._optuna_module
        try:
            import optuna
        except ImportError as exc:
            raise StepExecutionError(
                code="YAM-RUN-007",
                origin="classification.search.optuna",
                cause="Optional dependency 'optuna' is not installed.",
                hint="Install Optuna support with: pip install 'yamelias[optuna]'",
            ) from exc
        return optuna

    def _build_pruner(self, optuna: Any) -> Any:
        name = str(self.pruner).lower()
        if name == "hyperband" and hasattr(optuna.pruners, "HyperbandPruner"):
            return optuna.pruners.HyperbandPruner()
        if name == "none" and hasattr(optuna.pruners, "NopPruner"):
            return optuna.pruners.NopPruner()
        if hasattr(optuna.pruners, "MedianPruner"):
            return optuna.pruners.MedianPruner(n_startup_trials=2, n_warmup_steps=1)
        return None

    def fit(self, X: Any, y: Any, *, groups: Any = None) -> OptunaSearchRunner:
        optuna = self._load_optuna()
        scorer = get_scorer(self.scoring)
        splits = list(self.cv.split(X, y, groups))
        if not splits:
            raise StepExecutionError(
                code="YAM-RUN-007",
                origin="classification.search.optuna",
                cause="CV splitter produced zero folds.",
            )

        x_is_pandas = hasattr(X, "iloc")
        y_arr = np.asarray(y)

        sampler = optuna.samplers.TPESampler(seed=self.random_state)
        pruner_obj = self._build_pruner(optuna)
        study = optuna.create_study(direction="maximize", sampler=sampler, pruner=pruner_obj)

        recorded_params: dict[int, dict[str, Any]] = {}

        def objective(trial: Any) -> float:
            params = {
                key: _suggest_from_candidates(trial, key, list(values))
                for key, values in self.param_grid.items()
            }
            recorded_params[trial.number] = params

            fold_scores: list[float] = []
            for step_idx, (train_idx, val_idx) in enumerate(splits):
                x_tr = X.iloc[train_idx] if x_is_pandas else X[train_idx]
                x_va = X.iloc[val_idx] if x_is_pandas else X[val_idx]
                y_tr = y_arr[train_idx]
                y_va = y_arr[val_idx]

                est = clone(self.estimator)
                if params:
                    est.set_params(**params)
                est.fit(x_tr, y_tr)
                score = float(scorer(est, x_va, y_va))
                fold_scores.append(score)

                running_mean = float(np.mean(fold_scores))
                trial.report(running_mean, step=step_idx)
                if trial.should_prune():
                    raise optuna.TrialPruned()

            mean_score = float(np.mean(fold_scores))
            self.trials_.append({"trial": trial.number, "score": mean_score, "params": params})
            return mean_score

        study.optimize(objective, n_trials=self.n_trials, timeout=self.timeout)

        try:
            best_trial = study.best_trial
        except ValueError as exc:
            raise StepExecutionError(
                code="YAM-RUN-007",
                origin="classification.search.optuna",
                cause=f"Optuna study finished with no completed trials: {exc}",
                hint="Increase n_trials, relax pruner settings, or inspect parameter grid compatibility.",
            ) from exc
        self.best_score_ = float(best_trial.value)
        self.best_params_ = copy.deepcopy(recorded_params.get(best_trial.number, {}))

        refit_est = clone(self.estimator)
        if self.best_params_:
            refit_est.set_params(**self.best_params_)
        refit_est.fit(X, y_arr)
        self.best_estimator_ = refit_est
        return self


def build_halving_searcher(
    method: str,
    *,
    estimator: BaseEstimator,
    param_grid: dict[str, list[Any]],
    cv: Any,
    search_kwargs: dict[str, Any],
    random_state: int,
) -> Any:
    """Lazily enable and instantiate sklearn HalvingGridSearchCV or HalvingRandomSearchCV."""
    from sklearn.experimental import enable_halving_search_cv  # noqa: F401
    from sklearn.model_selection import HalvingGridSearchCV, HalvingRandomSearchCV

    kwargs = copy.deepcopy(search_kwargs)
    kwargs.setdefault("random_state", random_state)
    if float(kwargs.setdefault("factor", 2)) <= 1:
        raise ValueError("The 'factor' of a halving search must be greater than 1.")

    if method == "halving_grid":
        kwargs.pop("n_iter", None)
        kwargs.pop("n_candidates", None)
        return HalvingGridSearchCV(
            estimator=estimator,
            param_grid=param_grid,
            cv=cv,
            **kwargs,
        )

    if "n_iter" in kwargs and "n_candidates" not in kwargs:
        kwargs["n_candidates"] = kwargs.pop("n_iter")
    else:
        kwargs.pop("n_iter", None)
    return HalvingRandomSearchCV(
        estimator=estimator,
        param_distributions=param_grid,
        cv=cv,
        **kwargs,
    )
