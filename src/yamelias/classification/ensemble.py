"""Leak-free ensemble selection presets (top/mid/bottom/first-mid-bottom/custom) and tournament."""

from __future__ import annotations

import logging
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, clone
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import RandomForestClassifier, StackingClassifier, VotingClassifier
from sklearn.linear_model import LogisticRegression, RidgeClassifier
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.model_selection import cross_val_score

from yamelias.core.config import EnsembleConfig, RuntimeConfig, sanitize_ensemble_slug
from yamelias.core.errors import ConfigError
from yamelias.core.manifest import sha256_file
from yamelias.core.splitting import SplitBundle

_LOGGER = logging.getLogger(__name__)


@dataclass
class BaseCandidate:
    slug: str
    model_id: str
    model_name: str
    vectorizer: str
    cv_best_score: float
    test_f1_macro: float
    estimator: Any


@dataclass
class SelectedEnsembleSet:
    name: str
    members: list[BaseCandidate]
    aliases: list[str] = field(default_factory=list)


@dataclass
class EnsembleTournamentResult:
    results_df: pd.DataFrame = field(default_factory=pd.DataFrame)
    model_artifacts: dict[str, dict[str, str]] = field(default_factory=dict)
    failures_df: pd.DataFrame = field(default_factory=pd.DataFrame)
    confusion_matrices: dict[str, list[list[int]]] = field(default_factory=dict)
    champion_slug: str | None = None
    best_base_slug: str | None = None
    best_base_test_f1: float = 0.0
    skipped_notes: list[str] = field(default_factory=list)


def _sanitize_slug(raw: str) -> str:
    return sanitize_ensemble_slug(raw)


def _prepare_cv_pool(
    candidates: list[BaseCandidate],
    *,
    deduplicate_by_model_id: bool,
) -> list[BaseCandidate]:
    """Rank base candidates strictly by train-CV score (zero test-set leakage)."""
    ranked = sorted(candidates, key=lambda c: (-float(c.cv_best_score), c.slug))
    if not deduplicate_by_model_id:
        return ranked
    seen_ids: set[str] = set()
    unique_pool: list[BaseCandidate] = []
    for cand in ranked:
        if cand.model_id not in seen_ids:
            seen_ids.add(cand.model_id)
            unique_pool.append(cand)
    return unique_pool


def _select_preset_members(
    preset: str,
    pool: list[BaseCandidate],
    *,
    k: int,
) -> list[BaseCandidate]:
    n = len(pool)
    if n < 2:
        return []
    eff_k = min(k, n)
    if preset == "top_k":
        return list(pool[:eff_k])
    if preset == "bottom_k":
        return list(pool[-eff_k:])
    if preset == "mid_k":
        start = max(0, (n - eff_k) // 2)
        return list(pool[start : start + eff_k])
    if preset == "first_mid_bottom":
        if n == 2:
            return [pool[0], pool[-1]]
        return [pool[0], pool[n // 2], pool[-1]]
    if preset == "all":
        return list(pool)
    raise ConfigError(
        code="YAM-CFG-011",
        origin="classification.ensembles.presets",
        cause=f"Unknown ensemble preset '{preset}'.",
        hint="Supported presets: top_k, bottom_k, mid_k, first_mid_bottom, all.",
    )


def _resolve_custom_members(
    requested_ids: list[str],
    all_candidates: list[BaseCandidate],
    *,
    origin: str,
    deduplicate_by_model_id: bool,
) -> list[BaseCandidate]:
    """Resolve user-specified model_ids or pipeline slugs strictly without duplicates."""
    ranked = sorted(all_candidates, key=lambda c: (-float(c.cv_best_score), c.slug))
    by_slug = {c.slug: c for c in ranked}
    best_by_model_id: dict[str, BaseCandidate] = {}
    for cand in ranked:
        best_by_model_id.setdefault(cand.model_id, cand)

    resolved: list[BaseCandidate] = []
    seen_slugs: set[str] = set()
    seen_short_model_ids: set[str] = set()

    for raw_id in requested_ids:
        key = str(raw_id).strip()
        explicit_slug = key in by_slug
        cand = by_slug.get(key) if explicit_slug else best_by_model_id.get(key)
        if cand is None:
            raise ConfigError(
                code="YAM-CFG-011",
                origin=origin,
                cause=f"Ensemble member '{key}' was not found among evaluated base models.",
                hint=(
                    f"Available model_ids: {sorted(best_by_model_id.keys())}; "
                    f"slugs: {sorted(by_slug.keys())}."
                ),
            )
        if cand.slug in seen_slugs:
            raise ConfigError(
                code="YAM-CFG-011",
                origin=origin,
                cause=f"Duplicate resolved base estimator '{cand.slug}' from member '{key}'.",
                hint="Remove duplicate model IDs/slugs so every ensemble member is unique.",
            )
        if deduplicate_by_model_id and not explicit_slug:
            if cand.model_id in seen_short_model_ids:
                raise ConfigError(
                    code="YAM-CFG-011",
                    origin=origin,
                    cause=f"Duplicate model family '{cand.model_id}' resolved from '{key}'.",
                    hint="Pass distinct model_ids or explicit vectorizer_model slugs.",
                )
            seen_short_model_ids.add(cand.model_id)
        seen_slugs.add(cand.slug)
        resolved.append(cand)

    return resolved


def resolve_ensemble_sets(
    candidates: list[BaseCandidate],
    config: EnsembleConfig,
) -> tuple[list[SelectedEnsembleSet], list[str]]:
    """Resolve all configured presets and custom sets, deduplicating identical member sets."""
    pool = _prepare_cv_pool(
        candidates,
        deduplicate_by_model_id=config.deduplicate_by_model_id,
    )
    skipped: list[str] = []
    selected: list[SelectedEnsembleSet] = []
    seen_member_sets: dict[frozenset[str], SelectedEnsembleSet] = {}
    seen_names: set[str] = set()

    def _register(name: str, members: list[BaseCandidate]) -> None:
        if len(members) < 2:
            msg = f"Skipped ensemble set '{name}': requires at least 2 distinct base models (found {len(members)})."
            _LOGGER.warning("%s", msg)
            skipped.append(msg)
            return
        sig = frozenset(m.slug for m in members)
        existing = seen_member_sets.get(sig)
        if existing is not None:
            if name not in seen_names:
                existing.aliases.append(name)
                seen_names.add(name)
            return
        if name in seen_names:
            raise ConfigError(
                code="YAM-CFG-011",
                origin="classification.ensembles.custom_sets",
                cause=f"Ensemble set name collision on normalized name '{name}'.",
                hint="Give each custom ensemble set a distinct alphanumeric name.",
            )
        seen_names.add(name)
        entry = SelectedEnsembleSet(name=name, members=members)
        seen_member_sets[sig] = entry
        selected.append(entry)

    for preset in config.presets:
        members = _select_preset_members(preset, pool, k=config.k)
        label = f"{preset}_{len(members)}" if preset in {"top_k", "bottom_k", "mid_k"} else preset
        _register(label, members)

    if config.model_ids:
        members = _resolve_custom_members(
            config.model_ids,
            candidates,
            origin="classification.ensembles.model_ids",
            deduplicate_by_model_id=config.deduplicate_by_model_id,
        )
        _register("custom", members)

    for set_name, req_ids in config.custom_sets.items():
        members = _resolve_custom_members(
            req_ids,
            candidates,
            origin=f"classification.ensembles.custom_sets.{set_name}",
            deduplicate_by_model_id=config.deduplicate_by_model_id,
        )
        _register(f"custom_{_sanitize_slug(set_name)}", members)

    return selected, skipped


def _clone_clean_estimator(estimator: Any) -> Any:
    cloned = clone(estimator)
    if hasattr(cloned, "memory"):
        cloned.memory = None
    return cloned


def _build_meta_learner(kind: str, *, random_state: int) -> BaseEstimator:
    if kind == "ridge":
        return RidgeClassifier(random_state=random_state)
    if kind == "random_forest":
        return RandomForestClassifier(n_estimators=100, n_jobs=1, random_state=random_state)
    return LogisticRegression(max_iter=1000, random_state=random_state)


def _reset_cuda_xgb_to_cpu(estimator: Any) -> None:
    """Switch any fitted CUDA XGBClassifier sub-estimators to CPU for portable inference."""
    if estimator is None:
        return
    if type(estimator).__name__ == "XGBClassifier" and getattr(estimator, "device", None) == "cuda":
        try:
            estimator.set_params(device="cpu")
        except Exception:
            pass
    if hasattr(estimator, "named_steps"):
        for step in estimator.named_steps.values():
            _reset_cuda_xgb_to_cpu(step)
    if hasattr(estimator, "estimators_"):
        for sub in estimator.estimators_:
            _reset_cuda_xgb_to_cpu(sub)
    if hasattr(estimator, "calibrated_classifiers_"):
        for cal in estimator.calibrated_classifiers_:
            _reset_cuda_xgb_to_cpu(getattr(cal, "estimator", None))


def _members_use_gpu_or_st(members: list[BaseCandidate]) -> bool:
    for cand in members:
        if cand.vectorizer == "SentenceTransformerVectorizer":
            return True
        est = cand.estimator
        clf = est.named_steps.get("clf") if hasattr(est, "named_steps") else None
        if clf is not None and getattr(clf, "device", None) == "cuda":
            return True
    return False


def _build_ensemble_estimator(
    method: str,
    members: list[BaseCandidate],
    *,
    config: EnsembleConfig,
    min_class_count: int,
    random_state: int,
) -> tuple[BaseEstimator | None, str | None]:
    """Build a VotingClassifier or StackingClassifier, calibrating non-probabilistic models when needed."""
    estimators: list[tuple[str, Any]] = []
    for idx, cand in enumerate(members):
        est = _clone_clean_estimator(cand.estimator)
        est_name = f"m{idx}_{_sanitize_slug(cand.slug)}"
        if method == "soft_voting" and not hasattr(est, "predict_proba"):
            if not config.calibrate_for_soft_voting:
                return (
                    None,
                    f"soft_voting skipped: '{cand.slug}' has no predict_proba and calibrate_for_soft_voting=False.",
                )
            if min_class_count < 2:
                return (
                    None,
                    f"soft_voting skipped: cannot calibrate '{cand.slug}' with min_class_count={min_class_count}.",
                )
            est = CalibratedClassifierCV(estimator=est, cv=min(3, min_class_count))
        estimators.append((est_name, est))

    if method == "hard_voting":
        return VotingClassifier(estimators=estimators, voting="hard", n_jobs=1), None
    if method == "soft_voting":
        return VotingClassifier(estimators=estimators, voting="soft", n_jobs=1), None
    if method == "stacking":
        if min_class_count < 2:
            return (
                None,
                f"stacking skipped: requires at least 2 training samples per class (found {min_class_count}).",
            )
        eff_cv = min(config.cv_folds, min_class_count)
        meta = _build_meta_learner(config.stacking_final_estimator, random_state=random_state)
        return (
            StackingClassifier(
                estimators=estimators,
                final_estimator=meta,
                cv=eff_cv,
                stack_method="auto",
                n_jobs=1,
            ),
            None,
        )
    return None, f"Unsupported ensemble method '{method}'."


def run_ensemble_tournament(
    candidates: list[BaseCandidate],
    split: SplitBundle,
    *,
    config: EnsembleConfig,
    cv_splitter: Any,
    scoring: str,
    runtime: RuntimeConfig,
    output_dir: str | Path,
    groups: Any | None = None,
) -> EnsembleTournamentResult:
    """Run leak-free ensemble tournament across configured presets, custom sets, and methods."""
    if not candidates:
        return EnsembleTournamentResult(
            skipped_notes=["No base models were available to build ensembles."]
        )

    best_base = max(candidates, key=lambda c: (float(c.test_f1_macro), float(c.cv_best_score)))
    selected_sets, skipped_notes = resolve_ensemble_sets(candidates, config)
    if not selected_sets:
        return EnsembleTournamentResult(
            best_base_slug=best_base.slug,
            best_base_test_f1=float(best_base.test_f1_macro),
            skipped_notes=skipped_notes,
        )

    out_path = Path(output_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    class_counts = pd.Series(split.y_train).value_counts()
    min_class_count = int(class_counts.min()) if not class_counts.empty else 0
    label_indices = list(range(len(split.label_encoder.classes_)))
    n_jobs = max(1, int(runtime.n_jobs))

    records: list[dict[str, Any]] = []
    artifacts: dict[str, dict[str, str]] = {}
    failure_rows: list[dict[str, Any]] = []
    confusion_matrices: dict[str, list[list[int]]] = {}

    for sel in selected_sets:
        member_slugs = [m.slug for m in sel.members]
        member_ids_str = ", ".join(member_slugs)
        selection_display = (
            f"{sel.name} (same as: {', '.join(sel.aliases)})" if sel.aliases else sel.name
        )

        for method in config.methods:
            ens_estimator, skip_reason = _build_ensemble_estimator(
                method,
                sel.members,
                config=config,
                min_class_count=min_class_count,
                random_state=runtime.random_state,
            )
            if ens_estimator is None:
                msg = f"Skipped {sel.name} / {method}: {skip_reason}"
                _LOGGER.warning("%s", msg)
                skipped_notes.append(msg)
                continue

            ens_slug = f"ensemble_{_sanitize_slug(sel.name)}_{_sanitize_slug(method)}"

            try:
                cv_jobs = 1 if _members_use_gpu_or_st(sel.members) else n_jobs
                cv_kwargs: dict[str, Any] = {
                    "cv": cv_splitter,
                    "scoring": scoring,
                    "n_jobs": cv_jobs,
                }
                if groups is not None:
                    cv_kwargs["groups"] = groups
                cv_scores = cross_val_score(
                    clone(ens_estimator),
                    split.x_train,
                    split.y_train,
                    **cv_kwargs,
                )
                cv_mean = float(np.nanmean(cv_scores)) if len(cv_scores) else 0.0
            except Exception as exc:
                _LOGGER.warning("Ensemble CV scoring failed for '%s': %s", ens_slug, exc)
                cv_mean = float("nan")

            t0 = time.perf_counter()
            try:
                ens_estimator.fit(split.x_train, split.y_train)
            except Exception as exc:
                msg = f"Skipped {ens_slug}: ensemble fit failed ({exc})."
                _LOGGER.warning("%s", msg)
                skipped_notes.append(msg)
                continue
            fit_elapsed = round(time.perf_counter() - t0, 4)

            _reset_cuda_xgb_to_cpu(ens_estimator)

            y_train_pred = ens_estimator.predict(split.x_train)
            t_pred = time.perf_counter()
            y_pred = ens_estimator.predict(split.x_test)
            pred_elapsed = max(time.perf_counter() - t_pred, 1e-6)
            n_test_docs = max(1, len(split.x_test))
            pred_docs_per_sec = round(n_test_docs / pred_elapsed, 2)
            pred_ms_per_doc = round((pred_elapsed / n_test_docs) * 1000.0, 4)

            train_f1 = round(float(f1_score(split.y_train, y_train_pred, average="macro", zero_division=0)), 6)
            test_f1 = round(float(f1_score(split.y_test, y_pred, average="macro", zero_division=0)), 6)
            delta_vs_base = round(test_f1 - float(best_base.test_f1_macro), 6)

            confusion_matrices[ens_slug] = [
                [int(v) for v in row]
                for row in confusion_matrix(split.y_test, y_pred, labels=label_indices).tolist()
            ]
            model_file = out_path / f"{ens_slug}.joblib"
            joblib.dump(ens_estimator, model_file)
            model_size_mb = round(model_file.stat().st_size / (1024 * 1024), 4)
            artifacts[ens_slug] = {
                "path": str(model_file),
                "sha256": sha256_file(model_file),
            }

            records.append(
                {
                    "ensemble_id": ens_slug,
                    "selection": selection_display,
                    "method": method,
                    "member_count": len(sel.members),
                    "members": member_ids_str,
                    "cv_best_score": round(cv_mean, 6) if not np.isnan(cv_mean) else None,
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
                    "delta_vs_best_base": delta_vs_base,
                    "f1_gap": round(test_f1 - train_f1, 6),
                    "fit_seconds": fit_elapsed,
                    "predict_seconds": round(pred_elapsed, 6),
                    "predict_docs_per_sec": pred_docs_per_sec,
                    "predict_ms_per_doc": pred_ms_per_doc,
                    "model_size_mb": model_size_mb,
                }
            )

            y_true_labels = split.label_encoder.inverse_transform(split.y_test)
            y_pred_labels = split.label_encoder.inverse_transform(y_pred)
            for text, true_lbl, pred_lbl in zip(split.x_test.tolist(), y_true_labels, y_pred_labels):
                if true_lbl != pred_lbl:
                    failure_rows.append(
                        {
                            "model": ens_slug,
                            "true_label": str(true_lbl),
                            "predicted_label": str(pred_lbl),
                            "text": text,
                        }
                    )

    results_df = (
        pd.DataFrame(records)
        .sort_values(
            by=["test_f1_macro", "cv_best_score"],
            ascending=[False, False],
            na_position="last",
        )
        .reset_index(drop=True)
        if records
        else pd.DataFrame()
    )
    if not results_df.empty:
        results_df.to_csv(out_path / "ensemble_results.csv", index=False, encoding="utf-8")

    ordered_cms: dict[str, list[list[int]]] = {}
    champion_slug: str | None = None
    if not results_df.empty:
        for _, row in results_df.iterrows():
            s = str(row["ensemble_id"])
            if s in confusion_matrices:
                ordered_cms[s] = confusion_matrices[s]
        champion_slug = str(results_df.iloc[0]["ensemble_id"])

    return EnsembleTournamentResult(
        results_df=results_df,
        model_artifacts=artifacts,
        failures_df=pd.DataFrame(failure_rows),
        confusion_matrices=ordered_cms,
        champion_slug=champion_slug,
        best_base_slug=best_base.slug,
        best_base_test_f1=float(best_base.test_f1_macro),
        skipped_notes=skipped_notes,
    )
