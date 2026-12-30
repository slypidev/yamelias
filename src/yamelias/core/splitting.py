"""Leak-free corpus splitting and balanced undersampling."""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal

import numpy as np
import pandas as pd

from yamelias.core.config import ClassificationConfig, LLMConfig
from yamelias.core.errors import ConfigError, DataError
from yamelias.core.words import normalized_text_hash

_LOGGER = logging.getLogger(__name__)
_REPEATED_TEXTS_HINT = (
    "yamelias-preprocess removes repeated texts. In a pipeline, use "
    "preprocessing.deduplicate_across_datasets and storage.write_mode: replace."
)
BalanceStrategy = Literal["equal_undersample", "cap_per_class", "none"]


@dataclass(frozen=True)
class SplitBundle:
    x_train: pd.Series
    x_test: pd.Series
    y_train: np.ndarray
    y_test: np.ndarray
    label_encoder: Any
    train_indices: np.ndarray
    test_indices: np.ndarray
    train_groups: np.ndarray | None = None
    train_dates: pd.Series | None = None
    test_dates: pd.Series | None = None
    dropped_classes: dict[str, int] = field(default_factory=dict)


def drop_rare_classes(
    df: pd.DataFrame,
    *,
    label_column: str,
    min_class_samples: int = 1,
) -> tuple[pd.DataFrame, dict[str, int]]:
    """Drop rows without a label and classes with fewer than ``min_class_samples`` rows.

    Returns the rest, and the size of every class that was dropped.
    """
    if label_column not in df.columns:
        return df.copy(), {}
    unlabelled = df[label_column].isna()
    if unlabelled.any():
        _LOGGER.warning("Leaving out %d row(s) without a value in '%s'.", unlabelled.sum(), label_column)
        df = df.loc[~unlabelled].reset_index(drop=True)
    if df.empty or min_class_samples <= 1:
        return df.copy(), {}
    labels = df[label_column].astype(str)
    counts = labels.value_counts()
    rare = {str(lbl): int(cnt) for lbl, cnt in counts.items() if int(cnt) < min_class_samples}
    if not rare:
        return df.copy(), {}
    _LOGGER.warning(
        "Dropping rare class(es) below min_class_samples=%d: %s",
        min_class_samples,
        rare,
    )
    kept = df.loc[~labels.isin(rare)].copy().reset_index(drop=True)
    return kept, rare


def _warn_about_small_label(counts: pd.Series, per_class: int, budget: int, label_column: str) -> None:
    """Say when the smallest label makes the others lose more than half of the rows that they could keep."""
    kept = per_class * len(counts)
    if kept * 2 >= int(counts.clip(upper=budget).sum()):
        return
    _LOGGER.warning(
        "Balancing keeps %d row(s) of each label, because '%s' has no more: %d of %d rows are used. "
        "To use more, raise min_class_samples to leave out small labels, or set balance_strategy to cap_per_class "
        "(column '%s').",
        per_class,
        counts.idxmin(),
        kept,
        int(counts.sum()),
        label_column,
    )


def balance_corpus(
    df: pd.DataFrame,
    *,
    label_column: str,
    max_elements: int,
    strategy: BalanceStrategy = "equal_undersample",
    min_class_samples: int = 1,
    random_state: int = 42,
) -> tuple[pd.DataFrame, dict[str, int]]:
    """Balance or cap classes according to ``strategy`` after dropping rare outlier classes."""
    work, dropped = drop_rare_classes(
        df,
        label_column=label_column,
        min_class_samples=min_class_samples,
    )
    if work.empty:
        return work, dropped

    counts = work[label_column].value_counts()
    n_classes = len(counts)
    if n_classes == 0:
        return work, dropped

    if strategy == "none":
        if len(work) > max_elements:
            work = work.sample(n=int(max_elements), replace=False, random_state=random_state)
        return work.sample(frac=1.0, random_state=random_state).reset_index(drop=True), dropped

    per_class_budget = max(1, int(max_elements) // n_classes)
    if strategy == "cap_per_class":
        parts = [
            group.sample(n=min(len(group), per_class_budget), replace=False, random_state=random_state)
            for _, group in work.groupby(label_column, sort=True)
        ]
    else:
        # equal_undersample (default)
        per_class = min(int(counts.min()), per_class_budget)
        _warn_about_small_label(counts, per_class, per_class_budget, label_column)
        parts = [
            group.sample(n=per_class, replace=False, random_state=random_state)
            for _, group in work.groupby(label_column, sort=True)
        ]

    balanced = pd.concat(parts, ignore_index=True).sample(frac=1.0, random_state=random_state).reset_index(drop=True)
    return balanced, dropped


def undersample_balanced(
    df: pd.DataFrame,
    *,
    label_column: str,
    max_elements: int,
    random_state: int = 42,
) -> pd.DataFrame:
    """Undersample classes without replacement to equal sizes capped by ``max_elements``."""
    balanced, _ = balance_corpus(
        df,
        label_column=label_column,
        max_elements=max_elements,
        strategy="equal_undersample",
        min_class_samples=1,
        random_state=random_state,
    )
    return balanced


def compose_text_series(
    df: pd.DataFrame,
    *,
    title_column: str | None,
    content_column: str,
) -> pd.Series:
    """Combine optional title column and content column into a single text Series."""
    if content_column not in df.columns:
        raise DataError(
            code="YAM-DAT-003",
            origin=content_column,
            cause=f"Content column '{content_column}' not found in corpus.",
        )
    content = df[content_column].fillna("").astype(str)
    if title_column and title_column in df.columns:
        title = df[title_column].fillna("").astype(str)
        return (title + " " + content).str.strip()
    return content.str.strip()


def split_train_test_leak_free(
    df: pd.DataFrame,
    *,
    title_column: str | None,
    content_column: str,
    label_column: str,
    test_size: float = 0.2,
    random_state: int = 42,
    balance_scope: Literal["train_only", "full_corpus"] = "train_only",
    balance_strategy: BalanceStrategy = "equal_undersample",
    min_class_samples: int = 1,
    max_elements: int = 5000,
) -> SplitBundle:
    """Split corpus into train/test while asserting zero normalized-text overlap."""
    if label_column not in df.columns:
        raise DataError(
            code="YAM-DAT-003",
            origin=label_column,
            cause=f"Label column '{label_column}' not found in corpus.",
        )

    work, dropped_classes = drop_rare_classes(
        df.copy().reset_index(drop=True),
        label_column=label_column,
        min_class_samples=min_class_samples,
    )
    texts = compose_text_series(work, title_column=title_column, content_column=content_column)
    hashes = pd.Series([normalized_text_hash("", t) for t in texts])
    if hashes.duplicated().any():
        dup_count = int(hashes.duplicated().sum())
        raise DataError(
            code="YAM-DAT-004",
            origin="splitting",
            cause=f"Detected {dup_count} duplicate normalized text(s) before train/test split.",
            hint=_REPEATED_TEXTS_HINT,
        )

    if balance_scope == "full_corpus":
        work, _ = balance_corpus(
            work,
            label_column=label_column,
            max_elements=max_elements,
            strategy=balance_strategy,
            min_class_samples=1,
            random_state=random_state,
        )
        texts = compose_text_series(work, title_column=title_column, content_column=content_column)

    from sklearn.model_selection import train_test_split
    from sklearn.preprocessing import LabelEncoder

    encoder = LabelEncoder()
    y_all = encoder.fit_transform(work[label_column].astype(str))
    if len(encoder.classes_) < 2:
        raise DataError(
            code="YAM-DAT-005",
            origin=label_column,
            cause=f"Classification requires at least 2 distinct classes; found {list(encoder.classes_)}.",
            hint="Check label mapping and dataset filtering so multiple classes remain.",
        )

    class_counts = pd.Series(y_all).value_counts()
    if int(class_counts.min()) < 2:
        raise DataError(
            code="YAM-DAT-005",
            origin=label_column,
            cause="At least one class has fewer than 2 samples and cannot be stratified.",
            hint="Remove ultra-rare classes or collect more samples before classification.",
        )

    indices = np.arange(len(work))
    try:
        idx_train, idx_test = train_test_split(
            indices,
            test_size=test_size,
            random_state=random_state,
            stratify=y_all,
        )
    except ValueError as exc:
        raise DataError(
            code="YAM-DAT-005",
            origin="splitting",
            cause=f"Stratified train/test split failed: {exc}",
            hint="Adjust classification.test_size or ensure every class has enough samples.",
        ) from exc

    if balance_scope == "train_only":
        train_df = work.iloc[idx_train].copy()
        train_df["_orig_idx"] = idx_train
        balanced_train, _ = balance_corpus(
            train_df,
            label_column=label_column,
            max_elements=max_elements,
            strategy=balance_strategy,
            min_class_samples=1,
            random_state=random_state,
        )
        idx_train = balanced_train["_orig_idx"].to_numpy()

    x_train = texts.iloc[idx_train].reset_index(drop=True)
    x_test = texts.iloc[idx_test].reset_index(drop=True)
    y_train = y_all[idx_train]
    y_test = y_all[idx_test]
    train_groups = (
        work["source_dataset"].iloc[idx_train].astype(str).to_numpy()
        if "source_dataset" in work.columns
        else None
    )

    # Final hard ML invariant: zero normalized-text overlap between train and test.
    train_hashes = {normalized_text_hash("", t) for t in x_train.tolist()}
    test_hashes = {normalized_text_hash("", t) for t in x_test.tolist()}
    overlap = train_hashes & test_hashes
    if overlap:
        raise DataError(
            code="YAM-DAT-004",
            origin="splitting",
            cause=f"Train/test leakage detected: {len(overlap)} shared normalized text hash(es).",
        )

    return SplitBundle(
        x_train=x_train,
        x_test=x_test,
        y_train=y_train,
        y_test=y_test,
        label_encoder=encoder,
        train_indices=idx_train,
        test_indices=idx_test,
        train_groups=train_groups,
        dropped_classes=dropped_classes,
    )


def split_train_test_temporal(
    df: pd.DataFrame,
    *,
    title_column: str | None,
    content_column: str,
    label_column: str,
    date_column: str = "published_at",
    cutoff_date: str | None = None,
    test_size: float = 0.2,
    missing_date_policy: Literal["drop", "error"] = "error",
    random_state: int = 42,
    balance_scope: Literal["train_only", "full_corpus"] = "train_only",
    balance_strategy: BalanceStrategy = "equal_undersample",
    min_class_samples: int = 1,
    max_elements: int = 5000,
) -> SplitBundle:
    """Chronological train/test split enforcing strict ``train_date < cutoff <= test_date``."""
    if label_column not in df.columns:
        raise DataError(
            code="YAM-DAT-003",
            origin=label_column,
            cause=f"Label column '{label_column}' not found in corpus.",
        )
    if date_column not in df.columns:
        raise DataError(
            code="YAM-DAT-006",
            origin=date_column,
            cause=f"Temporal split requested, but date column '{date_column}' is missing.",
            hint="Populate 'published_at' during preprocessing or set classification.split.strategy: stratified.",
        )

    work, dropped_classes = drop_rare_classes(
        df.copy().reset_index(drop=True),
        label_column=label_column,
        min_class_samples=min_class_samples,
    )
    remaining_classes = sorted(work[label_column].dropna().astype(str).unique().tolist())
    if len(remaining_classes) < 2:
        dropped_note = (
            f" (dropped by min_class_samples={min_class_samples}: {dropped_classes})"
            if dropped_classes
            else ""
        )
        raise DataError(
            code="YAM-DAT-005",
            origin=label_column,
            cause=(
                f"Temporal classification requires at least 2 distinct classes; "
                f"found {remaining_classes}{dropped_note}."
            ),
            hint="Lower classification.min_class_samples or check label mapping so at least 2 classes remain.",
        )
    parsed_dates = pd.to_datetime(work[date_column], format="mixed", errors="coerce", utc=True)
    missing_mask = parsed_dates.isna()
    if missing_mask.any():
        missing_count = int(missing_mask.sum())
        if missing_date_policy == "error":
            raise DataError(
                code="YAM-DAT-006",
                origin=date_column,
                cause=f"Found {missing_count} row(s) with missing or unparseable timestamps in '{date_column}'.",
                hint="Fix invalid dates or set classification.split.missing_date_policy: drop.",
            )
        work = work.loc[~missing_mask].reset_index(drop=True)
        parsed_dates = parsed_dates.loc[~missing_mask].reset_index(drop=True)

    if len(work) < 4:
        raise DataError(
            code="YAM-DAT-006",
            origin="splitting",
            cause=f"Temporal split requires at least 4 dated rows; found {len(work)}.",
        )

    texts = compose_text_series(work, title_column=title_column, content_column=content_column)
    hashes = pd.Series([normalized_text_hash("", t) for t in texts])
    if hashes.duplicated().any():
        dup_count = int(hashes.duplicated().sum())
        raise DataError(
            code="YAM-DAT-004",
            origin="splitting",
            cause=f"Detected {dup_count} duplicate normalized text(s) before temporal split.",
            hint=_REPEATED_TEXTS_HINT,
        )

    work["_parsed_ts"] = parsed_dates
    if balance_scope == "full_corpus":
        work, _ = balance_corpus(
            work,
            label_column=label_column,
            max_elements=max_elements,
            strategy=balance_strategy,
            min_class_samples=1,
            random_state=random_state,
        )

    # Sort chronologically (stable sort preserves relative ordering for ties).
    work = work.sort_values("_parsed_ts", kind="mergesort").reset_index(drop=True)
    parsed_dates = work["_parsed_ts"]
    texts = compose_text_series(work, title_column=title_column, content_column=content_column)

    if cutoff_date is not None:
        try:
            cutoff_ts = pd.to_datetime(cutoff_date, errors="raise", utc=True)
        except Exception as exc:
            raise ConfigError(
                code="YAM-CFG-010",
                origin="classification.split.cutoff_date",
                cause=f"Invalid cutoff_date '{cutoff_date}': {exc}",
                hint="Use an ISO-8601 date string such as '2024-06-01' or '2024-06-01T00:00:00Z'.",
            ) from exc
    else:
        split_pos = max(1, min(len(work) - 1, int(round(len(work) * (1.0 - test_size)))))
        cutoff_ts = parsed_dates.iloc[split_pos]

    # Strict '<' cutoff invariant prevents same-timestamp leakage across the boundary.
    train_mask = parsed_dates < cutoff_ts
    test_mask = parsed_dates >= cutoff_ts
    idx_train = np.flatnonzero(train_mask.to_numpy())
    idx_test = np.flatnonzero(test_mask.to_numpy())
    if len(idx_train) == 0 or len(idx_test) == 0:
        raise DataError(
            code="YAM-DAT-006",
            origin="classification.split",
            cause=(
                f"Strict temporal cutoff '{cutoff_ts.isoformat()}' produced an empty split "
                f"(train={len(idx_train)}, test={len(idx_test)})."
            ),
            hint="Choose a cutoff_date strictly between the minimum and maximum timestamps.",
        )

    from sklearn.preprocessing import LabelEncoder

    encoder = LabelEncoder()
    y_all = encoder.fit_transform(work[label_column].astype(str))
    if len(encoder.classes_) < 2:
        raise DataError(
            code="YAM-DAT-005",
            origin=label_column,
            cause=f"Classification requires at least 2 distinct classes; found {list(encoder.classes_)}.",
        )

    if balance_scope == "train_only":
        train_df = work.iloc[idx_train].copy()
        train_df["_orig_idx"] = idx_train
        balanced_train, _ = balance_corpus(
            train_df,
            label_column=label_column,
            max_elements=max_elements,
            strategy=balance_strategy,
            min_class_samples=1,
            random_state=random_state,
        )
        # Re-sort balanced training indices chronologically so TimeSeriesSplit stays strictly ordered.
        balanced_train = balanced_train.sort_values("_parsed_ts", kind="mergesort")
        idx_train = balanced_train["_orig_idx"].to_numpy()

    y_train = y_all[idx_train]
    y_test = y_all[idx_test]
    if len(np.unique(y_train)) < 2:
        raise DataError(
            code="YAM-DAT-005",
            origin=label_column,
            cause="Temporal training split contains fewer than 2 distinct classes before cutoff.",
            hint="Adjust classification.split.cutoff_date or test_size so all classes appear before cutoff.",
        )

    x_train = texts.iloc[idx_train].reset_index(drop=True)
    x_test = texts.iloc[idx_test].reset_index(drop=True)
    train_dates = parsed_dates.iloc[idx_train].reset_index(drop=True)
    test_dates = parsed_dates.iloc[idx_test].reset_index(drop=True)
    train_groups = (
        work["source_dataset"].iloc[idx_train].astype(str).to_numpy()
        if "source_dataset" in work.columns
        else None
    )

    if not (train_dates.max() < test_dates.min()):
        raise DataError(
            code="YAM-DAT-006",
            origin="splitting",
            cause="Temporal split invariant violated: train max timestamp is not strictly earlier than test min.",
        )

    train_hashes = {normalized_text_hash("", t) for t in x_train.tolist()}
    test_hashes = {normalized_text_hash("", t) for t in x_test.tolist()}
    overlap = train_hashes & test_hashes
    if overlap:
        raise DataError(
            code="YAM-DAT-004",
            origin="splitting",
            cause=f"Train/test leakage detected: {len(overlap)} shared normalized text hash(es).",
        )

    return SplitBundle(
        x_train=x_train,
        x_test=x_test,
        y_train=y_train,
        y_test=y_test,
        label_encoder=encoder,
        train_indices=idx_train,
        test_indices=idx_test,
        train_groups=train_groups,
        train_dates=train_dates,
        test_dates=test_dates,
        dropped_classes=dropped_classes,
    )


def split_corpus(df: pd.DataFrame, config: ClassificationConfig | LLMConfig, random_state: int) -> SplitBundle:
    """Split the rows into training and test as the settings of a step say."""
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


def save_split_artifact(
    split: SplitBundle,
    path: str | Path,
    *,
    input_hash: str | None = None,
    strategy: str = "stratified",
    balance_scope: str = "train_only",
    min_class_samples: int = 1,
    random_state: int = 42,
    text_columns: dict[str, str | None] | None = None,
) -> Path:
    """Persist train/test row indices and label metadata so stages can share an identical split."""
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    payload: dict[str, Any] = {
        "schema_version": "1.0",
        "strategy": strategy,
        "balance_scope": balance_scope,
        "min_class_samples": int(min_class_samples),
        "random_state": int(random_state),
        "input_hash": input_hash,
        "text_columns": text_columns or {},
        "label_classes": [str(c) for c in split.label_encoder.classes_.tolist()],
        "train_count": int(len(split.train_indices)),
        "test_count": int(len(split.test_indices)),
        "train_indices": [int(i) for i in split.train_indices.tolist()],
        "test_indices": [int(i) for i in split.test_indices.tolist()],
        "dropped_classes": {str(k): int(v) for k, v in split.dropped_classes.items()},
    }
    out_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return out_path


def load_split_artifact(path: str | Path) -> dict[str, Any]:
    """Read and validate a saved ``shared_split.json`` artifact."""
    artifact_path = Path(path)
    if not artifact_path.is_file():
        raise DataError(
            code="YAM-DAT-007",
            origin=str(artifact_path),
            cause=f"Shared split artifact not found: {artifact_path}",
        )
    try:
        data = json.loads(artifact_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise DataError(
            code="YAM-DAT-007",
            origin=str(artifact_path),
            cause=f"Could not parse shared split artifact: {exc}",
        ) from exc
    if not isinstance(data, dict) or "train_indices" not in data or "test_indices" not in data:
        raise DataError(
            code="YAM-DAT-007",
            origin=str(artifact_path),
            cause="Shared split artifact is missing 'train_indices' or 'test_indices'.",
        )
    return data


def _validate_artifact_indices(artifact: dict[str, Any], row_count: int) -> tuple[np.ndarray, np.ndarray]:
    if artifact.get("strategy", "stratified") != "stratified" or artifact.get("balance_scope", "train_only") != "train_only":
        raise DataError(
            code="YAM-DAT-007",
            origin="shared_split",
            cause="Reloading a split by row indices is only supported for strategy='stratified' with balance_scope='train_only'.",
        )
    raw_train, raw_test = artifact.get("train_indices"), artifact.get("test_indices")
    if not isinstance(raw_train, list) or not isinstance(raw_test, list):
        raise DataError(code="YAM-DAT-007", origin="shared_split", cause="Shared split indices must be lists.")
    train_idx = [int(i) for i in raw_train]
    test_idx = [int(i) for i in raw_test]
    if not train_idx or not test_idx:
        raise DataError(code="YAM-DAT-007", origin="shared_split", cause="Shared split train/test indices cannot be empty.")
    if len(set(train_idx)) != len(train_idx) or len(set(test_idx)) != len(test_idx):
        raise DataError(code="YAM-DAT-007", origin="shared_split", cause="Shared split contains duplicate row indices.")
    if set(train_idx) & set(test_idx):
        raise DataError(code="YAM-DAT-004", origin="shared_split", cause="Shared split train_indices and test_indices overlap.")
    if min(train_idx + test_idx) < 0 or max(train_idx + test_idx) >= row_count:
        raise DataError(
            code="YAM-DAT-007",
            origin="shared_split",
            cause=f"Shared split index out of bounds for corpus with {row_count} row(s).",
        )
    return np.asarray(train_idx, dtype=int), np.asarray(test_idx, dtype=int)


def build_split_from_artifact(
    df: pd.DataFrame,
    artifact: dict[str, Any],
    *,
    title_column: str | None,
    content_column: str,
    label_column: str,
    min_class_samples: int | None = None,
    expected_input_hash: str | None = None,
) -> SplitBundle:
    """Reconstruct a leak-checked ``SplitBundle`` from a saved shared split artifact."""
    art_hash = artifact.get("input_hash")
    if expected_input_hash and art_hash and art_hash != expected_input_hash:
        raise DataError(
            code="YAM-DAT-007",
            origin="shared_split",
            cause=f"Shared split input_hash '{art_hash}' does not match corpus hash '{expected_input_hash}'.",
            hint="Regenerate the shared split on the current corpus before reusing it.",
        )
    if label_column not in df.columns:
        raise DataError(code="YAM-DAT-003", origin=label_column, cause=f"Label column '{label_column}' not found.")

    effective_min = int(artifact.get("min_class_samples", 1)) if min_class_samples is None else int(min_class_samples)
    work, dropped_classes = drop_rare_classes(
        df.copy().reset_index(drop=True),
        label_column=label_column,
        min_class_samples=effective_min,
    )
    if "dropped_classes" in artifact:
        expected_dropped = {str(k): int(v) for k, v in (artifact.get("dropped_classes") or {}).items()}
        if dropped_classes != expected_dropped:
            raise DataError(
                code="YAM-DAT-007",
                origin="shared_split",
                cause=(
                    f"Dropped classes {dropped_classes} do not match saved split artifact {expected_dropped} "
                    f"(min_class_samples={effective_min})."
                ),
                hint="Use the same min_class_samples and corpus that created shared_split.json.",
            )
    idx_train, idx_test = _validate_artifact_indices(artifact, len(work))
    texts = compose_text_series(work, title_column=title_column, content_column=content_column)
    x_train = texts.iloc[idx_train].reset_index(drop=True)
    x_test = texts.iloc[idx_test].reset_index(drop=True)

    train_hashes = {normalized_text_hash("", t) for t in x_train.tolist()}
    test_hashes = {normalized_text_hash("", t) for t in x_test.tolist()}
    overlap = train_hashes & test_hashes
    if overlap:
        raise DataError(
            code="YAM-DAT-004",
            origin="shared_split",
            cause=f"Train/test leakage detected in shared split: {len(overlap)} shared normalized text hash(es).",
        )

    from sklearn.preprocessing import LabelEncoder

    encoder = LabelEncoder()
    saved_classes = artifact.get("label_classes")
    if saved_classes:
        encoder.classes_ = np.asarray([str(c) for c in saved_classes])
    else:
        encoder.fit(work[label_column].astype(str))
    try:
        y_train = encoder.transform(work[label_column].iloc[idx_train].astype(str))
        y_test = encoder.transform(work[label_column].iloc[idx_test].astype(str))
    except ValueError as exc:
        raise DataError(
            code="YAM-DAT-007",
            origin="shared_split",
            cause=f"Corpus labels do not match shared split classes: {exc}",
        ) from exc
    train_groups = (
        work["source_dataset"].iloc[idx_train].astype(str).to_numpy()
        if "source_dataset" in work.columns
        else None
    )
    return SplitBundle(
        x_train=x_train,
        x_test=x_test,
        y_train=y_train,
        y_test=y_test,
        label_encoder=encoder,
        train_indices=idx_train,
        test_indices=idx_test,
        train_groups=train_groups,
        dropped_classes=dropped_classes,
    )
