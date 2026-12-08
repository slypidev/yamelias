"""Leak-free corpus splitting and balanced undersampling."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Literal

import numpy as np
import pandas as pd

from yamelias.core.errors import ConfigError, DataError
from yamelias.preprocessing.transforms import normalized_text_hash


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


def undersample_balanced(
    df: pd.DataFrame,
    *,
    label_column: str,
    max_elements: int,
    random_state: int = 42,
) -> pd.DataFrame:
    """Undersample classes without replacement to equal sizes capped by ``max_elements``."""
    if df.empty:
        return df.copy()
    counts = df[label_column].value_counts()
    n_classes = len(counts)
    if n_classes == 0:
        return df.copy()
    per_class = min(int(counts.min()), max(1, int(max_elements) // n_classes))
    parts = [
        group.sample(n=per_class, replace=False, random_state=random_state)
        for _, group in df.groupby(label_column, sort=True)
    ]
    return pd.concat(parts, ignore_index=True).sample(frac=1.0, random_state=random_state).reset_index(drop=True)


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
    max_elements: int = 5000,
) -> SplitBundle:
    """Split corpus into train/test while asserting zero normalized-text overlap."""
    if label_column not in df.columns:
        raise DataError(
            code="YAM-DAT-003",
            origin=label_column,
            cause=f"Label column '{label_column}' not found in corpus.",
        )

    work = df.copy().reset_index(drop=True)
    texts = compose_text_series(work, title_column=title_column, content_column=content_column)
    hashes = pd.Series([normalized_text_hash("", t) for t in texts])
    if hashes.duplicated().any():
        dup_count = int(hashes.duplicated().sum())
        raise DataError(
            code="YAM-DAT-004",
            origin="splitting",
            cause=f"Detected {dup_count} duplicate normalized text(s) before train/test split.",
            hint="Enable preprocessing.deduplicate_across_datasets and storage.write_mode: replace.",
        )

    if balance_scope == "full_corpus":
        work = undersample_balanced(
            work,
            label_column=label_column,
            max_elements=max_elements,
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
        balanced_train = undersample_balanced(
            train_df,
            label_column=label_column,
            max_elements=max_elements,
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

    work = df.copy().reset_index(drop=True)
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
            hint="Enable preprocessing.deduplicate_across_datasets and storage.write_mode: replace.",
        )

    work["_parsed_ts"] = parsed_dates
    if balance_scope == "full_corpus":
        work = undersample_balanced(
            work,
            label_column=label_column,
            max_elements=max_elements,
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
        balanced_train = undersample_balanced(
            train_df,
            label_column=label_column,
            max_elements=max_elements,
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
    )
