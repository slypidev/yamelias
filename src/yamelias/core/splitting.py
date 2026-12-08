"""Leak-free corpus splitting and balanced undersampling."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Literal

import numpy as np
import pandas as pd

from yamelias.core.errors import DataError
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
