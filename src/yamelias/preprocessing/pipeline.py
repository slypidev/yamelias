"""Dataset preparation, multi-dataset preprocessing, and thermal-safe profiling."""

from __future__ import annotations

import logging
import re
from collections import Counter
from pathlib import Path
from typing import Any

import pandas as pd

from yamelias.core.config import DatasetEntryConfig, PreprocessingConfig
from yamelias.core.errors import DataError
from yamelias.core.io import read_input_file
from yamelias.core.language import DEFAULT_LANGUAGE, get_language
from yamelias.core.nlp import get_spacy_nlp, has_spacy_model
from yamelias.preprocessing.language import detect_language_code
from yamelias.preprocessing.plan import plan_language
from yamelias.preprocessing.transforms import (
    clean_text_pipeline,
    extract_hashtags,
    extract_mentions,
    normalized_text_hash,
)

_LOGGER = logging.getLogger(__name__)


def _merge_unique_tokens(first: list[str], second: list[str]) -> str:
    seen: dict[str, None] = {}
    for tok in (*first, *second):
        seen.setdefault(tok, None)
    return " ".join(seen.keys())


def _require_columns(df: pd.DataFrame, entry: DatasetEntryConfig, columns: list[str]) -> None:
    missing_cols = [c for c in columns if c not in df.columns]
    if missing_cols:
        raise DataError(
            code="YAM-DAT-003",
            origin=entry.file,
            cause=f"Missing required column(s): {missing_cols}.",
            hint=f"Available columns: {list(df.columns)}.",
        )


def prepare_dataset(df: pd.DataFrame, entry: DatasetEntryConfig) -> pd.DataFrame:
    """Prepare raw DataFrame without mutating the caller's DataFrame."""
    work = df.copy()
    prep = entry.prepare
    vars_cfg = entry.variables

    # 0. Optional row-level equality/membership filtering (runs before drop_cols/reduce_to_cols).
    if prep.filter_rows:
        for col, expected in prep.filter_rows.items():
            if col not in work.columns:
                raise DataError(
                    code="YAM-DAT-003",
                    origin=f"{entry.file}:{col}",
                    cause=f"filter_rows column '{col}' not found in dataset.",
                    hint=f"Available columns: {list(work.columns)}.",
                )
            allowed = expected if isinstance(expected, (list, tuple, set)) else [expected]
            include_null = any(v is None for v in allowed)
            non_null_allowed = [v for v in allowed if v is not None]

            series = work[col]
            if pd.api.types.is_numeric_dtype(series) and not pd.api.types.is_bool_dtype(series):
                numeric_allowed: set[float] = set()
                for val in non_null_allowed:
                    if isinstance(val, bool):
                        continue
                    try:
                        numeric_allowed.add(float(val))
                    except (TypeError, ValueError):
                        continue
                numeric_series = pd.to_numeric(series, errors="coerce")
                mask = numeric_series.notna() & numeric_series.isin(numeric_allowed)
            else:
                allowed_norm = {str(v).strip().lower() for v in non_null_allowed}
                mask = series.notna() & series.astype(str).str.strip().str.lower().isin(allowed_norm)

            if include_null:
                mask = mask | series.isna()

            work = work.loc[mask].copy()
            if work.empty:
                _LOGGER.warning(
                    "filter_rows on '%s' (%s=%r) kept 0 rows.",
                    entry.file,
                    col,
                    expected,
                )

    # 1. Explicit drop_cols (fixes P11 AttributeError).
    if prep.drop_cols:
        work = work.drop(columns=[c for c in prep.drop_cols if c in work.columns])

    # 1b. Optional file-derived constant label (runs after drop_cols so it always survives).
    if prep.constant_label is not None:
        work[vars_cfg.label_column] = str(prep.constant_label)

    # 2. Reduce to requested columns while preserving optional date_column and synthesized constant_label.
    if prep.reduce_to_cols:
        keep = [c for c in prep.reduce_to_cols if c in work.columns]
        if vars_cfg.date_column and vars_cfg.date_column in work.columns and vars_cfg.date_column not in keep:
            keep.append(vars_cfg.date_column)
        if prep.constant_label is not None and vars_cfg.label_column not in keep:
            keep.append(vars_cfg.label_column)
        work = work.loc[:, keep].copy()

    # 3. Validate required columns exist.
    required_cols = [vars_cfg.content_text_column, vars_cfg.label_column]
    if vars_cfg.title_column:
        required_cols.append(vars_cfg.title_column)
    _require_columns(work, entry, required_cols)

    # 4. Drop NaNs ONLY on required columns (fixes P10).
    if prep.dropna:
        work = work.dropna(subset=required_cols).copy()

    # 5. Case-insensitive label mapping with strict unmapped validation (fixes P6). Without dropna, missing stays missing, or matches 'nan'.
    for col, raw_map in prep.mapping_data.items():
        if col not in work.columns:
            continue
        norm_map = {str(k).strip().lower(): v for k, v in raw_map.items()}
        normalized_series = work[col].astype(str).where(work[col].notna(), "nan").str.strip().str.lower()
        unmapped_mask = ~normalized_series.isin(norm_map) & (prep.dropna | work[col].notna())
        if unmapped_mask.any():
            unmapped_vals = sorted(work.loc[unmapped_mask, col].astype(str).unique().tolist())
            if prep.unmapped_label_policy == "error":
                raise DataError(
                    code="YAM-DAT-002",
                    origin=f"{entry.file}:{col}",
                    cause=f"Unmapped label value(s) found ({int(unmapped_mask.sum())} rows): {unmapped_vals[:10]}",
                    hint="Add the missing mappings under prepare.mapping_data or set unmapped_label_policy: drop.",
                )
            work = work.loc[~unmapped_mask].copy()
            normalized_series = normalized_series.loc[~unmapped_mask]
        work[col] = normalized_series.map(norm_map)

    # 6. Tuple-pair deduplication (fixes P9).
    if prep.drop_duplicates_on_col:
        valid_subset = [c for c in prep.drop_duplicates_on_col if c in work.columns]
        if valid_subset:
            work = work.drop_duplicates(subset=valid_subset).copy()
    elif prep.drop_duplicates:
        work = work.drop_duplicates().copy()

    return work.reset_index(drop=True)


def _clean_series_values(
    values: list[Any],
    clean_cfg: Any,
    *,
    extra_stopwords: list[str],
    detect_language: bool,
    plugin_registry: object | None,
) -> list[str]:
    return [
        clean_text_pipeline(
            val,
            clean_cfg,
            extra_stopwords=extra_stopwords,
            detect_language=detect_language,
            plugin_registry=plugin_registry,
        )
        for val in values
    ]


def check_cleaning(entry: DatasetEntryConfig) -> dict[str, Any]:
    """Return what the language will use, and clean one sentence, so that problems are found before a long run."""
    plan = plan_language(entry)
    _clean_series_values(
        ["This is a short English sentence that is only used to test the cleaning options."],
        entry.config,
        extra_stopwords=entry.variables.stopwords,
        detect_language=False,  # it is in English, whatever the language of the dataset
        plugin_registry=None,
    )
    return plan


def select_rows(
    df: pd.DataFrame, entry: DatasetEntryConfig, *, plugin_registry: object | None = None
) -> pd.DataFrame:
    """Return the rows that will be cleaned, after checking the columns and the transform names."""
    work = prepare_dataset(df, entry) if entry.config.prepare_dataset else df.copy()
    _require_columns(work, entry, [entry.variables.content_text_column, entry.variables.label_column])
    # Checked before cleaning, so that typos are caught even when there are no rows.
    if entry.config.transforms is not None:
        from yamelias.preprocessing.registry import validate_transform_sequence

        validate_transform_sequence(
            entry.config.transforms,
            plugin_registry=plugin_registry,  # type: ignore[arg-type]
        )
    return work


def preprocess_dataset(
    df: pd.DataFrame,
    entry: DatasetEntryConfig,
    *,
    detect_language: bool = True,
    plugin_registry: object | None = None,
    n_jobs: int = 1,
) -> pd.DataFrame:
    """Prepare and clean one dataset into the canonical yamelias corpus schema."""
    work = select_rows(df, entry, plugin_registry=plugin_registry)
    plan_language(entry, detect_language=detect_language)
    vars_cfg = entry.variables
    clean_cfg = entry.config

    title_col = vars_cfg.title_column if (vars_cfg.title_column and vars_cfg.title_column in work.columns) else None
    content_col = vars_cfg.content_text_column
    label_col = vars_cfg.label_column

    # Extract & merge hashtags/mentions across BOTH title and content (fixes P16).
    if clean_cfg.separate_hashtags_mentions:
        hashtags_list: list[str] = []
        mentions_list: list[str] = []
        titles_raw = work[title_col].fillna("").astype(str) if title_col else [""] * len(work)
        contents_raw = work[content_col].fillna("").astype(str)
        for t_raw, c_raw in zip(titles_raw, contents_raw):
            tags = [extract_hashtags(raw, language=clean_cfg.language) for raw in (t_raw, c_raw)]
            hashtags_list.append(_merge_unique_tokens(*tags))
            mentions_list.append(_merge_unique_tokens(extract_mentions(t_raw), extract_mentions(c_raw)))
    else:
        hashtags_list = [""] * len(work)
        mentions_list = [""] * len(work)

    cleaned_content = _clean_series_values(
        work[content_col].tolist(),
        clean_cfg,
        extra_stopwords=vars_cfg.stopwords,
        detect_language=detect_language,
        plugin_registry=plugin_registry,
    )
    if title_col:
        cleaned_title = _clean_series_values(
            work[title_col].tolist(),
            clean_cfg,
            extra_stopwords=vars_cfg.stopwords,
            detect_language=detect_language,
            plugin_registry=plugin_registry,
        )
    else:
        cleaned_title = [""] * len(work)

    source_name = entry.source_name or Path(entry.file).stem
    result_dict: dict[str, Any] = {
        "title": cleaned_title,
        "content": cleaned_content,
        "label": work[label_col].astype(str).where(work[label_col].notna(), None).tolist(),
        "hashtags": hashtags_list,
        "mentions": mentions_list,
        "source_dataset": [source_name] * len(work),
    }
    if vars_cfg.date_column and vars_cfg.date_column in work.columns:
        result_dict["published_at"] = work[vars_cfg.date_column].tolist()

    out = pd.DataFrame(result_dict)
    if out.empty:
        return out.reset_index(drop=True)
    # Drop rows whose cleaned content became empty.
    non_empty = out["content"].astype(str).str.strip().ne("")
    if not non_empty.any():
        _LOGGER.warning("%s: the cleaning left no text in any of its %d rows.", entry.file, len(out))
    return out.loc[non_empty].reset_index(drop=True)


_SPECIAL_CHAR_RE = re.compile(r"[^\w\s]", re.UNICODE)


def _sample_pos_distribution(texts: list[str], *, language: str, limit: int = 150) -> dict[str, int]:
    """Compute sampled POS tag counts only when spaCy and its model for the language are already installed."""
    model = get_language(language).spacy_model
    if not texts or model is None:
        return {}
    try:
        if not has_spacy_model(model):
            return {}
        nlp = get_spacy_nlp(model, with_emoji=False)
        counts: Counter[str] = Counter()
        for doc in nlp.pipe(texts[:limit], batch_size=32, disable=["parser", "ner"]):
            for tok in doc:
                if not tok.is_space:
                    counts[tok.pos_] += 1
        return dict(counts.most_common(20))
    except Exception:
        return {}


def _sample_languages(texts: list[str], *, backend: str, limit: int = 150) -> dict[str, int]:
    if not texts:
        return {}
    counts: Counter[str] = Counter()
    for text in texts[:limit]:
        cleaned = text.strip()
        if len(cleaned) < 12:
            continue
        code = detect_language_code(cleaned, backend=backend)
        counts[code or "unknown"] += 1
    return dict(counts.most_common(12))


def profile_dataset(
    df: pd.DataFrame,
    *,
    text_column: str,
    label_column: str,
    max_rows: int = 2000,
    random_state: int = 42,
    detect_language: bool = False,
    language_detector: str = "fasttext",
    compute_pos: bool = False,
    language: str = DEFAULT_LANGUAGE,
) -> dict[str, Any]:
    """Thermal-safe dataset profiler (sampled, list-accumulated, pandas-3 safe)."""
    from yamelias.preprocessing.transforms import _is_emoji_char

    total_rows = len(df)
    sample = (
        df.sample(n=max_rows, random_state=random_state)
        if total_rows > max_rows
        else df
    )
    texts = sample[text_column].dropna().astype(str) if text_column in sample.columns else pd.Series(dtype=str)
    word_counts_series = texts.str.split().str.len()
    word_counts_list = [int(v) for v in word_counts_series.tolist()]
    label_counts = (
        sample[label_column].astype(str).where(sample[label_column].notna(), "(no label)").value_counts().to_dict()
        if label_column in sample.columns
        else {}
    )

    text_list = texts.tolist()
    emoji_set: set[str] = set()
    special_set: set[str] = set()
    for t in text_list[:500]:
        for ch in t:
            if _is_emoji_char(ch):
                emoji_set.add(ch)
        for ch in _SPECIAL_CHAR_RE.findall(t):
            if not _is_emoji_char(ch):
                special_set.add(ch)

    preview_cols = [c for c in (label_column, text_column) if c in df.columns]
    sample_rows: list[dict[str, Any]] = []
    if preview_cols:
        for _, row in df[preview_cols].head(8).iterrows():
            entry_row: dict[str, Any] = {}
            for col in preview_cols:
                val = str(row[col])
                entry_row[col] = (val[:157] + "...") if len(val) > 160 else val
            sample_rows.append(entry_row)

    column_info: list[dict[str, Any]] = []
    for col in df.columns:
        series = df[col]
        try:
            unique_count = int(series.nunique(dropna=True))
        except TypeError:
            unique_count = int(series.dropna().astype(str).nunique())
        column_info.append(
            {
                "column": str(col),
                "dtype": str(series.dtype),
                "non_null": int(series.notna().sum()),
                "unique_values": unique_count,
            }
        )

    return {
        "total_rows": total_rows,
        "sampled_rows": len(sample),
        "null_text_rows": int(sample[text_column].isna().sum()) if text_column in sample.columns else 0,
        "avg_word_count": round(float(word_counts_series.mean()), 2) if len(word_counts_series) else 0.0,
        "label_distribution": label_counts,
        "word_counts": word_counts_list,
        "unique_emojis": sorted(emoji_set)[:30],
        "special_chars": sorted(special_set)[:30],
        "languages": _sample_languages(text_list, backend=language_detector) if detect_language else {},
        "pos_distribution": _sample_pos_distribution(text_list, language=language) if compute_pos else {},
        "sample_rows": sample_rows,
        "column_info": column_info,
    }


def run_preprocessing(
    config: PreprocessingConfig,
    *,
    detect_language: bool = True,
    random_state: int = 42,
    plugin_registry: object | None = None,
    n_jobs: int = 1,
) -> tuple[pd.DataFrame, list[dict[str, Any]]]:
    """Run preprocessing across all datasets with post-cleaning cross-dataset dedup."""
    frames: list[pd.DataFrame] = []
    profiles: list[dict[str, Any]] = []

    for entry in config.datasets:
        raw_df = read_input_file(entry.file)
        before_profile = None
        if entry.config.generate_report:
            before_profile = profile_dataset(
                raw_df,
                text_column=entry.variables.content_text_column,
                label_column=entry.variables.label_column,
                max_rows=entry.config.report_max_rows,
                random_state=random_state,
                detect_language=detect_language,
                language_detector=entry.config.language_detector,
                compute_pos=False,
            )

        cleaned_df = preprocess_dataset(
            raw_df,
            entry,
            detect_language=detect_language,
            plugin_registry=plugin_registry,
            n_jobs=n_jobs,
        )
        frames.append(cleaned_df)

        if entry.config.generate_report:
            after_profile = profile_dataset(
                cleaned_df,
                text_column="content",
                label_column="label",
                max_rows=entry.config.report_max_rows,
                random_state=random_state,
                detect_language=False,
                compute_pos=True,
                language=entry.config.language,
            )
            profiles.append(
                {
                    "source": entry.source_name or Path(entry.file).stem,
                    "before": before_profile,
                    "after": after_profile,
                }
            )

    if not frames:
        return pd.DataFrame(columns=["title", "content", "label", "hashtags", "mentions", "source_dataset"]), profiles

    combined = pd.concat(frames, ignore_index=True)

    # Post-cleaning normalized-hash deduplication across ALL datasets (closes leakage hole).
    if config.deduplicate_across_datasets and len(combined) > 0:
        hashes = [normalized_text_hash(t, c) for t, c in zip(combined["title"], combined["content"])]
        combined = combined.loc[~pd.Series(hashes).duplicated().to_numpy()].reset_index(drop=True)

    return combined, profiles
