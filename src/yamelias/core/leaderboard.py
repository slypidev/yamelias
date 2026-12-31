"""Unified job-keyed leaderboard schema, builders, and CSV persistence."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pandas as pd

from yamelias.core.errors import DataError

LEADERBOARD_COLUMNS: tuple[str, ...] = (
    "job_id",
    "stage",
    "entry_id",
    "model_id",
    "primary_metric",
    "primary_score",
    "test_f1_macro",
    "test_accuracy",
    "eval_loss",
    "eval_perplexity",
    "mean_recall_at_k",
    "mean_mrr",
    "mean_groundedness",
    "fit_seconds",
    "device",
    "shared_split",
)

LOWER_IS_BETTER_METRICS: frozenset[str] = frozenset({"eval_loss", "eval_perplexity"})


def _num(value: Any) -> float | None:
    if value is None or pd.isna(value):
        return None
    try:
        return round(float(value), 6)
    except (TypeError, ValueError):
        return None


def _blank_row(
    *,
    job_id: str,
    stage: str,
    entry_id: str,
    model_id: str,
    primary_metric: str,
    primary_score: float | None,
    device: str = "",
    shared_split: bool = False,
) -> dict[str, Any]:
    row: dict[str, Any] = {col: None for col in LEADERBOARD_COLUMNS}
    row.update(
        {
            "job_id": job_id,
            "stage": stage,
            "entry_id": entry_id,
            "model_id": model_id,
            "primary_metric": primary_metric,
            "primary_score": primary_score,
            "device": device,
            "shared_split": bool(shared_split),
        }
    )
    return row


def classification_leaderboard_rows(
    results_df: pd.DataFrame,
    ensemble_df: pd.DataFrame | None = None,
    *,
    job_id: str = "classification",
    device: str = "",
    shared_split: bool = False,
) -> list[dict[str, Any]]:
    """Convert classical classification and ensemble results tables into unified leaderboard rows."""
    rows: list[dict[str, Any]] = []
    if not results_df.empty:
        for rec in results_df.to_dict(orient="records"):
            vec = str(rec.get("vectorizer", ""))
            mid = str(rec.get("model_id", ""))
            mname = str(rec.get("model_name") or mid)
            f1 = _num(rec.get("test_f1_macro"))
            row = _blank_row(
                job_id=job_id,
                stage="classification",
                entry_id=f"{vec}:{mid}",
                model_id=f"{vec} · {mname}",
                primary_metric="test_f1_macro",
                primary_score=f1,
                device=device,
                shared_split=shared_split,
            )
            row["test_f1_macro"] = f1
            row["test_accuracy"] = _num(rec.get("test_accuracy"))
            row["fit_seconds"] = _num(rec.get("fit_seconds"))
            rows.append(row)
    if ensemble_df is not None and not ensemble_df.empty:
        for rec in ensemble_df.to_dict(orient="records"):
            ens_id = str(rec.get("ensemble_id", "ensemble"))
            f1 = _num(rec.get("test_f1_macro"))
            row = _blank_row(
                job_id=job_id,
                stage="classification",
                entry_id=ens_id,
                model_id=ens_id,
                primary_metric="test_f1_macro",
                primary_score=f1,
                device=device,
                shared_split=shared_split,
            )
            row["test_f1_macro"] = f1
            row["test_accuracy"] = _num(rec.get("test_accuracy"))
            row["fit_seconds"] = _num(rec.get("fit_seconds"))
            rows.append(row)
    return rows


def llm_leaderboard_rows(
    metrics: dict[str, Any],
    *,
    job_id: str = "llm",
    shared_split: bool = False,
) -> list[dict[str, Any]]:
    """Convert LLM run metrics into a unified leaderboard row keyed by ``job_id``."""
    task = str(metrics.get("task") or "classification")
    mode = str(metrics.get("mode") or "")
    base_model = str(metrics.get("base_model") or "")
    model_id = f"{mode}:{base_model}" if mode and base_model else (base_model or mode or "llm")
    if task == "instruction_sft":
        primary_metric = "eval_loss"
        primary_score = _num(metrics.get("eval_loss"))
    else:
        primary_metric = "test_f1_macro"
        primary_score = _num(metrics.get("test_f1_macro"))
    row = _blank_row(
        job_id=job_id,
        stage="llm",
        entry_id=task,
        model_id=model_id,
        primary_metric=primary_metric,
        primary_score=primary_score,
        device=str(metrics.get("device_used") or ""),
        shared_split=shared_split if task != "instruction_sft" else False,
    )
    row["test_f1_macro"] = _num(metrics.get("test_f1_macro"))
    row["test_accuracy"] = _num(metrics.get("test_accuracy"))
    row["eval_loss"] = _num(metrics.get("eval_loss"))
    row["eval_perplexity"] = _num(metrics.get("eval_perplexity"))
    row["fit_seconds"] = _num(metrics.get("train_seconds"))
    return [row]


def deep_learning_leaderboard_rows(
    metrics: dict[str, Any],
    *,
    job_id: str = "deep_learning",
    shared_split: bool = False,
) -> list[dict[str, Any]]:
    """Convert the metrics of a neural classifier into a unified leaderboard row keyed by ``job_id``."""
    architecture = str(metrics.get("architecture") or "deep_learning")
    representation = str(metrics.get("representation") or "")
    f1 = _num(metrics.get("test_f1_macro"))
    row = _blank_row(
        job_id=job_id,
        stage="deep_learning",
        entry_id=architecture,
        model_id=f"{architecture} · {representation}" if representation else architecture,
        primary_metric="test_f1_macro",
        primary_score=f1,
        device=str(metrics.get("device_used") or ""),
        shared_split=shared_split,
    )
    row["test_f1_macro"] = f1
    row["test_accuracy"] = _num(metrics.get("test_accuracy"))
    row["fit_seconds"] = _num(metrics.get("fit_seconds"))
    return [row]


def rag_leaderboard_rows(
    metrics: dict[str, Any],
    *,
    job_id: str = "rag",
) -> list[dict[str, Any]]:
    """Convert RAG evaluation metrics into a unified leaderboard row keyed by ``job_id``."""
    retrieval = str(metrics.get("retrieval_mode") or "rag")
    generator = str(metrics.get("generator_model") or "")
    model_id = f"{retrieval} · {generator}" if generator else retrieval
    recall = _num(metrics.get("mean_recall_at_k"))
    grounded = _num(metrics.get("mean_groundedness"))
    top_score = _num(metrics.get("mean_top_score"))
    if recall is not None:
        primary_metric, primary_score = "mean_recall_at_k", recall
    elif grounded is not None:
        primary_metric, primary_score = "mean_groundedness", grounded
    else:
        primary_metric, primary_score = "mean_top_score", top_score
    row = _blank_row(
        job_id=job_id,
        stage="rag",
        entry_id="rag",
        model_id=model_id,
        primary_metric=primary_metric,
        primary_score=primary_score,
        device=str(metrics.get("device_used") or ""),
        shared_split=False,
    )
    row["mean_recall_at_k"] = recall
    row["mean_mrr"] = _num(metrics.get("mean_mrr"))
    row["mean_groundedness"] = grounded
    row["fit_seconds"] = _num(metrics.get("index_build_seconds"))
    return [row]


def _sort_key(row: dict[str, Any]) -> tuple[str, int, float, str]:
    score = _num(row.get("primary_score"))
    metric = str(row.get("primary_metric") or "")
    if score is None:
        return (str(row.get("job_id") or ""), 1, 0.0, str(row.get("entry_id") or ""))
    ordered = score if metric in LOWER_IS_BETTER_METRICS else -score
    return (str(row.get("job_id") or ""), 0, ordered, str(row.get("entry_id") or ""))


def write_leaderboard_csv(rows: list[dict[str, Any]], path: str | Path) -> Path:
    """Sort and write unified leaderboard rows to ``path`` with canonical column order."""
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    ordered_rows = sorted(rows, key=_sort_key)
    df = pd.DataFrame(ordered_rows, columns=list(LEADERBOARD_COLUMNS))
    df.to_csv(out_path, index=False, encoding="utf-8")
    return out_path


def read_leaderboard_csv(path: str | Path) -> pd.DataFrame:
    """Read a unified ``leaderboard.csv``, raising ``YAM-DAT-007`` on parse errors."""
    csv_path = Path(path)
    if not csv_path.is_file():
        return pd.DataFrame(columns=list(LEADERBOARD_COLUMNS))
    try:
        return pd.read_csv(csv_path, encoding="utf-8")
    except Exception as exc:
        raise DataError(
            code="YAM-DAT-007",
            origin=str(csv_path),
            cause=f"Could not parse leaderboard CSV: {exc}",
        ) from exc
