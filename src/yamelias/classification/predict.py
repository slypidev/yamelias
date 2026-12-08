"""Integrity-verified model loading and inference for trained yamelias classifiers.

Note on threat model: SHA-256 verification against ``manifest.json`` detects file
corruption or accidental artifact swaps when the manifest comes from a trusted run
location. Because ``.joblib`` uses pickle, never load a model + manifest pair from
an untrusted third party.
"""

from __future__ import annotations

import hashlib
import hmac
import io
import json
from pathlib import Path
from typing import Any, Sequence

import joblib
import numpy as np
import pandas as pd

from yamelias.core.config import DatasetCleaningConfig
from yamelias.core.errors import DataError, StepExecutionError
from yamelias.core.splitting import compose_text_series
from yamelias.preprocessing.io import read_input_file
from yamelias.preprocessing.transforms import clean_text_pipeline


def _resolve_manifest_path(model_path: Path, manifest_path: str | Path | None) -> Path:
    if manifest_path is not None:
        return Path(manifest_path)
    candidates = [
        model_path.parent.parent / "manifest.json",
        model_path.parent / "manifest.json",
    ]
    for candidate in candidates:
        if candidate.is_file():
            return candidate
    raise StepExecutionError(
        code="YAM-RUN-006",
        origin=str(model_path),
        cause=f"No manifest.json found alongside model '{model_path.name}'.",
        hint="Pass --manifest pointing to a trusted run manifest.json to verify SHA-256 integrity.",
    )


def _extract_cleaning_config(manifest: dict[str, Any]) -> DatasetCleaningConfig | None:
    meta = manifest.get("model_metadata") or {}
    raw_clean = meta.get("cleaning_config")
    if isinstance(raw_clean, dict):
        return DatasetCleaningConfig.model_validate(raw_clean)
    cfg = manifest.get("config") or {}
    prep = cfg.get("preprocessing") or {}
    datasets = prep.get("datasets") or []
    if datasets and isinstance(datasets[0], dict) and isinstance(datasets[0].get("config"), dict):
        return DatasetCleaningConfig.model_validate(datasets[0]["config"])
    return None


def verify_and_load_model(
    model_path: str | Path,
    *,
    manifest_path: str | Path | None = None,
) -> tuple[Any, list[str], DatasetCleaningConfig | None]:
    """Read ``.joblib`` bytes once, verify SHA-256 against ``manifest.json``, then load from memory."""
    m_path = Path(model_path)
    if not m_path.is_file():
        raise StepExecutionError(
            code="YAM-RUN-006",
            origin=str(m_path),
            cause=f"Model file not found: {m_path}",
        )

    man_path = _resolve_manifest_path(m_path, manifest_path)
    if not man_path.is_file():
        raise StepExecutionError(
            code="YAM-RUN-006",
            origin=str(man_path),
            cause=f"Manifest file not found: {man_path}",
        )

    try:
        manifest = json.loads(man_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise StepExecutionError(
            code="YAM-RUN-006",
            origin=str(man_path),
            cause=f"Could not parse manifest.json: {exc}",
        ) from exc

    artifacts = manifest.get("artifacts") or {}
    artifact_key = f"model:{m_path.stem}"
    expected_sha = artifacts.get(artifact_key)
    if not isinstance(expected_sha, str) or len(expected_sha) != 64:
        raise StepExecutionError(
            code="YAM-RUN-006",
            origin=artifact_key,
            cause=f"Model '{artifact_key}' has no recorded SHA-256 in '{man_path}'.",
            hint="Refusing to unpickle an unverified .joblib artifact.",
        )

    # Read bytes once and hash+load from the same buffer (eliminates TOCTOU window).
    raw_bytes = m_path.read_bytes()
    actual_sha = hashlib.sha256(raw_bytes).hexdigest()
    if not hmac.compare_digest(actual_sha.lower(), expected_sha.lower()):
        raise StepExecutionError(
            code="YAM-RUN-006",
            origin=str(m_path),
            cause="Model SHA-256 digest does not match manifest.json (file may be tampered or corrupted).",
            hint="Refusing to unpickle modified .joblib file.",
        )

    model = joblib.load(io.BytesIO(raw_bytes))
    meta = manifest.get("model_metadata") or {}
    label_classes = [str(c) for c in (meta.get("label_classes") or [])]
    cleaning_cfg = _extract_cleaning_config(manifest)
    return model, label_classes, cleaning_cfg


def _decode_predictions(raw_preds: np.ndarray, label_classes: list[str]) -> list[str]:
    if not label_classes:
        return [str(val) for val in raw_preds.tolist()]
    decoded: list[str] = []
    for val in raw_preds.tolist():
        if isinstance(val, (int, np.integer)) and 0 <= int(val) < len(label_classes):
            decoded.append(label_classes[int(val)])
        else:
            decoded.append(str(val))
    return decoded


def predict_texts(
    texts: Sequence[str],
    *,
    model_path: str | Path,
    manifest_path: str | Path | None = None,
    apply_cleaning: bool = True,
) -> pd.DataFrame:
    """Verify model integrity, apply training cleaning config, and predict labels."""
    # Always verify & load model BEFORE checking empty input so bad paths never report false success.
    model, label_classes, cleaning_cfg = verify_and_load_model(
        model_path, manifest_path=manifest_path
    )
    if not texts:
        return pd.DataFrame(columns=["text", "predicted_label", "confidence"])

    raw_list = [str(t) for t in texts]
    if apply_cleaning and cleaning_cfg is not None:
        prepared = [
            clean_text_pipeline(t, cleaning_cfg, detect_language=False) for t in raw_list
        ]
    else:
        prepared = raw_list

    series = pd.Series(prepared)
    raw_preds = np.asarray(model.predict(series))
    decoded = _decode_predictions(raw_preds, label_classes)

    out: dict[str, Any] = {
        "text": raw_list,
        "predicted_label": decoded,
        "confidence": [None] * len(raw_list),
    }
    if hasattr(model, "predict_proba"):
        try:
            probs = np.asarray(model.predict_proba(series))
            out["confidence"] = [round(float(row.max()), 6) for row in probs]
            for idx, cls_name in enumerate(label_classes):
                if idx < probs.shape[1]:
                    out[f"prob_{cls_name}"] = [round(float(row[idx]), 6) for row in probs]
        except (AttributeError, NotImplementedError):
            pass
    return pd.DataFrame(out)


def predict_file(
    input_path: str | Path,
    *,
    model_path: str | Path,
    text_column: str = "content",
    title_column: str | None = None,
    manifest_path: str | Path | None = None,
    output_path: str | Path | None = None,
    apply_cleaning: bool = True,
) -> pd.DataFrame:
    """Run verified inference on a CSV/Excel/JSON/Parquet dataset and optionally save predictions."""
    df = read_input_file(input_path)
    if text_column not in df.columns:
        raise DataError(
            code="YAM-DAT-003",
            origin=f"{input_path}:{text_column}",
            cause=f"Text column '{text_column}' not found in input file.",
            hint=f"Available columns: {list(df.columns)}.",
        )

    texts = compose_text_series(df, title_column=title_column, content_column=text_column).tolist()
    preds_df = predict_texts(
        texts,
        model_path=model_path,
        manifest_path=manifest_path,
        apply_cleaning=apply_cleaning,
    )
    result = df.reset_index(drop=True).copy()
    for col in preds_df.columns:
        if col != "text":
            result[col] = preds_df[col]

    if output_path is not None:
        out = Path(output_path)
        out.parent.mkdir(parents=True, exist_ok=True)
        if out.suffix.lower() == ".parquet":
            result.to_parquet(out, index=False)
        elif out.suffix.lower() == ".json":
            result.to_json(out, orient="records", force_ascii=False, indent=2)
        else:
            result.to_csv(out, index=False, encoding="utf-8")

    return result
