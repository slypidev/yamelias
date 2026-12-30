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
import logging
from collections.abc import Iterable, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from pydantic import ValidationError

from yamelias.core.config import DatasetCleaningConfig, PluginsConfig
from yamelias.core.errors import ConfigError, DataError, PluginError, StepExecutionError
from yamelias.core.io import read_input_file
from yamelias.core.plugins import PluginRegistry
from yamelias.preprocessing.registry import list_builtin_transforms
from yamelias.preprocessing.transforms import clean_text_pipeline

_LOGGER = logging.getLogger(__name__)


def _resolve_manifest_path(model_path: Path, manifest_path: str | Path | None) -> Path:
    if manifest_path is not None:
        return Path(manifest_path)
    candidates = [
        model_path.parent / "manifest.json",
        model_path.parent.parent / "manifest.json",
        model_path.parent.parent.parent / "manifest.json",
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


def _resolve_dataset_cleaning_entry(
    manifest: dict[str, Any],
    *,
    cleaning_dataset: str | None = None,
) -> dict[str, Any] | None:
    meta = manifest.get("model_metadata") or {}
    by_ds = meta.get("cleaning_configs_by_dataset")
    if isinstance(by_ds, dict) and by_ds:
        if cleaning_dataset is not None:
            if cleaning_dataset not in by_ds:
                raise ConfigError(
                    code="YAM-CFG-012",
                    origin="--cleaning-dataset",
                    cause=f"Unknown cleaning dataset '{cleaning_dataset}' in manifest.",
                    hint=f"Available datasets: {', '.join(sorted(by_ds))}.",
                )
            entry = by_ds[cleaning_dataset]
            return entry if isinstance(entry, dict) else None
        entries = [v for v in by_ds.values() if isinstance(v, dict)]
        if entries and all(e == entries[0] for e in entries[1:]):
            return entries[0]
        if len(entries) > 1:
            raise ConfigError(
                code="YAM-CFG-012",
                origin="predict",
                cause="Training datasets used different cleaning rules, so predict cannot guess which one to apply.",
                hint=f"Pass cleaning_dataset / --cleaning-dataset ({', '.join(sorted(by_ds))}), or use --no-clean.",
            )
    elif cleaning_dataset is not None:
        raise ConfigError(
            code="YAM-CFG-012",
            origin="--cleaning-dataset",
            cause=f"Manifest has no per-dataset cleaning entries for '{cleaning_dataset}'.",
            hint="Omit --cleaning-dataset for single-dataset or legacy manifests.",
        )
    return None


def _extract_cleaning_config(
    manifest: dict[str, Any],
    *,
    cleaning_dataset: str | None = None,
) -> DatasetCleaningConfig | None:
    resolved = _resolve_dataset_cleaning_entry(manifest, cleaning_dataset=cleaning_dataset)
    if resolved is not None:
        raw_clean = resolved.get("cleaning_config")
        return DatasetCleaningConfig.model_validate(raw_clean) if isinstance(raw_clean, dict) else None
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


def _extract_cleaning_extras(
    manifest: dict[str, Any],
    *,
    cleaning_dataset: str | None = None,
) -> tuple[list[str], list[str]]:
    """Extract persisted ``extra_stopwords`` and required preprocessor plugin names."""
    resolved = _resolve_dataset_cleaning_entry(manifest, cleaning_dataset=cleaning_dataset)
    if resolved is not None:
        return (
            [str(w) for w in (resolved.get("extra_stopwords") or [])],
            [str(p) for p in (resolved.get("preprocessor_plugins") or [])],
        )
    meta = manifest.get("model_metadata") or {}
    extra_sw = [str(w) for w in (meta.get("extra_stopwords") or [])]
    if not extra_sw:
        cfg = manifest.get("config") or {}
        datasets = (cfg.get("preprocessing") or {}).get("datasets") or []
        if datasets and isinstance(datasets[0], dict):
            vars_cfg = datasets[0].get("variables") or {}
            extra_sw = [str(w) for w in (vars_cfg.get("stopwords") or [])]

    req_plugins = [str(p) for p in (meta.get("preprocessor_plugins") or [])]
    return extra_sw, req_plugins


def _extract_text_columns(manifest: dict[str, Any]) -> tuple[str, str | None]:
    """Return the text and title columns of the training. Old runs do not say if there were titles."""
    trained = (manifest.get("config") or {}).get("classification") or {}
    meta = manifest.get("model_metadata") or {}
    title = meta["title_column"] if "title_column" in meta else trained.get("title_column")
    return trained.get("content_column") or "content", title


def _choose_title_column(asked: str | None, trained: str | None, available: list[str], *, origin: str) -> str | None:
    """Use the column that was asked for, or else the one of the training. An empty name means no title."""
    if asked and asked not in available:
        raise DataError(
            code="YAM-DAT-003",
            origin=f"{origin}:{asked}",
            cause=f"Title column '{asked}' not found in input file.",
            hint=f"Available columns: {available}.",
        )
    if asked is None and trained and trained not in available:
        _LOGGER.warning(
            "The model learned from titles, but '%s' has no column '%s': predictions may be worse. "
            "Choose the title with --title-column, or use --title-column \"\" if there is none.",
            origin,
            trained,
        )
        return None
    return (trained if asked is None else asked) or None


def _check_required_preprocessor_plugins(
    cleaning_cfg: DatasetCleaningConfig | None,
    required_plugins: list[str],
    plugin_registry: PluginRegistry | None,
) -> None:
    if cleaning_cfg is None:
        return
    builtins = set(list_builtin_transforms())
    custom_in_transforms = [
        name for name in (cleaning_cfg.transforms or []) if name not in builtins
    ]
    needed = sorted(set(custom_in_transforms) | set(required_plugins))
    if not needed:
        return
    if plugin_registry is None:
        raise PluginError(
            code="YAM-PLG-006",
            origin="predict",
            cause=f"Training run used preprocessor plugin(s) {needed}, but no plugin_registry was supplied.",
            hint="Pass a PluginRegistry with the required preprocessor plugins or --no-clean if inputs are pre-cleaned.",
        )
    available = {spec.name for spec in plugin_registry.list_by_kind("preprocessor")}
    missing = [name for name in needed if name not in available]
    if missing:
        raise PluginError(
            code="YAM-PLG-006",
            origin="predict",
            cause=f"Missing required preprocessor plugin(s) for inference cleaning parity: {missing}.",
            hint="Enable these plugins in your PluginRegistry or pass --no-clean for pre-cleaned inputs.",
        )


@dataclass(frozen=True)
class VerifiedModelBundle:
    model: Any
    label_classes: list[str]
    cleaning_config: DatasetCleaningConfig | None = None
    extra_stopwords: list[str] = field(default_factory=list)
    required_plugins: list[str] = field(default_factory=list)
    text_column: str = "content"
    title_column: str | None = None


def load_verified_model_bundle(
    model_path: str | Path,
    *,
    manifest_path: str | Path | None = None,
    cleaning_dataset: str | None = None,
    load_cleaning: bool = True,
) -> VerifiedModelBundle:
    """Read ``.joblib`` bytes once, verify SHA-256 against ``manifest.json``, and return bundle."""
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
    candidate_keys = (f"model:{m_path.stem}", f"ensemble:{m_path.stem}")
    artifact_key = candidate_keys[0]
    expected_sha: Any = None
    for key in candidate_keys:
        if key in artifacts:
            artifact_key = key
            expected_sha = artifacts.get(key)
            break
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
    cleaning_cfg = _extract_cleaning_config(manifest, cleaning_dataset=cleaning_dataset) if load_cleaning else None
    extra_stopwords, required_plugins = (
        _extract_cleaning_extras(manifest, cleaning_dataset=cleaning_dataset) if load_cleaning else ([], [])
    )
    text_column, title_column = _extract_text_columns(manifest)
    return VerifiedModelBundle(
        model=model,
        label_classes=label_classes,
        cleaning_config=cleaning_cfg,
        extra_stopwords=extra_stopwords,
        required_plugins=required_plugins,
        text_column=text_column,
        title_column=title_column,
    )


def load_manifest_plugin_registry(
    model_path: str | Path,
    *,
    manifest_path: str | Path | None = None,
    entry_points: Iterable[Any] | None = None,
) -> PluginRegistry | None:
    """Load allow-listed plugins declared in the trusted run manifest for CLI inference parity."""
    m_path = Path(model_path)
    if not m_path.is_file():
        return None
    try:
        man_path = _resolve_manifest_path(m_path, manifest_path)
        if not man_path.is_file():
            return None
        manifest = json.loads(man_path.read_text(encoding="utf-8"))
    except (StepExecutionError, OSError, json.JSONDecodeError):
        return None

    raw_plugins = (manifest.get("config") or {}).get("plugins")
    if not isinstance(raw_plugins, dict):
        return None
    try:
        plugins_cfg = PluginsConfig.model_validate(raw_plugins)
    except ValidationError as exc:
        raise ConfigError(
            code="YAM-CFG-001",
            origin="manifest.config.plugins",
            cause=f"Invalid plugins configuration in manifest: {exc.errors()[0].get('msg', str(exc))}",
        ) from exc
    if not plugins_cfg.enabled and not plugins_cfg.required:
        return None

    registry = PluginRegistry()
    registry.load_from_entry_points(plugins_cfg, entry_points=entry_points)
    return registry


def verify_and_load_model(
    model_path: str | Path,
    *,
    manifest_path: str | Path | None = None,
) -> tuple[Any, list[str], DatasetCleaningConfig | None]:
    """Read ``.joblib`` bytes once, verify SHA-256 against ``manifest.json``, then load from memory."""
    bundle = load_verified_model_bundle(model_path, manifest_path=manifest_path)
    return bundle.model, bundle.label_classes, bundle.cleaning_config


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


def _predict_prepared_series(
    raw_list: list[str],
    prepared_list: list[str],
    *,
    model: Any,
    label_classes: list[str],
) -> pd.DataFrame:
    series = pd.Series(prepared_list)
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


def predict_texts(
    texts: Sequence[str],
    *,
    model_path: str | Path,
    manifest_path: str | Path | None = None,
    apply_cleaning: bool = True,
    cleaning_dataset: str | None = None,
    plugin_registry: PluginRegistry | None = None,
) -> pd.DataFrame:
    """Verify model integrity, apply training cleaning config, and predict labels."""
    # Always verify & load model BEFORE checking empty input so bad paths never report false success.
    bundle = load_verified_model_bundle(
        model_path,
        manifest_path=manifest_path,
        cleaning_dataset=cleaning_dataset,
        load_cleaning=apply_cleaning,
    )
    if apply_cleaning:
        _check_required_preprocessor_plugins(
            bundle.cleaning_config, bundle.required_plugins, plugin_registry
        )
    if not texts:
        return pd.DataFrame(columns=["text", "predicted_label", "confidence"])

    raw_list = [str(t) for t in texts]
    if apply_cleaning and bundle.cleaning_config is not None:
        prepared = [
            clean_text_pipeline(
                t,
                bundle.cleaning_config,
                extra_stopwords=bundle.extra_stopwords,
                detect_language=False,
                plugin_registry=plugin_registry,
            )
            for t in raw_list
        ]
    else:
        prepared = raw_list

    return _predict_prepared_series(
        raw_list, prepared, model=bundle.model, label_classes=bundle.label_classes
    )


def predict_file(
    input_path: str | Path,
    *,
    model_path: str | Path,
    text_column: str | None = None,
    title_column: str | None = None,
    manifest_path: str | Path | None = None,
    output_path: str | Path | None = None,
    apply_cleaning: bool = True,
    cleaning_dataset: str | None = None,
    plugin_registry: PluginRegistry | None = None,
) -> pd.DataFrame:
    """Run verified inference on a CSV/Excel/JSON/Parquet dataset and optionally save predictions.

    Without ``text_column`` or ``title_column`` it reads the columns that the model was trained with.
    """
    df = read_input_file(input_path)
    bundle = load_verified_model_bundle(
        model_path,
        manifest_path=manifest_path,
        cleaning_dataset=cleaning_dataset,
        load_cleaning=apply_cleaning,
    )
    text_column = bundle.text_column if text_column is None else text_column
    if text_column not in df.columns:
        raise DataError(
            code="YAM-DAT-003",
            origin=f"{input_path}:{text_column}",
            cause=f"Text column '{text_column}' not found in input file.",
            hint=f"Choose it with --text-column. Available columns: {list(df.columns)}.",
        )
    title_column = _choose_title_column(title_column, bundle.title_column, list(df.columns), origin=str(input_path))
    if apply_cleaning:
        _check_required_preprocessor_plugins(
            bundle.cleaning_config, bundle.required_plugins, plugin_registry
        )

    result = df.reset_index(drop=True).copy()
    if result.empty:
        for col in ("predicted_label", "confidence"):
            result[col] = pd.Series(dtype=object)
    else:
        raw_content = result[text_column].fillna("").astype(str).tolist()
        raw_title = result[title_column].fillna("").astype(str).tolist() if title_column else None

        if apply_cleaning and bundle.cleaning_config is not None:
            # Clean title and content separately (matching training preprocessing/pipeline.py).
            clean_content = [
                clean_text_pipeline(
                    c,
                    bundle.cleaning_config,
                    extra_stopwords=bundle.extra_stopwords,
                    detect_language=False,
                    plugin_registry=plugin_registry,
                )
                for c in raw_content
            ]
            if raw_title is not None:
                clean_title = [
                    clean_text_pipeline(
                        t,
                        bundle.cleaning_config,
                        extra_stopwords=bundle.extra_stopwords,
                        detect_language=False,
                        plugin_registry=plugin_registry,
                    )
                    for t in raw_title
                ]
                prepared = [f"{t} {c}".strip() for t, c in zip(clean_title, clean_content)]
                raw_combined = [f"{t} {c}".strip() for t, c in zip(raw_title, raw_content)]
            else:
                prepared = clean_content
                raw_combined = raw_content
        else:
            if raw_title is not None:
                raw_combined = [f"{t} {c}".strip() for t, c in zip(raw_title, raw_content)]
            else:
                raw_combined = raw_content
            prepared = raw_combined

        preds_df = _predict_prepared_series(
            raw_combined, prepared, model=bundle.model, label_classes=bundle.label_classes
        )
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
