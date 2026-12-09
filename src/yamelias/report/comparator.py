"""Side-by-side experiment run comparator emitting structured JSON and standalone HTML."""

from __future__ import annotations

import json
import uuid
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any

import pandas as pd

from yamelias.core.errors import DataError
from yamelias.report.charts import build_run_comparison_chart
from yamelias.report.engine import ReportEngine

_EXACT_SENSITIVE_KEYS = frozenset(
    {
        "password",
        "passwd",
        "secret",
        "api_key",
        "apikey",
        "token",
        "access_token",
        "auth_token",
        "refresh_token",
    }
)
_SENSITIVE_KEY_SUFFIXES = ("_password", "_passwd", "_secret", "_api_key", "_apikey", "_token")


@dataclass(frozen=True)
class RunComparisonResult:
    run_a_dir: Path
    run_b_dir: Path
    html_path: Path
    json_path: Path
    same_input_hash: bool
    config_diffs: list[dict[str, Any]] = field(default_factory=list)
    metric_rows: list[dict[str, Any]] = field(default_factory=list)


def _is_sensitive_key(key_path: str) -> bool:
    last_seg = key_path.rsplit(".", 1)[-1].lower()
    # Strip sklearn pipeline prefix (e.g. 'TfidfVectorizer__token_pattern' -> 'token_pattern')
    leaf = last_seg.rsplit("__", 1)[-1]
    if leaf in _EXACT_SENSITIVE_KEYS:
        return True
    return leaf.endswith(_SENSITIVE_KEY_SUFFIXES)


def _sanitize_value(value: Any) -> Any:
    if isinstance(value, dict):
        return {
            k: ("***REDACTED***" if _is_sensitive_key(str(k)) else _sanitize_value(v))
            for k, v in value.items()
        }
    if isinstance(value, list):
        return [_sanitize_value(item) for item in value]
    return value


def _load_run_manifest(run_dir: Path) -> dict[str, Any]:
    manifest_path = run_dir / "manifest.json"
    if not manifest_path.is_file():
        raise DataError(
            code="YAM-DAT-007",
            origin=str(run_dir),
            cause=f"Experiment run directory is missing manifest.json: {manifest_path}",
            hint="Pass valid run directories produced by 'yamelias run'.",
        )
    try:
        data = json.loads(manifest_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise DataError(
            code="YAM-DAT-007",
            origin=str(manifest_path),
            cause=f"Could not parse manifest.json: {exc}",
        ) from exc
    if not isinstance(data, dict):
        raise DataError(
            code="YAM-DAT-007",
            origin=str(manifest_path),
            cause="Manifest JSON root must be an object.",
        )
    return data


def _flatten_dict(value: Any, prefix: str = "") -> dict[str, Any]:
    out: dict[str, Any] = {}
    if isinstance(value, dict):
        for key, item in value.items():
            full_key = f"{prefix}.{key}" if prefix else str(key)
            if _is_sensitive_key(full_key):
                continue
            if isinstance(item, dict):
                out.update(_flatten_dict(item, full_key))
            else:
                out[full_key] = _sanitize_value(item)
    elif prefix and not _is_sensitive_key(prefix):
        out[prefix] = _sanitize_value(value)
    return out


def diff_configs(cfg_a: dict[str, Any], cfg_b: dict[str, Any]) -> list[dict[str, Any]]:
    """Compute sorted key-by-key differences between two redacted config dictionaries."""
    flat_a = _flatten_dict(cfg_a)
    flat_b = _flatten_dict(cfg_b)
    all_keys = sorted(set(flat_a) | set(flat_b))
    diffs: list[dict[str, Any]] = []
    for key in all_keys:
        va = flat_a.get(key, "<unset>")
        vb = flat_b.get(key, "<unset>")
        if va != vb:
            diffs.append(
                {
                    "key": key,
                    "run_a": json.dumps(va, sort_keys=True, ensure_ascii=False)
                    if isinstance(va, (list, dict))
                    else str(va),
                    "run_b": json.dumps(vb, sort_keys=True, ensure_ascii=False)
                    if isinstance(vb, (list, dict))
                    else str(vb),
                }
            )
    return diffs


def _load_classification_results(run_dir: Path) -> pd.DataFrame:
    csv_path = run_dir / "classification" / "results.csv"
    if not csv_path.is_file():
        return pd.DataFrame()
    try:
        return pd.read_csv(csv_path, encoding="utf-8")
    except Exception as exc:
        raise DataError(
            code="YAM-DAT-007",
            origin=str(csv_path),
            cause=f"Could not parse classification results CSV: {exc}",
        ) from exc


def _safe_float(val: Any) -> float | None:
    if val is None or pd.isna(val):
        return None
    try:
        return float(val)
    except (TypeError, ValueError):
        return None


def _fmt_metric(val: float | None) -> str:
    return f"{val:.4f}" if val is not None else "—"


def _fmt_delta(a: float | None, b: float | None) -> str:
    if a is None or b is None:
        return "—"
    delta = b - a
    sign = "+" if delta > 0 else ""
    return f"{sign}{delta:.4f}"


def compare_classification_metrics(
    df_a: pd.DataFrame,
    df_b: pd.DataFrame,
) -> list[dict[str, Any]]:
    """Outer-join two classification results tables on (vectorizer, model_id) and compute deltas."""
    index_a: dict[tuple[str, str], dict[str, Any]] = {}
    index_b: dict[tuple[str, str], dict[str, Any]] = {}

    if not df_a.empty and {"vectorizer", "model_id"}.issubset(df_a.columns):
        for row in df_a.to_dict(orient="records"):
            index_a[(str(row["vectorizer"]), str(row["model_id"]))] = row
    if not df_b.empty and {"vectorizer", "model_id"}.issubset(df_b.columns):
        for row in df_b.to_dict(orient="records"):
            index_b[(str(row["vectorizer"]), str(row["model_id"]))] = row

    rows: list[dict[str, Any]] = []
    for vec, mid in sorted(set(index_a) | set(index_b)):
        ra = index_a.get((vec, mid))
        rb = index_b.get((vec, mid))
        status = "both" if (ra and rb) else ("only_a" if ra else "only_b")
        f1_a = _safe_float(ra.get("test_f1_macro")) if ra else None
        f1_b = _safe_float(rb.get("test_f1_macro")) if rb else None
        acc_a = _safe_float(ra.get("test_accuracy")) if ra else None
        acc_b = _safe_float(rb.get("test_accuracy")) if rb else None
        cv_a = _safe_float(ra.get("cv_best_score")) if ra else None
        cv_b = _safe_float(rb.get("cv_best_score")) if rb else None
        sec_a = _safe_float(ra.get("fit_seconds")) if ra else None
        sec_b = _safe_float(rb.get("fit_seconds")) if rb else None

        rows.append(
            {
                "vectorizer": vec,
                "model_id": mid,
                "status": status,
                "f1_run_a": _fmt_metric(f1_a),
                "f1_run_b": _fmt_metric(f1_b),
                "f1_delta": _fmt_delta(f1_a, f1_b),
                "acc_run_a": _fmt_metric(acc_a),
                "acc_run_b": _fmt_metric(acc_b),
                "acc_delta": _fmt_delta(acc_a, acc_b),
                "cv_delta": _fmt_delta(cv_a, cv_b),
                "fit_sec_delta": _fmt_delta(sec_a, sec_b),
            }
        )
    return rows


def _best_f1(df: pd.DataFrame) -> float | None:
    if df.empty or "test_f1_macro" not in df.columns:
        return None
    vals = [_safe_float(v) for v in df["test_f1_macro"].tolist()]
    clean = [v for v in vals if v is not None]
    return max(clean) if clean else None


def compare_runs(
    run_a: str | Path,
    run_b: str | Path,
    *,
    output_dir: str | Path = "merged_reports",
) -> RunComparisonResult:
    """Compare two experiment run directories and emit standalone HTML + structured JSON."""
    dir_a = Path(run_a).resolve()
    dir_b = Path(run_b).resolve()
    man_a = _load_run_manifest(dir_a)
    man_b = _load_run_manifest(dir_b)

    hash_a = man_a.get("input_hash")
    hash_b = man_b.get("input_hash")
    same_input_hash = bool(hash_a and hash_b and hash_a == hash_b)

    cfg_diffs = diff_configs(man_a.get("config") or {}, man_b.get("config") or {})
    df_a = _load_classification_results(dir_a)
    df_b = _load_classification_results(dir_b)
    metric_rows = compare_classification_metrics(df_a, df_b)

    best_a = _best_f1(df_a)
    best_b = _best_f1(df_b)
    best_delta = _fmt_delta(best_a, best_b)
    delta_tone = ""
    if best_a is not None and best_b is not None:
        if best_b > best_a:
            delta_tone = "pos"
        elif best_b < best_a:
            delta_tone = "neg"

    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    rep = ReportEngine(title="Experiment Run Comparison", output_dir=out_dir)
    rep.add_label("Overview", hide_label_badge=True)
    rep.add_section("Overview", "Run Summary")
    rep.add_metrics(
        "Overview",
        "Run Summary",
        [
            {"label": "Run A", "value": dir_a.name, "delta": f"git: {man_a.get('git_sha') or 'n/a'}"},
            {"label": "Run B", "value": dir_b.name, "delta": f"git: {man_b.get('git_sha') or 'n/a'}"},
            {
                "label": "Best Test F1 (B vs A)",
                "value": f"{_fmt_metric(best_b)} vs {_fmt_metric(best_a)}",
                "delta": f"delta: {best_delta}",
                "tone": delta_tone,
            },
            {
                "label": "Corpus Input Hash",
                "value": "Match" if same_input_hash else "Different",
                "delta": f"{len(cfg_diffs)} config key(s) changed",
                "tone": "pos" if same_input_hash else "neg",
            },
        ],
    )

    rep.add_label("Classification Metrics", hide_label_badge=True)
    rep.add_section("Classification Metrics", "Model-by-Model Delta (Run B - Run A)")
    if metric_rows:
        rep.add_plotly(
            "Classification Metrics",
            "Model-by-Model Delta (Run B - Run A)",
            build_run_comparison_chart(
                metric_rows,
                run_a_name=dir_a.name,
                run_b_name=dir_b.name,
            ),
            height=400,
            title="Run A vs Run B Test F1",
        )
        rep.add_table(
            "Classification Metrics",
            "Model-by-Model Delta (Run B - Run A)",
            columns=[
                "vectorizer",
                "model_id",
                "status",
                "f1_run_a",
                "f1_run_b",
                "f1_delta",
                "acc_run_a",
                "acc_run_b",
                "acc_delta",
                "cv_delta",
                "fit_sec_delta",
            ],
            rows=metric_rows,
        )
    else:
        rep.add_text(
            "Classification Metrics",
            "Model-by-Model Delta (Run B - Run A)",
            "Neither run produced classification/results.csv.",
        )

    rep.add_label("Configuration & Plugins", hide_label_badge=True)
    rep.add_section("Configuration & Plugins", "Redacted Config Differences")
    if cfg_diffs:
        rep.add_table(
            "Configuration & Plugins",
            "Redacted Config Differences",
            columns=["key", "run_a", "run_b"],
            rows=cfg_diffs,
        )
    else:
        rep.add_text(
            "Configuration & Plugins",
            "Redacted Config Differences",
            "Identical redacted configurations.",
        )

    raw_plugins_a = man_a.get("plugins")
    raw_plugins_b = man_b.get("plugins")
    for origin_dir, raw_p in ((dir_a, raw_plugins_a), (dir_b, raw_plugins_b)):
        if raw_p is not None and not isinstance(raw_p, dict):
            raise DataError(
                code="YAM-DAT-007",
                origin=str(origin_dir / "manifest.json"),
                cause=f"Manifest 'plugins' field must be an object, got {type(raw_p).__name__}.",
            )
    plugins_a = raw_plugins_a or {}
    plugins_b = raw_plugins_b or {}
    all_plugins = sorted(set(plugins_a) | set(plugins_b))
    if all_plugins:
        rep.add_section("Configuration & Plugins", "Active Plugins")
        rep.add_table(
            "Configuration & Plugins",
            "Active Plugins",
            columns=["plugin", "run_a_version", "run_b_version"],
            rows=[
                {
                    "plugin": p,
                    "run_a_version": str(plugins_a.get(p, "—")),
                    "run_b_version": str(plugins_b.get(p, "—")),
                }
                for p in all_plugins
            ],
        )

    html_path, _ = rep.render()
    stamp = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    uid = uuid.uuid4().hex[:6]
    json_path = out_dir / f"comparison_{stamp}_{uid}.json"
    json_path.write_text(
        json.dumps(
            {
                "run_a": str(dir_a),
                "run_b": str(dir_b),
                "same_input_hash": same_input_hash,
                "input_hash_a": hash_a,
                "input_hash_b": hash_b,
                "best_f1_a": best_a,
                "best_f1_b": best_b,
                "config_diffs": cfg_diffs,
                "metric_rows": metric_rows,
            },
            indent=2,
            ensure_ascii=False,
        )
        + "\n",
        encoding="utf-8",
    )

    return RunComparisonResult(
        run_a_dir=dir_a,
        run_b_dir=dir_b,
        html_path=html_path,
        json_path=json_path,
        same_input_hash=same_input_hash,
        config_diffs=cfg_diffs,
        metric_rows=metric_rows,
    )
