"""Pydantic v2 YAML configuration loader, env-var expansion, and pre-flight validator."""

from __future__ import annotations

import os
import re
from datetime import date, datetime
from pathlib import Path
from typing import Annotated, Any, Literal
from urllib.parse import urlparse

import yaml
from pydantic import (
    BaseModel,
    BeforeValidator,
    ConfigDict,
    Field,
    SecretStr,
    SerializerFunctionWrapHandler,
    field_validator,
    model_serializer,
    model_validator,
)

from yamelias.core.errors import ConfigError
from yamelias.core.language import DEFAULT_LANGUAGE, get_language, parse_language
from yamelias.core.llm_presets import changed_values, expand_preset, find_preset
from yamelias.core.options import validate_settings

_ENV_VAR_PATTERN = re.compile(r"\$\{([A-Za-z_][A-Za-z0-9_]*)(?::-(.*?))?\}")
_CV_NO_RANDOM_STATE = {"group_kfold", "leave_one_out", "time_series_split"}
_CV_NO_SHUFFLE = {"group_kfold", "leave_one_out", "time_series_split", "repeated_stratified_kfold"}


def expand_env_vars(value: Any, *, origin: str = "") -> Any:
    """Recursively expand ``${VAR}`` and ``${VAR:-default}`` placeholders."""
    if isinstance(value, str):
        def _replace(match: re.Match[str]) -> str:
            var_name, default_value = match.group(1), match.group(2)
            env_value = os.environ.get(var_name)
            if env_value is not None and env_value != "":
                return env_value
            if default_value is not None:
                return default_value
            raise ConfigError(
                code="YAM-CFG-002",
                origin=origin or var_name,
                cause=f"Required environment variable '{var_name}' is not set.",
                hint=f"Export '{var_name}' in your shell or provide a default like '${{{var_name}:-value}}'.",
            )

        return _ENV_VAR_PATTERN.sub(_replace, value)
    if isinstance(value, list):
        return [expand_env_vars(item, origin=f"{origin}[{idx}]") for idx, item in enumerate(value)]
    if isinstance(value, dict):
        return {
            key: expand_env_vars(val, origin=f"{origin}.{key}" if origin else str(key))
            for key, val in value.items()
        }
    return value


def _check_literal_passwords(raw: Any, origin: str = "") -> None:
    """Reject literal plaintext password / api_key values (including inline defaults) in YAML configs."""
    if isinstance(raw, dict):
        for key, val in raw.items():
            path = f"{origin}.{key}" if origin else str(key)
            key_lower = str(key).lower()
            if key_lower in {"password", "api_key", "secret_key", "access_token"} and isinstance(val, str):
                stripped = val.strip()
                if stripped:
                    match = _ENV_VAR_PATTERN.fullmatch(stripped)
                    if match is None or (match.group(2) is not None and match.group(2).strip() != ""):
                        raise ConfigError(
                            code="YAM-CFG-003",
                            origin=path,
                            cause=f"Literal plaintext secret detected in YAML field '{key}'.",
                            hint="Use an environment variable placeholder such as '${YAMELIAS_DB_PASSWORD}' without an embedded secret default.",
                        )
            else:
                _check_literal_passwords(val, path)
    elif isinstance(raw, list):
        for idx, item in enumerate(raw):
            _check_literal_passwords(item, f"{origin}[{idx}]")


def _default_n_jobs() -> int:
    return min(4, os.cpu_count() or 1)


class RuntimeConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    n_jobs: int = Field(default_factory=_default_n_jobs, ge=1)
    random_state: int = 42
    experiments_dir: str = "experiments"
    parallel_stages: bool = False
    device: Literal["auto", "cpu", "cuda"] = "auto"
    benchmark: bool = False
    cache_pipelines: bool = True
    shared_split: bool = False


class PluginsConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    enabled: list[str] = Field(default_factory=list)
    disabled: list[str] = Field(default_factory=list)
    required: list[str] = Field(default_factory=list)


class StorageConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    backend: Literal["sqlite", "parquet", "mysql"] = "sqlite"
    path: str = "experiments/yamelias_corpus.db"
    table: str = "corpus"
    write_mode: Literal["replace", "append"] = "replace"
    chunk_size: int = Field(default=5000, ge=100)
    host: str = "localhost"
    port: int = Field(default=3306, ge=1, le=65535)
    name: str = "yamelias_corpus"
    user: str = "yamelias"
    password: SecretStr | None = None

    @model_validator(mode="after")
    def _validate_mysql_requirements(self) -> StorageConfig:
        if self.backend == "mysql" and self.password is None:
            raise ValueError("MySQL storage backend requires 'password' (via ${ENV_VAR}).")
        return self


def _check_words(value: Any) -> Any:
    """YAML reads some words, such as no, as true or false, and here they are often the ones that matter."""
    words = [*value, *value.values()] if isinstance(value, dict) else value if isinstance(value, list) else []
    if any(isinstance(word, bool) for word in words):
        raise ValueError("YAML reads no, yes, on and off as true or false: write those words in quotes, as in 'no'.")
    if isinstance(value, dict) and any(not str(word).strip() for word in value):
        raise ValueError("The word to replace cannot be empty.")
    return value


LanguageCode = Annotated[str, BeforeValidator(parse_language)]
# auto: what suits the language. true: always. false: never. Or the words to use instead.
WordsChoice = Annotated[Literal["auto"] | bool | list[str], BeforeValidator(_check_words)]
ReplacementsChoice = Annotated[Literal["auto"] | bool | dict[str, str], BeforeValidator(_check_words)]


OLD_CLEANING_NAMES = {"filter_english": "filter_language"}


class DatasetCleaningConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    lowercase: bool = True
    language: LanguageCode = DEFAULT_LANGUAGE
    remove_stopwords: WordsChoice = "auto"
    keep_negations: WordsChoice = "auto"
    filter_language: Literal["auto"] | bool = "auto"
    language_detector: Literal["fasttext", "langdetect", "langid"] = "fasttext"
    preserve_emojis: bool = True
    clean_n: bool = True
    clean_t: bool = True
    clean_links: bool = True
    fix_contractions: ReplacementsChoice = "auto"
    remove_whitespace: bool = True
    custom_stopwords: bool = False
    separate_hashtags_mentions: bool = True
    strip_hashtags_mentions_from_text: bool = False
    generate_report: bool = False
    report_max_rows: int = Field(default=2000, ge=10)
    prepare_dataset: bool = True
    transforms: list[str] | None = None

    @model_validator(mode="before")
    @classmethod
    def _accept_old_name(cls, data: Any) -> Any:
        if not isinstance(data, dict):
            return data
        for old, new in OLD_CLEANING_NAMES.items():
            if old in data and new in data:
                raise ValueError(f"{old} is the old name of {new}: use only {new}.")
        return {OLD_CLEANING_NAMES.get(key, key): value for key, value in data.items()}


class DatasetVariablesConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    title_column: str | None = "title"
    content_text_column: str = "content_text"
    label_column: str = "label"
    date_column: str | None = None
    stopwords: list[str] = Field(default_factory=list)


BalanceStrategy = Literal["equal_undersample", "cap_per_class", "none"]


class DatasetPrepareConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    dropna: bool = True
    drop_duplicates: bool = True
    drop_cols: list[str] = Field(default_factory=list)
    constant_label: str | None = Field(default=None, min_length=1)
    filter_rows: dict[str, Any] = Field(default_factory=dict)
    mapping_data: dict[str, dict[str, str]] = Field(default_factory=dict)
    unmapped_label_policy: Literal["error", "drop"] = "error"
    reduce_to_cols: list[str] = Field(default_factory=list)
    drop_duplicates_on_col: list[str] = Field(default_factory=list)

    @field_validator("constant_label")
    @classmethod
    def _validate_constant_label(cls, value: str | None) -> str | None:
        if value is not None and not value.strip():
            raise ValueError("prepare.constant_label must be a non-empty string.")
        return value

    @model_validator(mode="before")
    @classmethod
    def _coerce_null_collections(cls, data: Any) -> Any:
        if not isinstance(data, dict):
            return data
        copied = dict(data)
        for list_field in ("drop_cols", "reduce_to_cols", "drop_duplicates_on_col"):
            if copied.get(list_field) is None:
                copied[list_field] = []
        for dict_field in ("filter_rows", "mapping_data"):
            if copied.get(dict_field) is None:
                copied[dict_field] = {}
        return copied


class DatasetReportConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    unique_cols: list[str] = Field(default_factory=list)


class DatasetEntryConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    file: str
    source_name: str | None = None
    config: DatasetCleaningConfig = Field(default_factory=DatasetCleaningConfig)
    variables: DatasetVariablesConfig = Field(default_factory=DatasetVariablesConfig)
    prepare: DatasetPrepareConfig = Field(default_factory=DatasetPrepareConfig)
    report: DatasetReportConfig = Field(default_factory=DatasetReportConfig)


class PreprocessingConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    enabled: bool = False
    deduplicate_across_datasets: bool = True
    datasets: list[DatasetEntryConfig] = Field(default_factory=list)


class TopicOptionsConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    filter_dtm: bool = False
    dtm_filter_no_below: int = Field(default=2, ge=1)
    dtm_filter_no_above: float = Field(default=0.5, gt=0.0, le=1.0)
    lda_model_rush: bool = True
    lda_model_rush_topic_range: list[int] = Field(default_factory=lambda: [2, 3, 4])
    nmf_max_features: int = Field(default=2000, ge=10)
    nmf_beta_loss: Literal["frobenius", "kullback-leibler"] = "frobenius"

    @model_validator(mode="after")
    def _validate_topic_range(self) -> TopicOptionsConfig:
        if self.lda_model_rush and len(self.lda_model_rush_topic_range) < 2:
            raise ValueError("lda_model_rush_topic_range must contain at least 2 topic counts.")
        if any(k < 1 for k in self.lda_model_rush_topic_range):
            raise ValueError("All topic counts in lda_model_rush_topic_range must be >= 1.")
        return self


class TopicModelingConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    enabled: bool = False
    engine: Literal["lda", "nmf"] = "lda"
    elements: int = Field(default=5000, ge=2)
    balance_strategy: BalanceStrategy = "equal_undersample"
    min_class_samples: int = Field(default=1, ge=1)
    title_column: str | None = "title"
    content_column: str = "content"
    label_column: str = "label"
    spacy_model: str = Field(default_factory=lambda: get_language(DEFAULT_LANGUAGE).spacy_model or "")
    options: TopicOptionsConfig = Field(default_factory=TopicOptionsConfig)

    @field_validator("spacy_model")
    @classmethod
    def _validate_spacy_model(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("spacy_model cannot be empty. Write the name of a spaCy model, such as en_core_web_sm.")
        return value


class SearchConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    method: Literal["grid", "randomized", "halving_grid", "halving_random", "optuna"] = "randomized"
    parameters: dict[str, Any] = Field(default_factory=dict)

    @model_validator(mode="after")
    def _validate_search_parameters(self) -> SearchConfig:
        optuna_only = {"n_trials", "pruner", "timeout"}
        if self.method != "optuna":
            bad = sorted(optuna_only & set(self.parameters.keys()))
            if bad:
                raise ValueError(
                    f"Search parameter(s) {bad} are only valid when classification.search.method='optuna' "
                    f"(got method='{self.method}')."
                )
        return self


class CVConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    method: str = "stratified_kfold"
    parameters: dict[str, Any] = Field(default_factory=lambda: {"n_splits": 5, "shuffle": True})

    @model_validator(mode="after")
    def _validate_cv_parameters(self) -> CVConfig:
        if "parameters" not in self.model_fields_set and self.method in _CV_NO_SHUFFLE:
            if self.method == "leave_one_out":
                self.parameters = {}
            else:
                self.parameters = {"n_splits": 5}
        if "shuffle" in self.parameters and self.method in _CV_NO_SHUFFLE:
            raise ValueError(f"CV method '{self.method}' does not accept 'shuffle'.")
        if "random_state" in self.parameters and self.parameters["random_state"] is not None:
            if self.method in _CV_NO_RANDOM_STATE:
                raise ValueError(
                    f"CV method '{self.method}' does not accept 'random_state'."
                )
            if self.method != "repeated_stratified_kfold" and self.parameters.get("shuffle") is False:
                raise ValueError("CV 'random_state' cannot be set when 'shuffle' is False.")
        return self


class SplitConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    strategy: Literal["stratified", "temporal"] = "stratified"
    date_column: str = "published_at"
    cutoff_date: str | None = None
    missing_date_policy: Literal["drop", "error"] = "error"

    @model_validator(mode="before")
    @classmethod
    def _coerce_yaml_date_cutoff(cls, data: Any) -> Any:
        if isinstance(data, dict) and isinstance(data.get("cutoff_date"), (date, datetime)):
            copied = dict(data)
            copied["cutoff_date"] = copied["cutoff_date"].isoformat()
            return copied
        return data


class ModelSpecConfig(BaseModel):
    model_config = ConfigDict(extra="forbid", populate_by_name=True)

    name: str
    class_name: str = Field(alias="class")
    parameters: dict[str, list[Any]] = Field(default_factory=dict)

    @model_validator(mode="after")
    def _validate_sklearn_compatibility(self) -> ModelSpecConfig:
        params = self.parameters
        if self.class_name == "SVC":
            kernels = params.get("clf__kernel", [])
            if "precomputed" in kernels:
                raise ValueError("SVC kernel='precomputed' is incompatible with text feature matrices.")
        if self.class_name == "AdaBoostClassifier":
            algs = params.get("clf__algorithm", [])
            if "SAMME.R" in algs:
                raise ValueError("AdaBoostClassifier algorithm='SAMME.R' was removed in scikit-learn 1.6+.")
        if self.class_name == "DummyClassifier":
            strategies = params.get("clf__strategy", [])
            if "constant" in strategies and "clf__constant" not in params:
                raise ValueError("DummyClassifier strategy='constant' requires 'clf__constant' parameter.")
        if self.class_name == "LogisticRegression" and "clf__multi_class" in params:
            raise ValueError("LogisticRegression parameter 'clf__multi_class' is deprecated/removed in scikit-learn 1.7+.")
        return self


class VectorizerSpecConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    parameters: dict[str, list[Any]] = Field(default_factory=dict)
    needs_dense: list[str] = Field(default_factory=list)
    incompatible_models: list[str] = Field(default_factory=list)

    @model_validator(mode="before")
    @classmethod
    def _coerce_model_ids_to_str(cls, data: Any) -> Any:
        if isinstance(data, dict):
            copied = dict(data)
            for field in ("needs_dense", "incompatible_models"):
                if isinstance(copied.get(field), list):
                    copied[field] = [str(item) for item in copied[field]]
            return copied
        return data


EnsemblePreset = Literal["top_k", "bottom_k", "mid_k", "first_mid_bottom", "all"]
EnsembleMethod = Literal["hard_voting", "soft_voting", "stacking"]
StackingMetaLearner = Literal["logistic_regression", "ridge", "random_forest"]


_SAFE_ENSEMBLE_SLUG_RE = re.compile(r"[^a-zA-Z0-9_-]+")


def sanitize_ensemble_slug(raw: str) -> str:
    cleaned = _SAFE_ENSEMBLE_SLUG_RE.sub("_", raw.strip()).strip("_")
    return cleaned or "ensemble"


def _validate_unique_member_ids(ids: list[Any], *, origin: str) -> list[str]:
    cleaned = [str(item).strip() for item in ids]
    if any(not item for item in cleaned):
        raise ValueError(f"{origin} cannot contain empty model IDs.")
    seen: set[str] = set()
    dups: list[str] = []
    for item in cleaned:
        if item in seen and item not in dups:
            dups.append(item)
        seen.add(item)
    if dups:
        raise ValueError(
            f"Duplicate model ID(s) in {origin}: {dups}. Each base estimator in an ensemble must be unique."
        )
    if len(cleaned) < 2:
        raise ValueError(f"{origin} requires at least 2 distinct model IDs; got {len(cleaned)}.")
    return cleaned


class EnsembleConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    enabled: bool = False
    k: int = Field(default=3, ge=2)
    presets: list[EnsemblePreset] = Field(
        default_factory=lambda: ["top_k", "mid_k", "bottom_k", "first_mid_bottom"]
    )
    model_ids: list[str] = Field(default_factory=list)
    custom_sets: dict[str, list[str]] = Field(default_factory=dict)
    methods: list[EnsembleMethod] = Field(
        default_factory=lambda: ["hard_voting", "soft_voting", "stacking"]
    )
    deduplicate_by_model_id: bool = True
    calibrate_for_soft_voting: bool = True
    stacking_final_estimator: StackingMetaLearner = "logistic_regression"
    cv_folds: int = Field(default=3, ge=2)

    @model_validator(mode="before")
    @classmethod
    def _coerce_nulls_and_ids(cls, data: Any) -> Any:
        if not isinstance(data, dict):
            return data
        copied = dict(data)
        if "presets" in copied and copied["presets"] is None:
            copied["presets"] = []
        if "model_ids" in copied:
            if copied["model_ids"] is None:
                copied["model_ids"] = []
            elif isinstance(copied["model_ids"], list):
                copied["model_ids"] = [str(item) for item in copied["model_ids"]]
        if "custom_sets" in copied:
            if copied["custom_sets"] is None:
                copied["custom_sets"] = {}
            elif isinstance(copied["custom_sets"], dict):
                copied["custom_sets"] = {
                    str(name): [str(item) for item in members] if isinstance(members, list) else members
                    for name, members in copied["custom_sets"].items()
                }
        if "methods" in copied and copied["methods"] is None:
            copied["methods"] = []
        return copied

    @model_validator(mode="after")
    def _validate_ensemble_rules(self) -> EnsembleConfig:
        if self.model_ids:
            self.model_ids = _validate_unique_member_ids(
                self.model_ids, origin="classification.ensembles.model_ids"
            )
        seen_set_slugs: dict[str, str] = {}
        for set_name, members in list(self.custom_sets.items()):
            if not set_name.strip():
                raise ValueError("classification.ensembles.custom_sets keys must be non-empty.")
            slug = sanitize_ensemble_slug(set_name)
            if slug in seen_set_slugs:
                raise ValueError(
                    f"Duplicate sanitized name in classification.ensembles.custom_sets: "
                    f"'{set_name}' collides with '{seen_set_slugs[slug]}' (both normalize to '{slug}')."
                )
            seen_set_slugs[slug] = set_name
            self.custom_sets[set_name] = _validate_unique_member_ids(
                members, origin=f"classification.ensembles.custom_sets.{set_name}"
            )
        # Preserve order while deduplicating presets and methods.
        self.presets = list(dict.fromkeys(self.presets))
        self.methods = list(dict.fromkeys(self.methods))
        if self.enabled:
            if not self.methods:
                raise ValueError("classification.ensembles.methods must include at least one method when enabled.")
            if not self.presets and not self.model_ids and not self.custom_sets:
                raise ValueError(
                    "classification.ensembles requires at least one preset, model_ids list, or custom_sets entry."
                )
        return self


class ClassificationConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    enabled: bool = False
    title_column: str | None = "title"
    content_column: str = "content"
    label_column: str = "label"
    elements: int = Field(default=5000, ge=4)
    test_size: float = Field(default=0.2, gt=0.0, lt=1.0)
    balance_scope: Literal["train_only", "full_corpus"] = "train_only"
    balance_strategy: BalanceStrategy = "equal_undersample"
    min_class_samples: int = Field(default=1, ge=1)
    split: SplitConfig = Field(default_factory=SplitConfig)
    search: SearchConfig = Field(default_factory=SearchConfig)
    cv: CVConfig = Field(default_factory=CVConfig)
    models: dict[str, ModelSpecConfig] = Field(default_factory=dict)
    vectorizers: dict[str, VectorizerSpecConfig] = Field(default_factory=dict)
    ensembles: EnsembleConfig = Field(default_factory=EnsembleConfig)

    @model_validator(mode="before")
    @classmethod
    def _coerce_numeric_model_keys(cls, data: Any) -> Any:
        if isinstance(data, dict) and isinstance(data.get("models"), dict):
            copied = dict(data)
            copied["models"] = {str(k): v for k, v in copied["models"].items()}
            return copied
        return data

    @model_validator(mode="after")
    def _validate_model_ids(self) -> ClassificationConfig:
        bad = [name for name in self.models if re.search(r'[\\/:*?"<>|\x00-\x1f]', name)]
        if bad:
            raise ValueError(f"Model ID(s) {bad} name a file, so they cannot contain / \\ : * ? \" < > or |.")
        return self

    @model_validator(mode="after")
    def _validate_ensemble_member_references(self) -> ClassificationConfig:
        if not self.ensembles.enabled or not self.models:
            return self
        if self.vectorizers:
            valid_slugs: set[str] = set()
            valid_model_ids: set[str] = set()
            for vec_name, vec_cfg in self.vectorizers.items():
                incompat = set(vec_cfg.incompatible_models)
                for model_id in self.models:
                    if model_id in incompat:
                        continue
                    valid_model_ids.add(model_id)
                    valid_slugs.add(f"{vec_name}_{model_id}".replace(" ", "_"))
        else:
            valid_model_ids = set(self.models.keys())
            valid_slugs = set()

        valid_all = valid_model_ids | valid_slugs
        named_lists: list[tuple[str, list[str]]] = []
        if self.ensembles.model_ids:
            named_lists.append(("classification.ensembles.model_ids", self.ensembles.model_ids))
        for set_name, members in self.ensembles.custom_sets.items():
            named_lists.append((f"classification.ensembles.custom_sets.{set_name}", members))
        for origin, members in named_lists:
            unknown = [m for m in members if m not in valid_all]
            if unknown:
                raise ValueError(
                    f"Unknown or incompatible model ID(s) in {origin}: {unknown}. "
                    f"Compatible model IDs: {sorted(valid_model_ids)}; slugs: {sorted(valid_slugs)}."
                )
            for model_id in valid_model_ids.intersection(members):
                slugs = {slug for slug in valid_slugs if slug.endswith(f"_{model_id}".replace(" ", "_"))}
                if slugs and slugs <= set(members):
                    raise ValueError(f"{origin} names the same model twice: '{model_id}' and {sorted(slugs)}.")
        return self

    @model_validator(mode="after")
    def _validate_split_and_cv_alignment(self) -> ClassificationConfig:
        if self.cv.method == "time_series_split" and self.split.strategy != "temporal":
            raise ValueError(
                "CV method 'time_series_split' requires classification.split.strategy='temporal' "
                "so training rows remain chronologically ordered."
            )
        return self


class WordcloudConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    enabled: bool = False
    per_label: bool = True
    corpus_wide: bool = True
    text_column: str = "content"
    label_column: str = "label"
    max_words: int = Field(default=100, ge=5, le=1000)
    width: int = Field(default=800, ge=100, le=2400)
    height: int = Field(default=400, ge=100, le=1600)
    background_color: str = "white"
    colormap: str = "viridis"
    font_path: str | None = Field(default=None, min_length=1)


_COLAB_REF_RE = re.compile(r"^[A-Za-z0-9._/-]+$")
_COLAB_IDENT_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")
_COLAB_EXTRA_RE = re.compile(r"^[A-Za-z0-9_-]+$")
_COLAB_DRIVE_ROOT_RE = re.compile(r"^[A-Za-z0-9._/ -]+$")


class ColabConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    repo_url: str = "https://github.com/slypidev/yamelias.git"
    branch: str = "main"
    accelerator: Literal["cpu", "gpu", "tpu"] = "gpu"
    extras: list[str] = Field(default_factory=lambda: ["optuna", "embeddings"])
    token_secret_name: str = "YAMELIAS_GH_TOKEN"
    drive_root: str | None = None

    @model_validator(mode="after")
    def _validate_colab_security(self) -> ColabConfig:
        from urllib.parse import urlparse

        parsed = urlparse(self.repo_url)
        if parsed.scheme not in {"https"} or not parsed.netloc:
            raise ValueError("colab.repo_url must be a valid https:// repository URL.")
        if "@" in parsed.netloc or parsed.username or parsed.password:
            raise ValueError("colab.repo_url must not contain embedded credentials or tokens.")
        if not _COLAB_REF_RE.fullmatch(self.branch) or self.branch.startswith("-") or ".." in self.branch:
            raise ValueError(f"Unsafe git branch name '{self.branch}' in colab.branch.")
        self.token_secret_name = _validate_env_var_name(
            self.token_secret_name, field_path="colab.token_secret_name", example="YAMELIAS_GH_TOKEN"
        )
        for extra in self.extras:
            if not _COLAB_EXTRA_RE.fullmatch(extra):
                raise ValueError(f"Invalid extra name '{extra}' in colab.extras.")
        if self.drive_root is not None:
            cleaned = self.drive_root.strip().rstrip("/")
            parts = [p for p in cleaned.split("/") if p]
            if (
                not cleaned
                or cleaned.startswith("/")
                or "\\" in cleaned
                or not _COLAB_DRIVE_ROOT_RE.fullmatch(cleaned)
                or any(p in {".", ".."} for p in parts)
                or parts[0] not in {"MyDrive", "Shared drives"}
            ):
                raise ValueError(
                    f"Unsafe or non-persistent Google Drive path '{self.drive_root}' in colab.drive_root. "
                    "Use a relative path rooted at 'MyDrive/...' or 'Shared drives/...'."
                )
            self.drive_root = "/".join(parts)
        return self


LLMMode = Literal["encoder_classification", "causal_lora", "causal_qlora"]
LLMTask = Literal["classification", "instruction_sft"]
PrecisionMode = Literal["auto", "fp16", "bf16", "fp32"]
LLMPresetName = Literal["starter", "balanced", "low_vram", "max_quality", "long_text"]
LLMUpdateMethod = Literal["full", "freeze", "lora", "oft"]
LLMLoRAVariant = Literal["standard", "dora", "rslora", "pissa"]
LLMOptimizer = Literal["adamw_torch", "adamw_bnb_8bit", "paged_adamw_8bit", "sgd", "adafactor"]
LLMScheduler = Literal["linear", "cosine", "constant", "constant_with_warmup", "polynomial"]


class LLMLoRAConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    enabled: bool = True
    r: int = Field(default=16, ge=1, le=256)
    alpha: int = Field(default=32, ge=1, le=512)
    dropout: float = Field(default=0.05, ge=0.0, lt=1.0)
    target_modules: list[str] = Field(default_factory=list)

    @model_validator(mode="before")
    @classmethod
    def _coerce_null_targets(cls, data: Any) -> Any:
        if isinstance(data, dict) and "target_modules" in data and data["target_modules"] is None:
            copied = dict(data)
            copied["target_modules"] = []
            return copied
        return data


class LLMQLoRAConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    load_in_4bit: bool = True
    bnb_4bit_quant_type: Literal["nf4", "fp4"] = "nf4"
    bnb_4bit_use_double_quant: bool = True


# The method that each option of ``llm.update`` belongs to.
_UPDATE_OPTION_OWNERS = {
    "lora_variant": "lora",
    "unfreeze_last_n_layers": "freeze",
    "trainable_modules": "freeze",
    "oft_r": "oft",
    "oft_block_size": "oft",
    "oft_eps": "oft",
    "target_modules": "oft",
}


class LLMUpdateConfig(BaseModel):
    """Which weights of the base model are trained, and how. The size of LoRA is in ``llm.lora``."""

    model_config = ConfigDict(extra="forbid")

    method: LLMUpdateMethod = Field(
        default="lora",
        description="full: every weight. freeze: only the last layers. lora and oft: a small adapter.",
    )
    lora_variant: LLMLoRAVariant = Field(default="standard", description="lora only.")
    unfreeze_last_n_layers: int = Field(default=2, ge=0, description="freeze: last transformer blocks to train.")
    trainable_modules: list[str] = Field(
        default_factory=list,
        description="freeze: other modules to train, such as lm_head. The classification head always is.",
    )
    oft_r: int | None = Field(default=None, ge=1, description="oft: blocks per layer, instead of oft_block_size.")
    oft_block_size: int | None = Field(
        default=None, ge=2, le=4096, description="oft: size of each block, 32 when oft_r is not set. Bigger trains more."
    )
    oft_eps: float | None = Field(
        default=None, gt=0.0, description="oft: limit how far the weights can turn (constrained OFT)."
    )
    target_modules: list[str] = Field(
        default_factory=list, description="oft: layers to adapt, or all the linear ones. For lora, use lora.target_modules."
    )

    @model_validator(mode="after")
    def _validate_update(self) -> LLMUpdateConfig:
        for name, owner in _UPDATE_OPTION_OWNERS.items():
            default = type(self).model_fields[name].get_default(call_default_factory=True)
            if owner != self.method and getattr(self, name) != default:
                hint = " Use llm.lora.target_modules." if name == "target_modules" and self.method == "lora" else ""
                raise ValueError(f"llm.update.{name} needs llm.update.method='{owner}', not '{self.method}'.{hint}")
        if self.oft_r is not None and self.oft_block_size is not None:
            raise ValueError("Set llm.update.oft_r or llm.update.oft_block_size, not both: each one decides the other.")
        return self


class LLMEarlyStoppingConfig(BaseModel):
    """Stop when the validation rows no longer improve, and keep the weights of the best epoch."""

    model_config = ConfigDict(extra="forbid")

    enabled: bool = False
    patience: int = Field(default=3, ge=1, le=1000, description="Epochs in a row without improving before stopping.")
    threshold: float = Field(default=0.0, ge=0.0, description="Smallest drop of the loss that counts as improving.")
    val_size: float = Field(
        default=0.1, gt=0.0, lt=1.0, description="Part of the training rows used to decide, never the test rows."
    )


class LLMPromptConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    instruction: str = "Classify the following text into exactly one of the allowed labels."
    max_new_tokens: int = Field(default=16, ge=1, le=128)


class LLMBenchmarkPrompt(BaseModel):
    model_config = ConfigDict(extra="forbid")

    id: str = ""
    prompt: str = Field(min_length=1)
    expected_keywords: list[str] = Field(default_factory=list)
    expected_regex: str | None = None
    expected_functions: list[str] = Field(default_factory=list)
    check_python_syntax: bool = False
    reference_output: str | None = None

    @model_validator(mode="before")
    @classmethod
    def _coerce_null_lists(cls, data: Any) -> Any:
        if isinstance(data, dict):
            copied = dict(data)
            for key in ("expected_keywords", "expected_functions"):
                if key in copied and copied[key] is None:
                    copied[key] = []
            return copied
        return data

    @model_validator(mode="after")
    def _validate_benchmark_prompt(self) -> LLMBenchmarkPrompt:
        cleaned = self.prompt.strip()
        if not cleaned:
            raise ValueError("llm.prompt_benchmark.prompts[].prompt must be non-empty.")
        self.prompt = cleaned
        self.id = self.id.strip()
        self.expected_keywords = [str(v).strip() for v in self.expected_keywords if str(v).strip()]
        self.expected_functions = [str(v).strip() for v in self.expected_functions if str(v).strip()]
        if self.expected_regex is not None:
            try:
                re.compile(self.expected_regex)
            except re.error as exc:
                raise ValueError(
                    f"Invalid regular expression in llm.prompt_benchmark.prompts[].expected_regex: {exc}"
                ) from None
        return self


class LLMPromptBenchmarkConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    enabled: bool = False
    compare_base_vs_tuned: bool = True
    system_prompt: str = "You are a helpful, accurate assistant. Respond concisely and clearly."
    max_new_tokens: int = Field(default=256, ge=16, le=4096)
    temperature: float = Field(default=0.0, ge=0.0, le=2.0)
    prompts: list[LLMBenchmarkPrompt] = Field(default_factory=list)

    @model_validator(mode="before")
    @classmethod
    def _coerce_null_prompts(cls, data: Any) -> Any:
        if isinstance(data, dict) and "prompts" in data and data["prompts"] is None:
            copied = dict(data)
            copied["prompts"] = []
            return copied
        return data

    @model_validator(mode="after")
    def _validate_prompt_benchmark(self) -> LLMPromptBenchmarkConfig:
        if self.enabled and not self.prompts:
            raise ValueError(
                "llm.prompt_benchmark.prompts must contain at least one prompt when enabled=True."
            )
        return self


_SECRET_TOKEN_PREFIXES = (
    "hf_",
    "sk_",
    "sk-",
    "ghp_",
    "github_pat_",
    "AIza",
    "xoxb-",
    "xoxp-",
)
_RAG_COLLECTION_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,62}$")


def _validate_env_var_name(raw_value: str, *, field_path: str, example: str = "HF_TOKEN") -> str:
    """Validate that a secret reference is an env-var identifier, never a literal token."""
    cleaned = raw_value.strip()
    looks_like_token = any(
        cleaned.startswith(prefix) and len(cleaned) >= max(16, len(prefix) + 8)
        for prefix in _SECRET_TOKEN_PREFIXES
    )
    if not _COLAB_IDENT_RE.fullmatch(cleaned) or looks_like_token:
        raise ValueError(
            f"{field_path} must be an environment variable name (e.g. '{example}'), not a literal token."
        )
    return cleaned


class LLMDataConfig(BaseModel):
    """A raw file for the LLM, which skips the cleaning of the shared corpus. Columns default to those of ``llm``."""

    model_config = ConfigDict(extra="forbid")

    file: str
    prompt_column: str | None = None
    target_column: str | None = None
    label_column: str | None = None
    title_column: str | None = None

    @field_validator("file")
    @classmethod
    def _validate_file(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("llm.data.file must be the path of a CSV, Excel, JSON or Parquet file.")
        return value


class LLMConfig(BaseModel):
    model_config = ConfigDict(extra="forbid", hide_input_in_errors=True)

    enabled: bool = False
    preset: LLMPresetName | None = Field(
        default=None, description="Named group of settings. It only fills the ones that you do not set."
    )
    preset_version: str | None = Field(default=None, description="Version of the preset. The last one by default.")
    mode: LLMMode = "encoder_classification"
    task: LLMTask = "classification"
    base_model: str = "distilbert-base-uncased"
    title_column: str | None = "title"
    content_column: str = "content"
    label_column: str = "label"
    target_column: str = "target"
    data: LLMDataConfig | None = None
    elements: int = Field(default=2000, ge=4)
    test_size: float = Field(default=0.2, gt=0.0, lt=1.0)
    balance_scope: Literal["train_only", "full_corpus"] = "train_only"
    balance_strategy: BalanceStrategy = "cap_per_class"
    min_class_samples: int = Field(default=2, ge=1)
    split: SplitConfig = Field(default_factory=SplitConfig)
    max_length: int = Field(default=256, ge=16, le=4096)
    epochs: float = Field(default=2.0, gt=0.0, le=50.0)
    batch_size: int = Field(default=8, ge=1, le=256)
    eval_batch_size: int = Field(default=16, ge=1, le=512)
    gradient_accumulation_steps: int = Field(default=1, ge=1, le=128)
    learning_rate: float = Field(default=2e-5, gt=0.0, le=1.0)
    warmup_ratio: float = Field(default=0.06, ge=0.0, lt=1.0)
    weight_decay: float = Field(default=0.01, ge=0.0, le=1.0)
    precision: PrecisionMode = "auto"
    optimizer: LLMOptimizer = Field(default="adamw_torch", description="The 8bit ones need bitsandbytes.")
    lr_scheduler: LLMScheduler = "linear"
    neftune_noise_alpha: float | None = Field(
        default=None, gt=0.0, le=50.0, description="Noise added to the embeddings while training, such as 5."
    )
    label_smoothing: float = Field(default=0.0, ge=0.0, lt=1.0)
    gradient_checkpointing: bool = Field(
        default=False, description="Use less memory, and more time. causal_qlora always does it."
    )
    use_liger_kernel: bool = Field(default=False, description="Faster kernels for some models. Needs liger-kernel and a GPU.")
    torch_compile: bool = Field(default=False, description="Compile the model: a slow start, and faster steps.")
    early_stopping: LLMEarlyStoppingConfig = Field(default_factory=LLMEarlyStoppingConfig)
    update: LLMUpdateConfig | None = Field(
        default=None, description="Which weights are trained. When it is not set, lora.enabled decides: lora or full."
    )
    lora: LLMLoRAConfig = Field(default_factory=LLMLoRAConfig)
    qlora: LLMQLoRAConfig = Field(default_factory=LLMQLoRAConfig)
    prompt: LLMPromptConfig = Field(default_factory=LLMPromptConfig)
    prompt_benchmark: LLMPromptBenchmarkConfig = Field(default_factory=LLMPromptBenchmarkConfig)
    hf_token_env: str | None = None
    save_adapter: bool = True

    @model_validator(mode="before")
    @classmethod
    def _expand_preset(cls, data: Any) -> Any:
        return expand_preset(data)

    @model_validator(mode="after")
    def _validate_update_rules(self) -> LLMConfig:
        """Refuse what cannot be trained, and make ``lora.enabled`` agree with ``update.method``."""
        if self.update is None:
            if self.mode == "causal_lora" and not self.lora.enabled:
                raise ValueError(
                    "llm.mode='causal_lora' requires llm.lora.enabled=True. "
                    "To train without LoRA, set llm.update.method to full, freeze or oft."
                )
            if self.preset is not None:  # saved settings must hold every value that a preset can fill
                self.update = LLMUpdateConfig(method=self.update_method)
            return self
        method, variant = self.update.method, self.update.lora_variant
        if method == "lora" and not self.lora.enabled:
            raise ValueError("llm.update.method='lora' contradicts llm.lora.enabled=False. Change one of them.")
        if self.mode == "causal_qlora":
            if method != "lora":
                raise ValueError(
                    f"llm.mode='causal_qlora' cannot use llm.update.method='{method}': 4-bit weights cannot be trained. "
                    "Use llm.mode='causal_lora', which also accepts it, or llm.update.method='lora'."
                )
            if variant == "pissa":
                raise ValueError(
                    "llm.mode='causal_qlora' cannot use llm.update.lora_variant='pissa': it splits the original weights, "
                    "and 4-bit ones cannot be split. Use llm.mode='causal_lora' or another variant."
                )
        nothing = self.update.unfreeze_last_n_layers == 0 and not self.update.trainable_modules
        if method == "freeze" and nothing and self.mode != "encoder_classification":
            raise ValueError(
                "llm.update.method='freeze' would train nothing. "
                "Set llm.update.unfreeze_last_n_layers or llm.update.trainable_modules."
            )
        if method != "lora" and self.lora.enabled:
            self.lora = self.lora.model_copy(update={"enabled": False})
        return self

    @property
    def update_method(self) -> LLMUpdateMethod:
        if self.update is not None:
            return self.update.method
        return "lora" if self.lora.enabled else "full"

    @property
    def lora_variant(self) -> LLMLoRAVariant:
        return self.update.lora_variant if self.update is not None else "standard"

    def preset_info(self) -> dict[str, Any]:
        """Say which preset filled these settings, and which of its values are not the ones used."""
        if self.preset is None:
            return {}
        known = find_preset(self.preset, self.preset_version)
        return {
            "preset": self.preset,
            "preset_version": self.preset_version,
            "preset_description": known.description if known else None,
            "preset_overrides": changed_values(self.preset, self.preset_version, self.model_dump(mode="json")),
        }

    @model_validator(mode="after")
    def _validate_llm_rules(self) -> LLMConfig:
        if not self.base_model.strip():
            raise ValueError("llm.base_model must be a non-empty HuggingFace model ID or local path.")
        if self.hf_token_env is not None:
            self.hf_token_env = _validate_env_var_name(
                self.hf_token_env,
                field_path="llm.hf_token_env",
                example="HF_TOKEN",
            )
        if self.mode == "causal_qlora":
            if not self.lora.enabled:
                raise ValueError("llm.mode='causal_qlora' requires llm.lora.enabled=True.")
            if not self.qlora.load_in_4bit:
                raise ValueError("llm.mode='causal_qlora' requires llm.qlora.load_in_4bit=True.")
        if self.task == "instruction_sft" and self.mode == "encoder_classification":
            raise ValueError(
                "llm.task='instruction_sft' requires a causal mode ('causal_lora' or 'causal_qlora')."
            )
        if self.prompt_benchmark.enabled and self.mode == "encoder_classification":
            raise ValueError(
                "llm.prompt_benchmark requires a causal mode ('causal_lora' or 'causal_qlora')."
            )
        return self

    @model_serializer(mode="wrap")
    def _omit_unused_data(self, handler: SerializerFunctionWrapHandler) -> dict[str, Any]:
        """Leave out the groups that are not used, so that saved settings accept ``--set data.file=...``."""
        saved = handler(self)
        for name in ("data", "update", "preset", "preset_version"):
            if getattr(self, name) is None:
                saved.pop(name, None)
        return saved

    def with_data_columns(self) -> LLMConfig:
        """Return these settings with the columns to read, which ``data`` may change."""
        if self.data is None:
            return self
        columns = {
            "title_column": self.data.title_column,
            "content_column": self.data.prompt_column,
            "target_column": self.data.target_column,
            "label_column": self.data.label_column,
        }
        return self.model_copy(update={name: column for name, column in columns.items() if column is not None})


DLArchitecture = Literal["mlp", "textcnn", "bilstm", "bigru"]
DLRepresentation = Literal["embedding", "tfidf_svd", "sentence_transformer"]
# What each architecture can read. The first one is used when the settings do not say.
DL_REPRESENTATIONS: dict[str, tuple[str, ...]] = {
    "mlp": ("tfidf_svd", "sentence_transformer"),
    "textcnn": ("embedding",),
    "bilstm": ("embedding",),
    "bigru": ("embedding",),
}


class DLEarlyStoppingConfig(BaseModel):
    """Stop when the validation rows no longer improve, and keep the weights of the best epoch."""

    model_config = ConfigDict(extra="forbid")

    enabled: bool = Field(default=True, description="Without it, every epoch runs and the last weights are kept.")
    patience: int = Field(default=3, ge=1, le=1000, description="Epochs in a row without improving before stopping.")
    min_delta: float = Field(default=0.0, ge=0.0, description="Smallest change that counts as improving.")
    monitor: Literal["val_loss", "val_f1_macro"] = Field(
        default="val_loss", description="Score to watch, also for scheduler=reduce_on_plateau."
    )


class DeepLearningConfig(BaseModel):
    """Neural text classifiers trained from scratch with PyTorch.

    Settings of other architectures are ignored, so that a ``matrix:`` over ``architecture`` can share one ``with:``.
    """

    model_config = ConfigDict(extra="forbid")

    enabled: bool = False
    title_column: str | None = "title"
    content_column: str = "content"
    label_column: str = "label"

    elements: int = Field(default=5000, ge=4, description="Most rows to train with, counting all labels.")
    test_size: float = Field(default=0.2, gt=0.0, lt=1.0)
    val_size: float = Field(
        default=0.15, gt=0.0, lt=1.0, description="Part of the training rows used to follow the training, never the test rows."
    )
    balance_scope: Literal["train_only", "full_corpus"] = "train_only"
    balance_strategy: BalanceStrategy = "cap_per_class"
    min_class_samples: int = Field(default=2, ge=1)
    split: SplitConfig = Field(default_factory=SplitConfig)

    architecture: DLArchitecture = "textcnn"
    representation: DLRepresentation = Field(
        default="embedding", description="How the network reads a text. When it is not set, mlp uses tfidf_svd."
    )

    max_vocab_size: int = Field(default=20000, ge=2, le=1_000_000, description="embedding: most words to learn.")
    min_token_freq: int = Field(default=2, ge=1, description="embedding: rarer words count as unknown.")
    max_seq_len: int = Field(default=256, ge=1, le=8192, description="embedding: words read from each text.")
    embedding_dim: int = Field(default=128, ge=1, le=4096)
    lowercase: bool = Field(default=True, description="embedding and tfidf_svd: ignore capitals.")
    tfidf_max_features: int = Field(default=20000, ge=2, le=1_000_000)
    tfidf_ngram_range: tuple[int, int] = (1, 2)
    svd_components: int = Field(default=128, ge=1, le=4096, description="tfidf_svd: size of each text vector.")
    sentence_model: str = Field(
        default="sentence-transformers/all-MiniLM-L6-v2", description="Hugging Face model ID or local folder."
    )

    num_filters: int = Field(default=100, ge=1, le=4096, description="textcnn: filters of each kernel size.")
    kernel_sizes: list[int] = Field(default_factory=lambda: [3, 4, 5], min_length=1, description="textcnn: words per filter.")
    hidden_dim: int = Field(default=128, ge=1, le=8192, description="bilstm and bigru: size in each direction.")
    num_layers: int = Field(default=1, ge=1, le=8, description="bilstm and bigru: layers.")
    bidirectional: bool = True
    pooling: Literal["mean", "max", "last"] = Field(default="max", description="bilstm and bigru: how to join the words.")
    hidden_dims: list[int] = Field(
        default_factory=lambda: [128], description="Layers of the mlp, or of the classifier after the other architectures."
    )
    dropout: float = Field(default=0.3, ge=0.0, lt=1.0)
    batch_norm: bool = Field(default=False, description="Normalize the hidden_dims layers by batch.")
    layer_norm: bool = Field(default=False, description="Normalize the hidden_dims layers by text.")

    optimizer: Literal["adamw", "adam", "sgd"] = "adamw"
    learning_rate: float = Field(default=1e-3, gt=0.0, le=10.0)
    weight_decay: float = Field(default=0.01, ge=0.0, le=1.0)
    momentum: float = Field(default=0.9, ge=0.0, lt=1.0, description="sgd only.")
    scheduler: Literal["none", "cosine", "linear", "reduce_on_plateau"] = "none"
    batch_size: int = Field(default=32, ge=1, le=4096)
    epochs: int = Field(default=20, ge=1, le=10_000)
    grad_clip: float = Field(default=1.0, ge=0.0, description="Largest gradient norm. 0 turns it off.")
    class_weight: Literal["none", "balanced"] = Field(default="none", description="balanced: rare labels count more.")
    label_smoothing: float = Field(default=0.0, ge=0.0, lt=1.0)
    precision: PrecisionMode = Field(default="auto", description="auto uses what the device supports.")
    early_stopping: DLEarlyStoppingConfig = Field(default_factory=DLEarlyStoppingConfig)

    save_checkpoint: bool = True
    report_max_error_samples: int = Field(default=20, ge=0, le=1000, description="Wrong answers shown in the report.")

    @model_validator(mode="after")
    def _validate_representation(self) -> DeepLearningConfig:
        valid = DL_REPRESENTATIONS[self.architecture]
        if "representation" not in self.model_fields_set:
            self.representation = valid[0]  # type: ignore[assignment]
        elif self.representation not in valid:
            raise ValueError(
                f"deep_learning.architecture='{self.architecture}' cannot use representation='{self.representation}'. "
                f"Use {' or '.join(valid)}, or leave representation out."
            )
        if self.representation == "sentence_transformer" and not self.sentence_model.strip():
            raise ValueError("deep_learning.sentence_model must be a Hugging Face model ID or a local folder.")
        return self

    @model_validator(mode="after")
    def _validate_layers(self) -> DeepLearningConfig:
        for name in ("kernel_sizes", "hidden_dims"):
            if any(size < 1 for size in getattr(self, name)):
                raise ValueError(f"deep_learning.{name} must only have numbers of 1 or more.")
        if len(set(self.kernel_sizes)) != len(self.kernel_sizes):
            raise ValueError("deep_learning.kernel_sizes must not repeat a size: raise num_filters instead.")
        low, high = self.tfidf_ngram_range
        if not 1 <= low <= high:
            raise ValueError("deep_learning.tfidf_ngram_range must be [smallest, largest], starting at 1, such as [1, 2].")
        if self.batch_norm and self.layer_norm:
            raise ValueError("Use only one of deep_learning.batch_norm and deep_learning.layer_norm.")
        if self.batch_norm and self.batch_size < 2:
            raise ValueError("deep_learning.batch_norm needs a batch_size of 2 or more.")
        return self


RAGChunkStrategy = Literal["words", "sentences", "characters"]
RAGEmbeddingBackend = Literal["tfidf", "sentence_transformers"]
RAGVectorStoreBackend = Literal["numpy", "faiss", "chroma"]
RAGRetrievalMode = Literal["dense", "lexical", "hybrid"]
RAGGeneratorBackend = Literal["extractive", "hf_local", "openai_compatible"]


class RAGChunkingConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    strategy: RAGChunkStrategy = "words"
    chunk_size: int = Field(default=200, ge=10, le=8192)
    chunk_overlap: int = Field(default=40, ge=0, le=4096)
    min_chunk_chars: int = Field(default=20, ge=1, le=2000)

    @model_validator(mode="after")
    def _validate_overlap(self) -> RAGChunkingConfig:
        if self.chunk_overlap >= self.chunk_size:
            raise ValueError(
                f"rag.chunking.chunk_overlap ({self.chunk_overlap}) must be strictly smaller "
                f"than rag.chunking.chunk_size ({self.chunk_size})."
            )
        return self


class RAGEmbeddingConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    backend: RAGEmbeddingBackend = "tfidf"
    model_name: str = "sentence-transformers/all-MiniLM-L6-v2"
    batch_size: int = Field(default=64, ge=1, le=1024)
    normalize: bool = True
    max_features: int = Field(default=20000, ge=100, le=500000)

    @model_validator(mode="after")
    def _validate_model_name(self) -> RAGEmbeddingConfig:
        if self.backend == "sentence_transformers" and not self.model_name.strip():
            raise ValueError("rag.embedding.model_name must be non-empty for sentence_transformers backend.")
        return self


class RAGVectorStoreConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    backend: RAGVectorStoreBackend = "numpy"
    collection_name: str = "yamelias_rag"
    persist: bool = True

    @model_validator(mode="after")
    def _validate_collection_name(self) -> RAGVectorStoreConfig:
        cleaned = self.collection_name.strip()
        if not _RAG_COLLECTION_RE.fullmatch(cleaned):
            raise ValueError(
                "rag.vector_store.collection_name must start with an alphanumeric character and "
                "contain only letters, digits, '.', '_', or '-' (max 63 chars)."
            )
        self.collection_name = cleaned
        return self


class RAGRerankerConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    enabled: bool = False
    model_name: str = "cross-encoder/ms-marco-MiniLM-L-6-v2"
    candidate_k: int = Field(default=20, ge=1, le=500)

    @model_validator(mode="after")
    def _validate_reranker(self) -> RAGRerankerConfig:
        if self.enabled and not self.model_name.strip():
            raise ValueError("rag.retrieval.reranker.model_name must be non-empty when reranker is enabled.")
        return self


class RAGRetrievalConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    mode: RAGRetrievalMode = "dense"
    top_k: int = Field(default=5, ge=1, le=100)
    rrf_k: int = Field(default=60, ge=1, le=1000)
    reranker: RAGRerankerConfig = Field(default_factory=RAGRerankerConfig)

    @model_validator(mode="after")
    def _validate_retrieval(self) -> RAGRetrievalConfig:
        if self.reranker.enabled and self.reranker.candidate_k < self.top_k:
            raise ValueError(
                f"rag.retrieval.reranker.candidate_k ({self.reranker.candidate_k}) must be >= "
                f"rag.retrieval.top_k ({self.top_k})."
            )
        return self


class RAGGeneratorConfig(BaseModel):
    model_config = ConfigDict(extra="forbid", hide_input_in_errors=True)

    backend: RAGGeneratorBackend = "extractive"
    model_name: str = "Qwen/Qwen2.5-1.5B-Instruct"
    api_base_url: str | None = None
    api_key_env: str | None = None
    hf_token_env: str | None = None
    system_prompt: str = (
        "Answer the question concisely using only the provided context. "
        "Cite supporting chunks inline using [1], [2], etc."
    )
    max_context_chars: int = Field(default=4000, ge=200, le=100000)
    max_new_tokens: int = Field(default=256, ge=16, le=4096)
    temperature: float = Field(default=0.0, ge=0.0, le=2.0)
    timeout_seconds: float = Field(default=60.0, ge=1.0, le=600.0)

    @model_validator(mode="after")
    def _validate_generator(self) -> RAGGeneratorConfig:
        if self.api_key_env is not None:
            self.api_key_env = _validate_env_var_name(
                self.api_key_env,
                field_path="rag.generator.api_key_env",
                example="OPENAI_API_KEY",
            )
        if self.hf_token_env is not None:
            self.hf_token_env = _validate_env_var_name(
                self.hf_token_env,
                field_path="rag.generator.hf_token_env",
                example="HF_TOKEN",
            )
        if self.backend == "openai_compatible":
            url = (self.api_base_url or "").strip()
            parsed = urlparse(url)
            if parsed.scheme not in {"https", "http"} or not parsed.netloc:
                raise ValueError(
                    "rag.generator.api_base_url must be a valid 'https://' or 'http://' URL "
                    "when backend='openai_compatible'."
                )
            if parsed.username is not None or parsed.password is not None or "@" in parsed.netloc:
                raise ValueError(
                    "rag.generator.api_base_url must not contain embedded credentials ('user:pass@host')."
                )
            host = (parsed.hostname or "").lower()
            if parsed.scheme == "http" and self.api_key_env is not None and host not in {"localhost", "127.0.0.1", "::1"}:
                raise ValueError(
                    "rag.generator.api_base_url must use 'https://' for non-localhost endpoints when api_key_env is set."
                )
            self.api_base_url = url.rstrip("/")
            if not self.model_name.strip():
                raise ValueError("rag.generator.model_name must be non-empty for openai_compatible backend.")
        elif self.backend == "hf_local":
            if not self.model_name.strip():
                raise ValueError("rag.generator.model_name must be non-empty for hf_local backend.")
        return self


class RAGEvalQuery(BaseModel):
    model_config = ConfigDict(extra="forbid")

    question: str = Field(min_length=1)
    expected_doc_ids: list[str] = Field(default_factory=list)
    expected_keywords: list[str] = Field(default_factory=list)
    reference_answer: str | None = None

    @model_validator(mode="before")
    @classmethod
    def _coerce_null_lists(cls, data: Any) -> Any:
        if isinstance(data, dict):
            copied = dict(data)
            for key in ("expected_doc_ids", "expected_keywords"):
                if key in copied and copied[key] is None:
                    copied[key] = []
            return copied
        return data

    @model_validator(mode="after")
    def _validate_question(self) -> RAGEvalQuery:
        cleaned = self.question.strip()
        if not cleaned:
            raise ValueError("rag.evaluation.queries[].question must be non-empty.")
        self.question = cleaned
        self.expected_doc_ids = [str(v).strip() for v in self.expected_doc_ids if str(v).strip()]
        self.expected_keywords = [str(v).strip() for v in self.expected_keywords if str(v).strip()]
        return self


class RAGEvalConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    enabled: bool = True
    queries: list[RAGEvalQuery] = Field(default_factory=list)
    auto_sample_queries: int = Field(default=10, ge=0, le=200)

    @model_validator(mode="before")
    @classmethod
    def _coerce_null_queries(cls, data: Any) -> Any:
        if isinstance(data, dict) and "queries" in data and data["queries"] is None:
            copied = dict(data)
            copied["queries"] = []
            return copied
        return data


class RAGConfig(BaseModel):
    model_config = ConfigDict(extra="forbid", hide_input_in_errors=True)

    enabled: bool = False
    id_column: str | None = None
    title_column: str | None = "title"
    content_column: str = "content"
    label_column: str | None = "label"
    max_documents: int | None = Field(default=None, ge=1)
    chunking: RAGChunkingConfig = Field(default_factory=RAGChunkingConfig)
    embedding: RAGEmbeddingConfig = Field(default_factory=RAGEmbeddingConfig)
    vector_store: RAGVectorStoreConfig = Field(default_factory=RAGVectorStoreConfig)
    retrieval: RAGRetrievalConfig = Field(default_factory=RAGRetrievalConfig)
    generator: RAGGeneratorConfig = Field(default_factory=RAGGeneratorConfig)
    evaluation: RAGEvalConfig = Field(default_factory=RAGEvalConfig)

    @model_validator(mode="after")
    def _validate_rag_rules(self) -> RAGConfig:
        if not self.content_column.strip():
            raise ValueError("rag.content_column must be non-empty.")
        if self.embedding.backend == "tfidf" and self.vector_store.backend in {"faiss", "chroma"}:
            raise ValueError(
                f"rag.vector_store.backend='{self.vector_store.backend}' requires dense embeddings "
                "(rag.embedding.backend='sentence_transformers'). Use vector_store.backend='numpy' with tfidf."
            )
        return self


class PipelineConfig(BaseModel):
    model_config = ConfigDict(extra="forbid", hide_input_in_errors=True)

    runtime: RuntimeConfig = Field(default_factory=RuntimeConfig)
    plugins: PluginsConfig = Field(default_factory=PluginsConfig)
    storage: StorageConfig = Field(default_factory=StorageConfig)
    labels: dict[str, str] = Field(default_factory=dict)
    preprocessing: PreprocessingConfig = Field(default_factory=PreprocessingConfig)
    topic_modeling: TopicModelingConfig = Field(default_factory=TopicModelingConfig)
    classification: ClassificationConfig = Field(default_factory=ClassificationConfig)
    llm: LLMConfig = Field(default_factory=LLMConfig)
    deep_learning: DeepLearningConfig = Field(default_factory=DeepLearningConfig)
    rag: RAGConfig = Field(default_factory=RAGConfig)
    wordclouds: WordcloudConfig = Field(default_factory=WordcloudConfig)
    colab: ColabConfig = Field(default_factory=ColabConfig)

    @model_validator(mode="before")
    @classmethod
    def _normalize_top_level(cls, data: Any) -> Any:
        if not isinstance(data, dict):
            return data
        # As in Docker Compose, sections starting with "x-" hold values shared through YAML anchors.
        data = {key: value for key, value in data.items() if not str(key).startswith("x-")}
        if "database" in data and "storage" not in data:
            copied = dict(data)
            db = dict(copied.pop("database") or {})
            db.setdefault("backend", "mysql")
            copied["storage"] = db
            return copied
        return data


def read_config_file(yaml_path: str | Path) -> dict[str, Any]:
    """Read a UTF-8 YAML mapping and reject literal passwords. Placeholders are left as they are."""
    path = Path(yaml_path)
    if not path.exists():
        raise ConfigError(
            code="YAM-CFG-004",
            origin=str(path),
            cause=f"Configuration file not found: {path}",
            hint="Verify the path passed to yamelias.",
        )

    try:
        raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    except yaml.YAMLError as exc:
        raise ConfigError(
            code="YAM-CFG-005",
            origin=str(path),
            cause=f"Invalid YAML syntax: {exc}",
            hint="Fix the YAML indentation or syntax error before running.",
        ) from exc

    if not isinstance(raw, dict):
        raise ConfigError(
            code="YAM-CFG-001",
            origin=str(path),
            cause="Root of configuration YAML must be a mapping/dictionary.",
        )

    _check_literal_passwords(raw)
    return raw


def check_dataset_files(config: PreprocessingConfig) -> None:
    """Explain which dataset file does not exist, if any."""
    for idx, ds in enumerate(config.datasets):
        if not Path(ds.file).exists():
            raise ConfigError(
                code="YAM-CFG-006",
                origin=f"preprocessing.datasets[{idx}].file",
                cause=f"Dataset file not found: {ds.file}",
                hint="Place the dataset at the configured path or update the YAML.",
            )


def check_llm_data_file(config: LLMConfig) -> None:
    """Explain that the file of ``llm.data`` does not exist, if it is used."""
    if config.data is not None and not Path(config.data.file).exists():
        raise ConfigError(
            code="YAM-CFG-006",
            origin="llm.data.file",
            cause=f"LLM data file not found: {config.data.file}",
            hint="Place the file at the configured path or update llm.data.file.",
        )


def load_and_validate_config(
    yaml_path: str | Path,
    *,
    check_files: bool = False,
) -> PipelineConfig:
    """Load UTF-8 YAML, block literal passwords, expand env vars, and validate schema."""
    config = validate_settings(PipelineConfig, expand_env_vars(read_config_file(yaml_path)))

    if check_files and config.preprocessing.enabled:
        check_dataset_files(config.preprocessing)
    if check_files and config.llm.enabled:
        check_llm_data_file(config.llm)

    return config


def redact_config(config: PipelineConfig) -> dict[str, Any]:
    """Return a JSON-safe config dict with all secret fields masked."""
    data = config.model_dump(mode="json")
    storage = data.get("storage")
    if isinstance(storage, dict) and storage.get("password") is not None:
        storage["password"] = "***"
    return data
