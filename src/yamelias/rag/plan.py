"""What the RAG step decides before it builds an index. ``--check`` and the run share it."""

from __future__ import annotations

import os
import random
from dataclasses import dataclass
from importlib.util import find_spec
from pathlib import Path
from typing import Any, Literal

import pandas as pd

from yamelias.core.config import RAGConfig, RAGEvalQuery, RAGGeneratorConfig, RuntimeConfig
from yamelias.core.errors import ConfigError, StepExecutionError
from yamelias.core.hf import (
    disable_hub_kernels_by_default,
    explain_model_errors,
    find_adapted_model,
    load_tokenizer,
)
from yamelias.rag.chunker import RAGChunk, chunk_corpus

EvalSource = Literal["configured_queries", "auto_self_retrieval", "none"]


@dataclass(frozen=True)
class RAGPlan:
    chunks: list[RAGChunk]
    chunk_stats: dict[str, Any]
    queries: list[RAGEvalQuery]
    eval_source: EvalSource


def plan_rag(
    df: pd.DataFrame,
    config: RAGConfig,
    runtime: RuntimeConfig,
    *,
    check_embedding: bool = True,
    check_reranker: bool = True,
    check_generator: bool = True,
) -> RAGPlan:
    """Split the texts and choose the questions, or explain why the step cannot run. Builds nothing."""
    chunks, stats = chunk_corpus(df, config)
    queries, source = _choose_queries(chunks, config, runtime.random_state)
    if check_embedding:
        _check_embedding(config)
    if queries and check_reranker and config.retrieval.reranker.enabled:
        _check_sentence_model(config.retrieval.reranker.model_name, "rag.retrieval.reranker.model_name", compares=True)
    if queries and check_generator:
        _check_generator(config.generator)
    return RAGPlan(chunks, stats, queries, source)


def _choose_queries(
    chunks: list[RAGChunk], config: RAGConfig, random_state: int
) -> tuple[list[RAGEvalQuery], EvalSource]:
    if not config.evaluation.enabled:
        return [], "none"
    if config.evaluation.queries:
        return list(config.evaluation.queries), "configured_queries"
    queries = _build_auto_self_retrieval_queries(
        chunks, max_queries=config.evaluation.auto_sample_queries, random_state=random_state
    )
    return queries, "auto_self_retrieval" if queries else "none"


def _check_embedding(config: RAGConfig) -> None:
    if config.embedding.backend == "sentence_transformers":
        _check_sentence_model(config.embedding.model_name, "rag.embedding.model_name")
    module, package = {"faiss": ("faiss", "faiss-cpu"), "chroma": ("chromadb", "chromadb")}.get(
        config.vector_store.backend, ("", "")
    )
    if module and find_spec(module) is None:
        raise _missing("rag.vector_store.backend", package, f"pip install {package}")


def _check_sentence_model(model: str, origin: str, *, compares: bool = False) -> None:
    """Check an embedding model, or a reranker (``compares``), reading only its small settings files."""
    if find_spec("sentence_transformers") is None:
        raise _missing(origin, "sentence-transformers", "pip install 'yamelias[rag]'")
    disable_hub_kernels_by_default()
    import transformers

    with explain_model_errors(model, origin, token_from="the HF_TOKEN environment variable"):
        if Path(model).is_file():
            raise OSError("it is a file, not a folder.")
        name, modular = _find_sentence_model(transformers, model, "cross-encoder" if compares else "sentence-transformers")
        if modular and not compares:
            return
        settings = transformers.AutoConfig.from_pretrained(name)
    writes = (getattr(settings, "architectures", None) or [""])[0].endswith("ForCausalLM")
    if compares and not (modular or writes or type(settings) in transformers.MODEL_FOR_SEQUENCE_CLASSIFICATION_MAPPING):
        raise ConfigError(
            code="YAM-CFG-014",
            origin=origin,
            cause=f"The model '{model}' ({settings.model_type}) cannot compare a question with a text.",
            hint="Use a reranker, such as cross-encoder/ms-marco-MiniLM-L-6-v2.",
        )


def _find_sentence_model(transformers: Any, model: str, organization: str) -> tuple[str, bool]:
    """Complete a short name as the library does, and tell whether the model lists its own parts."""
    short = not Path(model).exists() and "/" not in model and "\\" not in model
    problem: Exception | None = None
    for name in (f"{organization}/{model}", model) if short else (model,):
        for file in ("modules.json", "config.json"):
            try:
                if transformers.utils.cached_file(name, file):
                    return name, file == "modules.json"
            except (OSError, ValueError) as exc:
                problem = problem or exc
    raise problem or OSError("it has no config.json.")


def _check_generator(config: RAGGeneratorConfig) -> None:
    if config.backend == "openai_compatible":
        _read_secret(config.api_key_env, "rag.generator.api_key_env")
    elif config.backend == "hf_local":
        token = _read_secret(config.hf_token_env, "rag.generator.hf_token_env")
        _check_local_generator(config.model_name, token)


def _check_local_generator(model: str, token: str | None) -> None:
    origin = "rag.generator.model_name"
    if find_spec("torch") is None or find_spec("transformers") is None:
        raise _missing(origin, "torch and transformers", "pip install 'yamelias[llm]'")
    disable_hub_kernels_by_default()
    import transformers

    with explain_model_errors(model, origin):
        original = find_adapted_model(transformers, model, token)
        if original and find_spec("peft") is None:
            raise _missing(origin, "peft", "pip install 'yamelias[llm]'")
        settings = transformers.AutoConfig.from_pretrained(original or model, token=token)
        load_tokenizer(transformers, model, token)
    if type(settings) not in transformers.MODEL_FOR_CAUSAL_LM_MAPPING:
        raise ConfigError(
            code="YAM-CFG-014",
            origin=origin,
            cause=f"The model '{model}' ({settings.model_type}) cannot write answers.",
            hint="Use a model that writes text, such as Qwen/Qwen2.5-0.5B-Instruct.",
        )


def _read_secret(variable: str | None, origin: str) -> str | None:
    if not variable:
        return None
    value = os.environ.get(variable, "").strip()
    if not value:
        raise ConfigError(
            code="YAM-CFG-002",
            origin=origin,
            cause=f"Required environment variable '{variable}' is not set.",
            hint=f"Export '{variable}' before running the RAG step.",
        )
    return value


def _missing(origin: str, package: str, command: str) -> StepExecutionError:
    return StepExecutionError(
        code="YAM-RUN-013", origin=origin, cause=f"This option needs {package}.", hint=f"Install it with: {command}"
    )


def _build_auto_self_retrieval_queries(
    chunks: list[RAGChunk],
    *,
    max_queries: int,
    random_state: int,
) -> list[RAGEvalQuery]:
    """Deterministically build self-retrieval evaluation probes from sampled corpus docs."""
    if max_queries <= 0 or not chunks:
        return []

    first_chunk_by_doc: dict[str, RAGChunk] = {}
    for ch in chunks:
        if ch.doc_id not in first_chunk_by_doc:
            first_chunk_by_doc[ch.doc_id] = ch

    doc_ids = list(first_chunk_by_doc.keys())
    rng = random.Random(random_state)
    if len(doc_ids) > max_queries:
        chosen_ids = rng.sample(doc_ids, max_queries)
    else:
        chosen_ids = doc_ids

    queries: list[RAGEvalQuery] = []
    for doc_id in chosen_ids:
        ch = first_chunk_by_doc[doc_id]
        if ch.title and len(ch.title.split()) >= 3:
            q_text = ch.title.strip()
        else:
            words = ch.text.split()
            q_text = " ".join(words[: min(14, len(words))]).strip()
        if not q_text:
            continue
        queries.append(RAGEvalQuery(question=q_text, expected_doc_ids=[doc_id]))
    return queries
