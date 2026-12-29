"""End-to-end RAG indexing, evaluation, and interactive querying pipeline."""

from __future__ import annotations

import json
import random
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal

import pandas as pd

from yamelias.core.config import (
    RAGConfig,
    RAGEvalQuery,
    RAGGeneratorConfig,
    RAGRerankerConfig,
    RAGRetrievalMode,
    RuntimeConfig,
)
from yamelias.core.manifest import sha256_file
from yamelias.rag.chunker import RAGChunk, chunk_corpus
from yamelias.rag.generator import GenerateFn, _HFLocalGeneratorCache, generate_answer
from yamelias.rag.store import (
    DeviceMode,
    EmbedFn,
    LocalVectorStore,
    RerankFn,
    RetrievedChunk,
    tokenize_for_retrieval,
)

EvalSource = Literal["configured_queries", "auto_self_retrieval", "none"]


@dataclass
class RAGRunResult:
    metrics: dict[str, Any]
    query_results_df: pd.DataFrame
    chunk_stats: dict[str, Any]
    index_dir: Path | None
    artifacts: dict[str, dict[str, Any]] = field(default_factory=dict)
    hardware_stats: dict[str, Any] = field(default_factory=dict)
    eval_source: EvalSource = "none"


@dataclass
class RAGQueryResult:
    question: str
    answer: str
    citations: list[int]
    retrieved_chunks: list[dict[str, Any]]
    retrieval_ms: float
    generation_ms: float
    total_ms: float
    groundedness: float
    generator_backend: str
    generator_model: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "question": self.question,
            "answer": self.answer,
            "citations": self.citations,
            "retrieval_ms": self.retrieval_ms,
            "generation_ms": self.generation_ms,
            "total_ms": self.total_ms,
            "groundedness": self.groundedness,
            "generator_backend": self.generator_backend,
            "generator_model": self.generator_model,
            "retrieved_chunks": self.retrieved_chunks,
        }


def _compute_recall_at_k(retrieved_doc_ids: list[str], expected_doc_ids: list[str]) -> float | None:
    if not expected_doc_ids:
        return None
    expected = set(expected_doc_ids)
    retrieved = set(retrieved_doc_ids)
    return round(len(expected & retrieved) / len(expected), 4)


def _compute_hit_at_1(retrieved_doc_ids: list[str], expected_doc_ids: list[str]) -> float | None:
    if not expected_doc_ids:
        return None
    if not retrieved_doc_ids:
        return 0.0
    return 1.0 if retrieved_doc_ids[0] in set(expected_doc_ids) else 0.0


def _compute_mrr(retrieved_doc_ids: list[str], expected_doc_ids: list[str]) -> float | None:
    if not expected_doc_ids:
        return None
    expected = set(expected_doc_ids)
    for rank, doc_id in enumerate(retrieved_doc_ids, start=1):
        if doc_id in expected:
            return round(1.0 / rank, 4)
    return 0.0


def _compute_keyword_hit_rate(text: str, expected_keywords: list[str]) -> float | None:
    if not expected_keywords:
        return None
    low = text.lower()
    hits = sum(1 for kw in expected_keywords if kw.lower() in low)
    return round(hits / len(expected_keywords), 4)


def _compute_token_f1(prediction: str, reference: str | None) -> float | None:
    if not reference or not reference.strip():
        return None
    pred_toks = Counter(tokenize_for_retrieval(prediction))
    ref_toks = Counter(tokenize_for_retrieval(reference))
    if not pred_toks or not ref_toks:
        return 0.0
    overlap = sum((pred_toks & ref_toks).values())
    if overlap == 0:
        return 0.0
    prec = overlap / sum(pred_toks.values())
    rec = overlap / sum(ref_toks.values())
    return round(2.0 * prec * rec / (prec + rec), 4)


def _compute_groundedness(answer: str, retrieved: list[RetrievedChunk]) -> float:
    """Fraction of answer content tokens supported by retrieved chunk context."""
    ans_toks = set(tokenize_for_retrieval(answer))
    if not ans_toks or not retrieved:
        return 0.0
    ctx_toks: set[str] = set()
    for hit in retrieved:
        ctx_toks.update(tokenize_for_retrieval(hit.chunk.text))
    if not ctx_toks:
        return 0.0
    return round(len(ans_toks & ctx_toks) / len(ans_toks), 4)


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


def _mean_non_null(values: list[float | None]) -> float | None:
    clean = [float(v) for v in values if v is not None]
    if not clean:
        return None
    return round(sum(clean) / len(clean), 4)


def run_rag_pipeline(
    df: pd.DataFrame,
    rag_cfg: RAGConfig,
    runtime: RuntimeConfig,
    *,
    output_dir: str | Path,
    embed_fn: EmbedFn | None = None,
    rerank_fn: RerankFn | None = None,
    generate_fn: GenerateFn | None = None,
) -> RAGRunResult:
    """Chunk corpus, build & persist local vector store, evaluate retrieval + generation, and save artifacts."""
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    chunks, chunk_stats = chunk_corpus(df, rag_cfg)
    store, build_stats = LocalVectorStore.build(
        chunks,
        embed_cfg=rag_cfg.embedding,
        store_cfg=rag_cfg.vector_store,
        requested_device=runtime.device,
        embed_fn=embed_fn,
    )

    artifacts: dict[str, dict[str, Any]] = {}
    index_dir: Path | None = None
    if rag_cfg.vector_store.persist:
        index_dir = out_dir / "index"
        idx_hashes = store.save(index_dir)
        for fname, digest in idx_hashes.items():
            artifacts[f"index/{fname}"] = {
                "path": str(index_dir / fname),
                "sha256": digest,
            }

    eval_source: EvalSource = "none"
    eval_queries: list[RAGEvalQuery] = []
    if rag_cfg.evaluation.enabled:
        if rag_cfg.evaluation.queries:
            eval_queries = list(rag_cfg.evaluation.queries)
            eval_source = "configured_queries"
        elif rag_cfg.evaluation.auto_sample_queries > 0:
            eval_queries = _build_auto_self_retrieval_queries(
                chunks,
                max_queries=rag_cfg.evaluation.auto_sample_queries,
                random_state=runtime.random_state,
            )
            eval_source = "auto_self_retrieval" if eval_queries else "none"

    rows: list[dict[str, Any]] = []
    decode_rates: list[float] = []

    try:
        for q_idx, q in enumerate(eval_queries, start=1):
            hits, retrieval_ms = store.search(
                q.question,
                mode=rag_cfg.retrieval.mode,
                top_k=rag_cfg.retrieval.top_k,
                rrf_k=rag_cfg.retrieval.rrf_k,
                reranker_cfg=rag_cfg.retrieval.reranker,
                rerank_fn=rerank_fn,
            )
            gen = generate_answer(
                q.question,
                hits,
                gen_cfg=rag_cfg.generator,
                requested_device=runtime.device,
                generate_fn=generate_fn,
            )
            if gen.decode_tokens_per_sec is not None:
                decode_rates.append(float(gen.decode_tokens_per_sec))

            retrieved_doc_ids = [h.chunk.doc_id for h in hits]
            retrieved_chunk_ids = [h.chunk.chunk_id for h in hits]
            context_concat = " ".join(h.chunk.text for h in hits)

            recall_k = _compute_recall_at_k(retrieved_doc_ids, q.expected_doc_ids)
            hit_1 = _compute_hit_at_1(retrieved_doc_ids, q.expected_doc_ids)
            mrr = _compute_mrr(retrieved_doc_ids, q.expected_doc_ids)
            kw_hit = _compute_keyword_hit_rate(f"{gen.answer} {context_concat}", q.expected_keywords)
            ref_f1 = _compute_token_f1(gen.answer, q.reference_answer)
            grounded = _compute_groundedness(gen.answer, hits)
            top_score = float(hits[0].score) if hits else 0.0
            top_doc = hits[0].chunk.doc_id if hits else ""

            rows.append(
                {
                    "query_id": f"Q{q_idx}",
                    "question": q.question,
                    "top_doc_id": top_doc,
                    "retrieved_doc_ids": ", ".join(retrieved_doc_ids),
                    "retrieved_chunk_ids": ", ".join(retrieved_chunk_ids),
                    "top_score": round(top_score, 4),
                    "recall_at_k": recall_k,
                    "hit_at_1": hit_1,
                    "mrr": mrr,
                    "keyword_hit_rate": kw_hit,
                    "reference_f1": ref_f1,
                    "groundedness": grounded,
                    "citations_count": len(gen.citations),
                    "retrieval_ms": round(retrieval_ms, 3),
                    "generation_ms": round(gen.latency_ms, 3),
                    "total_ms": round(retrieval_ms + gen.latency_ms, 3),
                    "output_tokens": int(gen.output_tokens),
                    "decode_tokens_per_sec": gen.decode_tokens_per_sec,
                    "answer": gen.answer,
                }
            )
    finally:
        if rag_cfg.generator.backend == "hf_local":
            _HFLocalGeneratorCache.clear()

    eval_df = pd.DataFrame(rows)
    eval_csv_path = out_dir / "rag_eval_results.csv"
    eval_df.to_csv(eval_csv_path, index=False, encoding="utf-8")
    artifacts["rag_eval_results.csv"] = {
        "path": str(eval_csv_path),
        "sha256": sha256_file(eval_csv_path),
    }

    mean_retrieval_ms = _mean_non_null([r["retrieval_ms"] for r in rows])
    mean_generation_ms = _mean_non_null([r["generation_ms"] for r in rows])
    mean_total_ms = _mean_non_null([r["total_ms"] for r in rows])
    mean_recall_k = _mean_non_null([r["recall_at_k"] for r in rows])
    mean_hit_1 = _mean_non_null([r["hit_at_1"] for r in rows])
    mean_mrr = _mean_non_null([r["mrr"] for r in rows])
    mean_kw_hit = _mean_non_null([r["keyword_hit_rate"] for r in rows])
    mean_ref_f1 = _mean_non_null([r["reference_f1"] for r in rows])
    mean_grounded = _mean_non_null([r["groundedness"] for r in rows])
    mean_top_score = _mean_non_null([r["top_score"] for r in rows])
    mean_decode_tps = round(sum(decode_rates) / len(decode_rates), 2) if decode_rates else None

    metrics: dict[str, Any] = {
        "eval_source": eval_source,
        "evaluated_queries": int(len(rows)),
        "retrieval_mode": rag_cfg.retrieval.mode,
        "top_k": int(rag_cfg.retrieval.top_k),
        "reranker_enabled": bool(rag_cfg.retrieval.reranker.enabled),
        "generator_backend": rag_cfg.generator.backend,
        "generator_model": (
            "extractive_sentence_ranker"
            if rag_cfg.generator.backend == "extractive"
            else rag_cfg.generator.model_name
        ),
        **chunk_stats,
        **build_stats,
        "mean_top_score": mean_top_score,
        "mean_recall_at_k": mean_recall_k,
        "mean_hit_at_1": mean_hit_1,
        "mean_mrr": mean_mrr,
        "mean_keyword_hit_rate": mean_kw_hit,
        "mean_reference_f1": mean_ref_f1,
        "mean_groundedness": mean_grounded,
        "mean_retrieval_ms": mean_retrieval_ms,
        "mean_generation_ms": mean_generation_ms,
        "mean_total_ms": mean_total_ms,
        "mean_decode_tokens_per_sec": mean_decode_tps,
    }

    meta_payload = {
        "metrics": metrics,
        "config": {
            "chunking": rag_cfg.chunking.model_dump(mode="json"),
            "embedding": rag_cfg.embedding.model_dump(mode="json"),
            "vector_store": rag_cfg.vector_store.model_dump(mode="json"),
            "retrieval": rag_cfg.retrieval.model_dump(mode="json"),
            "generator": rag_cfg.generator.model_dump(mode="json"),
        },
    }
    meta_path = out_dir / "rag_meta.json"
    meta_path.write_text(json.dumps(meta_payload, indent=2), encoding="utf-8")
    artifacts["rag_meta.json"] = {
        "path": str(meta_path),
        "sha256": sha256_file(meta_path),
    }

    hardware_stats = {
        "device_used": build_stats["device_used"],
        "index_build_seconds": build_stats["index_build_seconds"],
        "chunks_per_sec": build_stats["chunks_per_sec"],
        "mean_retrieval_ms": mean_retrieval_ms,
        "mean_generation_ms": mean_generation_ms,
        "mean_decode_tokens_per_sec": mean_decode_tps,
    }
    return RAGRunResult(
        metrics=metrics,
        query_results_df=eval_df,
        chunk_stats=chunk_stats,
        index_dir=index_dir,
        artifacts=artifacts,
        hardware_stats=hardware_stats,
        eval_source=eval_source,
    )


def query_rag_index(
    index_dir: str | Path,
    question: str,
    *,
    top_k: int = 5,
    retrieval_mode: RAGRetrievalMode = "dense",
    rrf_k: int = 60,
    reranker_cfg: RAGRerankerConfig | None = None,
    generator_cfg: RAGGeneratorConfig | None = None,
    requested_device: DeviceMode = "auto",
    embed_fn: EmbedFn | None = None,
    rerank_fn: RerankFn | None = None,
    generate_fn: GenerateFn | None = None,
) -> RAGQueryResult:
    """Load a persisted RAG index from ``index_dir`` and answer ``question``."""
    store = LocalVectorStore.load(
        index_dir,
        requested_device=requested_device,
        embed_fn=embed_fn,
    )
    gen_cfg = generator_cfg if generator_cfg is not None else RAGGeneratorConfig(backend="extractive")
    effective_reranker = reranker_cfg
    if effective_reranker is None and rerank_fn is not None:
        effective_reranker = RAGRerankerConfig(enabled=True, candidate_k=max(top_k, top_k * 2))
    hits, retrieval_ms = store.search(
        question,
        mode=retrieval_mode,
        top_k=top_k,
        rrf_k=rrf_k,
        reranker_cfg=effective_reranker,
        rerank_fn=rerank_fn,
    )
    gen = generate_answer(
        question,
        hits,
        gen_cfg=gen_cfg,
        requested_device=requested_device,
        generate_fn=generate_fn,
    )
    grounded = _compute_groundedness(gen.answer, hits)
    return RAGQueryResult(
        question=question,
        answer=gen.answer,
        citations=gen.citations,
        retrieved_chunks=[
            {
                "rank": h.rank,
                "score": h.score,
                "source": h.source,
                "chunk_id": h.chunk.chunk_id,
                "doc_id": h.chunk.doc_id,
                "title": h.chunk.title,
                "label": h.chunk.label,
                "text": h.chunk.text,
            }
            for h in hits
        ],
        retrieval_ms=round(retrieval_ms, 3),
        generation_ms=round(gen.latency_ms, 3),
        total_ms=round(retrieval_ms + gen.latency_ms, 3),
        groundedness=grounded,
        generator_backend=gen.backend,
        generator_model=gen.model_name,
    )
