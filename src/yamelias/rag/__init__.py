"""Optional RAG stage (chunking, local persisted vector store, hybrid retrieval, generation, and eval)."""

from yamelias.rag.chunker import RAGChunk, chunk_corpus, chunk_text
from yamelias.rag.generator import (
    GenerationOutput,
    build_rag_prompt,
    extract_citations,
    generate_answer,
)
from yamelias.rag.pipeline import RAGQueryResult, RAGRunResult, query_rag_index, run_rag_pipeline
from yamelias.rag.store import (
    BM25LexicalIndex,
    LocalVectorStore,
    RetrievedChunk,
    TfidfChunkEmbedder,
)

__all__ = [
    "BM25LexicalIndex",
    "GenerationOutput",
    "LocalVectorStore",
    "RAGChunk",
    "RAGQueryResult",
    "RAGRunResult",
    "RetrievedChunk",
    "TfidfChunkEmbedder",
    "build_rag_prompt",
    "chunk_corpus",
    "chunk_text",
    "extract_citations",
    "generate_answer",
    "query_rag_index",
    "run_rag_pipeline",
]
