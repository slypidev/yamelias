"""Document chunking utilities for the yamelias RAG stage."""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any

import pandas as pd

from yamelias.core.config import RAGChunkingConfig, RAGConfig
from yamelias.core.errors import DataError

_SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?])\s+")
_WHITESPACE_RE = re.compile(r"\s+")


@dataclass(frozen=True)
class RAGChunk:
    chunk_id: str
    doc_id: str
    chunk_index: int
    title: str
    label: str
    text: str
    char_count: int
    word_count: int

    def to_record(self) -> dict[str, Any]:
        return {
            "chunk_id": self.chunk_id,
            "doc_id": self.doc_id,
            "chunk_index": self.chunk_index,
            "title": self.title,
            "label": self.label,
            "text": self.text,
            "char_count": self.char_count,
            "word_count": self.word_count,
        }


def _normalize_text(text: str) -> str:
    return _WHITESPACE_RE.sub(" ", text).strip()


def _chunk_by_words(text: str, size: int, overlap: int) -> list[str]:
    words = text.split(" ")
    if len(words) <= size:
        return [text]
    step = max(1, size - overlap)
    chunks: list[str] = []
    start = 0
    while start < len(words):
        end = min(len(words), start + size)
        chunks.append(" ".join(words[start:end]))
        if end >= len(words):
            break
        start += step
    return chunks


def _chunk_by_characters(text: str, size: int, overlap: int) -> list[str]:
    if len(text) <= size:
        return [text]
    step = max(1, size - overlap)
    chunks: list[str] = []
    start = 0
    n = len(text)
    while start < n:
        end = min(n, start + size)
        piece = text[start:end].strip()
        if piece:
            chunks.append(piece)
        if end >= n:
            break
        start += step
    return chunks


def _chunk_by_sentences(text: str, size: int, overlap: int) -> list[str]:
    raw_sentences = [s.strip() for s in _SENTENCE_SPLIT_RE.split(text) if s.strip()]
    if not raw_sentences:
        return [text]

    # Split any oversized single sentence by words so chunk_size is respected.
    units: list[str] = []
    for sent in raw_sentences:
        if len(sent.split()) > size:
            units.extend(_chunk_by_words(sent, size, overlap))
        else:
            units.append(sent)

    chunks: list[str] = []
    current: list[str] = []
    current_words = 0

    for unit in units:
        u_words = len(unit.split())
        if current and current_words + u_words > size:
            chunks.append(" ".join(current))
            max_carry = min(overlap, max(0, size - u_words))
            if max_carry > 0:
                carried: list[str] = []
                carried_words = 0
                for prev in reversed(current):
                    p_words = len(prev.split())
                    if carried_words + p_words > max_carry:
                        break
                    carried.insert(0, prev)
                    carried_words += p_words
                current = carried
                current_words = carried_words
            else:
                current = []
                current_words = 0
        current.append(unit)
        current_words += u_words

    if current:
        chunks.append(" ".join(current))
    return chunks


def chunk_text(text: str, config: RAGChunkingConfig) -> list[str]:
    """Split a single document string into overlapping chunks according to ``config``."""
    cleaned = _normalize_text(text)
    if not cleaned:
        return []

    if config.strategy == "words":
        raw_chunks = _chunk_by_words(cleaned, config.chunk_size, config.chunk_overlap)
    elif config.strategy == "characters":
        raw_chunks = _chunk_by_characters(cleaned, config.chunk_size, config.chunk_overlap)
    else:
        raw_chunks = _chunk_by_sentences(cleaned, config.chunk_size, config.chunk_overlap)

    if len(raw_chunks) <= 1 or config.chunk_overlap == 0:
        return raw_chunks

    # Preserve non-empty first chunk; drop tiny overlap slivers below min_chunk_chars.
    filtered: list[str] = [raw_chunks[0]]
    for piece in raw_chunks[1:]:
        if len(piece) >= config.min_chunk_chars:
            filtered.append(piece)
    return filtered


def chunk_corpus(df: pd.DataFrame, cfg: RAGConfig) -> tuple[list[RAGChunk], dict[str, Any]]:
    """Chunk a corpus DataFrame into provenance-tagged ``RAGChunk`` objects."""
    if cfg.content_column not in df.columns:
        raise DataError(
            code="YAM-DAT-003",
            origin="rag.chunk_corpus",
            cause=f"Missing required content column '{cfg.content_column}' in corpus.",
            hint=f"Available columns: {list(df.columns)}. Update rag.content_column in YAML.",
        )

    if cfg.id_column and cfg.id_column not in df.columns:
        raise DataError(
            code="YAM-DAT-003",
            origin="rag.id_column",
            cause=f"Missing column '{cfg.id_column}', chosen in id_column.",
            hint=f"Available columns: {list(df.columns)}. Leave id_column out to number the rows.",
        )

    work = df.reset_index(drop=True)
    if cfg.max_documents is not None and len(work) > cfg.max_documents:
        work = work.iloc[: cfg.max_documents].reset_index(drop=True)

    has_id = bool(cfg.id_column)
    has_title = bool(cfg.title_column and cfg.title_column in work.columns)
    has_label = bool(cfg.label_column and cfg.label_column in work.columns)

    chunks: list[RAGChunk] = []
    docs_with_chunks = 0
    skipped_empty_docs = 0
    seen_doc_ids: dict[str, int] = {}

    for row_idx, row in work.iterrows():
        raw_content = row[cfg.content_column]
        content = "" if pd.isna(raw_content) else str(raw_content).strip()
        raw_title = row[cfg.title_column] if has_title else ""
        title = "" if (not has_title or pd.isna(raw_title)) else str(raw_title).strip()
        raw_label = row[cfg.label_column] if has_label else ""
        label = "" if (not has_label or pd.isna(raw_label)) else str(raw_label).strip()

        if title and content and title.lower() not in content[: len(title) + 12].lower():
            combined = f"{title}\n{content}"
        else:
            combined = content or title

        pieces = chunk_text(combined, cfg.chunking)
        if not pieces:
            skipped_empty_docs += 1
            continue

        raw_id = row[cfg.id_column] if has_id else None
        base_doc_id = (
            str(raw_id).strip()
            if (has_id and raw_id is not None and not pd.isna(raw_id) and str(raw_id).strip())
            else f"doc_{row_idx}"
        )
        occ = seen_doc_ids.get(base_doc_id, 0)
        seen_doc_ids[base_doc_id] = occ + 1
        chunk_id_prefix = base_doc_id if occ == 0 else f"{base_doc_id}__dup{occ}"

        docs_with_chunks += 1
        for c_idx, piece in enumerate(pieces):
            chunks.append(
                RAGChunk(
                    chunk_id=f"{chunk_id_prefix}#c{c_idx}",
                    doc_id=base_doc_id,
                    chunk_index=c_idx,
                    title=title,
                    label=label,
                    text=piece,
                    char_count=len(piece),
                    word_count=len(piece.split()),
                )
            )

    if not chunks:
        raise DataError(
            code="YAM-DAT-006",
            origin="rag.chunk_corpus",
            cause="Zero non-empty chunks were generated from the corpus.",
            hint="Verify that rag.content_column contains non-empty text rows.",
        )

    word_counts = [c.word_count for c in chunks]
    char_counts = [c.char_count for c in chunks]
    stats = {
        "input_documents": int(len(work)),
        "indexed_documents": int(docs_with_chunks),
        "skipped_empty_documents": int(skipped_empty_docs),
        "total_chunks": int(len(chunks)),
        "avg_chunks_per_doc": round(len(chunks) / max(1, docs_with_chunks), 2),
        "avg_chunk_words": round(sum(word_counts) / len(word_counts), 2),
        "avg_chunk_chars": round(sum(char_counts) / len(char_counts), 2),
        "max_chunk_words": int(max(word_counts)),
        "min_chunk_words": int(min(word_counts)),
        "chunk_strategy": cfg.chunking.strategy,
        "chunk_size": int(cfg.chunking.chunk_size),
        "chunk_overlap": int(cfg.chunking.chunk_overlap),
    }
    return chunks, stats
