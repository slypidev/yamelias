"""Local persisted vector stores (NumPy / FAISS / Chroma), embedders, BM25, and hybrid RRF retrieval."""

from __future__ import annotations

import json
import logging
import math
import shutil
import time
from collections import Counter
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

import numpy as np
import pandas as pd
from scipy import sparse

from yamelias.core.benchmark import detect_hardware, resolve_backend_device
from yamelias.core.config import (
    RAGEmbeddingConfig,
    RAGRerankerConfig,
    RAGRetrievalMode,
    RAGVectorStoreConfig,
)
from yamelias.core.errors import DataError, StepExecutionError
from yamelias.core.hf import disable_hub_kernels_by_default
from yamelias.core.manifest import sha256_file
from yamelias.core.words import WORDS_VERSION, split_words
from yamelias.rag.chunker import RAGChunk

_LOGGER = logging.getLogger(__name__)

DeviceMode = Literal["auto", "cpu", "cuda"]
EmbedFn = Callable[[list[str]], np.ndarray]
RerankFn = Callable[[str, list[str]], list[float]]


def tokenize_for_retrieval(text: str) -> list[str]:
    """Return the words and numbers that TF-IDF and BM25 look up."""
    return split_words(text, min_digits=2)


@dataclass(frozen=True)
class RetrievedChunk:
    chunk: RAGChunk
    score: float
    rank: int
    source: str


def _l2_normalize_dense(matrix: np.ndarray) -> np.ndarray:
    arr = np.asarray(matrix, dtype=np.float32)
    if arr.ndim == 1:
        arr = arr.reshape(1, -1)
    norms = np.linalg.norm(arr, axis=1, keepdims=True)
    safe_norms = np.where(norms > 1e-12, norms, 1.0)
    return (arr / safe_norms).astype(np.float32)


class TfidfChunkEmbedder:
    """Zero-pickle, JSON-serializable sublinear TF-IDF sparse embedder."""

    def __init__(
        self,
        *,
        vocabulary: dict[str, int],
        idf: np.ndarray,
        max_features: int = 20000,
    ) -> None:
        self.vocabulary = vocabulary
        self.idf = np.asarray(idf, dtype=np.float32)
        self.max_features = max_features

    @property
    def dim(self) -> int:
        return int(len(self.vocabulary))

    @classmethod
    def fit(cls, texts: list[str], *, max_features: int = 20000) -> TfidfChunkEmbedder:
        n_docs = len(texts)
        df_counts: Counter[str] = Counter()
        for text in texts:
            df_counts.update(set(tokenize_for_retrieval(text)))

        if not df_counts:
            # Fallback single dummy token so empty-vocabulary corpora still produce valid 1-D matrices.
            return cls(vocabulary={"__empty__": 0}, idf=np.ones(1, dtype=np.float32), max_features=max_features)

        most_common = sorted(df_counts.items(), key=lambda kv: (-kv[1], kv[0]))[:max_features]
        vocab = {term: idx for idx, (term, _) in enumerate(most_common)}
        idf = np.array(
            [math.log((1.0 + n_docs) / (1.0 + df_counts[term])) + 1.0 for term, _ in most_common],
            dtype=np.float32,
        )
        return cls(vocabulary=vocab, idf=idf, max_features=max_features)

    def transform_csr(self, texts: list[str]) -> sparse.csr_matrix:
        indptr = [0]
        indices: list[int] = []
        data: list[float] = []
        vocab = self.vocabulary
        idf = self.idf

        for text in texts:
            counts = Counter(tok for tok in tokenize_for_retrieval(text) if tok in vocab)
            if counts:
                row_idx: list[int] = []
                row_val: list[float] = []
                sq_norm = 0.0
                for tok, tf in counts.items():
                    col = vocab[tok]
                    w = (1.0 + math.log(float(tf))) * float(idf[col])
                    row_idx.append(col)
                    row_val.append(w)
                    sq_norm += w * w
                inv_norm = 1.0 / math.sqrt(sq_norm) if sq_norm > 1e-12 else 1.0
                indices.extend(row_idx)
                data.extend(v * inv_norm for v in row_val)
            indptr.append(len(indices))

        return sparse.csr_matrix(
            (
                np.asarray(data, dtype=np.float32),
                np.asarray(indices, dtype=np.int32),
                np.asarray(indptr, dtype=np.int32),
            ),
            shape=(len(texts), self.dim),
            dtype=np.float32,
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "vocabulary": self.vocabulary,
            "idf": [float(v) for v in self.idf.tolist()],
            "max_features": int(self.max_features),
            "words_version": WORDS_VERSION,
        }

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> TfidfChunkEmbedder:
        if payload.get("words_version") != WORDS_VERSION:
            _LOGGER.warning(
                "This RAG index was made by another version of yamelias, which split some words differently. "
                "Build it again if its texts are not in English: searches may miss words."
            )
        vocab = {str(k): int(v) for k, v in payload["vocabulary"].items()}
        idf = np.asarray(payload["idf"], dtype=np.float32)
        return cls(vocabulary=vocab, idf=idf, max_features=int(payload.get("max_features", 20000)))


class SentenceTransformerChunkEmbedder:
    """Lazy-loaded dense SentenceTransformer embedder with per-backend CUDA gating."""

    def __init__(
        self,
        *,
        model_name: str,
        batch_size: int = 64,
        normalize: bool = True,
        device: str = "cpu",
    ) -> None:
        self.model_name = model_name
        self.batch_size = batch_size
        self.normalize = normalize
        self.device = device
        self._model: Any = None

    def _load_model(self) -> Any:
        if self._model is not None:
            return self._model
        disable_hub_kernels_by_default()
        try:
            from sentence_transformers import SentenceTransformer
        except ImportError as exc:
            raise StepExecutionError(
                code="YAM-RUN-013",
                origin="rag.embedding.sentence_transformers",
                cause="RAG dense embeddings require 'sentence-transformers'.",
                hint="Install the optional RAG extra with: pip install 'yamelias[rag]'",
            ) from exc
        self._model = SentenceTransformer(self.model_name, device=self.device)
        return self._model

    def encode(self, texts: list[str]) -> np.ndarray:
        model = self._load_model()
        arr = model.encode(
            texts,
            batch_size=self.batch_size,
            show_progress_bar=False,
            convert_to_numpy=True,
            normalize_embeddings=self.normalize,
        )
        out = np.asarray(arr, dtype=np.float32)
        return _l2_normalize_dense(out) if self.normalize else out


class BM25LexicalIndex:
    """Lightweight Okapi BM25 lexical index over chunk texts with inverted postings."""

    def __init__(self, texts: list[str], *, k1: float = 1.5, b: float = 0.75) -> None:
        self.k1 = k1
        self.b = b
        self.n_docs = len(texts)
        self.doc_freqs: list[Counter[str]] = []
        self.postings: dict[str, list[tuple[int, int]]] = {}
        self.doc_lens: np.ndarray = np.zeros(self.n_docs, dtype=np.float32)

        for idx, text in enumerate(texts):
            toks = tokenize_for_retrieval(text)
            counts = Counter(toks)
            self.doc_freqs.append(counts)
            self.doc_lens[idx] = float(len(toks))
            for term, tf in counts.items():
                self.postings.setdefault(term, []).append((idx, tf))

        self.avgdl = float(self.doc_lens.mean()) if self.n_docs > 0 else 0.0
        self.idf: dict[str, float] = {
            term: math.log(1.0 + (self.n_docs - len(docs) + 0.5) / (len(docs) + 0.5))
            for term, docs in self.postings.items()
        }

    def search(self, query: str, top_k: int) -> list[tuple[int, float]]:
        if self.n_docs == 0:
            return []
        q_tokens = tokenize_for_retrieval(query)
        if not q_tokens:
            return []

        scores = np.zeros(self.n_docs, dtype=np.float64)
        avgdl = self.avgdl if self.avgdl > 0 else 1.0
        for tok in set(q_tokens):
            idf = self.idf.get(tok)
            if idf is None:
                continue
            for idx, tf in self.postings[tok]:
                denom = tf + self.k1 * (1.0 - self.b + self.b * (float(self.doc_lens[idx]) / avgdl))
                scores[idx] += idf * ((tf * (self.k1 + 1.0)) / denom)

        k = min(top_k, self.n_docs)
        order = np.argsort(-scores, kind="mergesort")[:k]
        return [(int(i), float(scores[i])) for i in order if scores[i] > 0.0]


def _save_csr_no_pickle(path: Path, mat: sparse.csr_matrix) -> None:
    csr = mat.tocsr()
    np.savez(
        path,
        data=csr.data.astype(np.float32),
        indices=csr.indices.astype(np.int32),
        indptr=csr.indptr.astype(np.int32),
        shape=np.asarray(csr.shape, dtype=np.int64),
    )


def _chunks_from_dataframe(df: pd.DataFrame) -> list[RAGChunk]:
    titles = df["title"].tolist() if "title" in df.columns else [""] * len(df)
    labels = df["label"].tolist() if "label" in df.columns else [""] * len(df)
    return [
        RAGChunk(
            chunk_id=str(cid),
            doc_id=str(did),
            chunk_index=int(cidx),
            title=str(ttl),
            label=str(lbl),
            text=str(txt),
            char_count=int(cc),
            word_count=int(wc),
        )
        for cid, did, cidx, ttl, lbl, txt, cc, wc in zip(
            df["chunk_id"], df["doc_id"], df["chunk_index"], titles, labels, df["text"], df["char_count"], df["word_count"]
        )
    ]


def _load_csr_no_pickle(path: Path) -> sparse.csr_matrix:
    with np.load(path, allow_pickle=False) as archive:
        shape = tuple(int(v) for v in archive["shape"].tolist())
        return sparse.csr_matrix(
            (archive["data"], archive["indices"], archive["indptr"]),
            shape=shape,
            dtype=np.float32,
        )


def _import_faiss() -> Any:
    try:
        import faiss  # type: ignore[import-not-found]
    except ImportError as exc:
        raise StepExecutionError(
            code="YAM-RUN-013",
            origin="rag.vector_store.faiss",
            cause="FAISS vector store requires 'faiss-cpu'.",
            hint="Install the optional RAG extra with: pip install 'yamelias[rag]'",
        ) from exc
    return faiss


def _import_chromadb() -> Any:
    try:
        import chromadb  # type: ignore[import-not-found]
    except ImportError as exc:
        raise StepExecutionError(
            code="YAM-RUN-013",
            origin="rag.vector_store.chroma",
            cause="Chroma vector store requires 'chromadb'.",
            hint="Install chromadb with: pip install chromadb",
        ) from exc
    return chromadb


INDEX_FILES = (
    "chunks.parquet", "tfidf_vocab.json", "tfidf_matrix.npz", "index.faiss", "embeddings.npy", "index_meta.json",
)  # fmt: skip


def remove_index(folder: Path, *, keep_chroma: bool = False) -> None:
    """Delete the files of an earlier index, and nothing else. An open Chroma database cannot be deleted."""
    for name in INDEX_FILES:
        (folder / name).unlink(missing_ok=True)
    if not keep_chroma:
        shutil.rmtree(folder / "chroma_db", ignore_errors=True)


class LocalVectorStore:
    """Persisted local RAG vector store supporting NumPy, FAISS, Chroma, BM25, RRF, and CrossEncoder."""

    def __init__(
        self,
        *,
        chunks: list[RAGChunk],
        embed_cfg: RAGEmbeddingConfig,
        store_cfg: RAGVectorStoreConfig,
        device_used: str,
        tfidf_embedder: TfidfChunkEmbedder | None = None,
        tfidf_matrix: sparse.csr_matrix | None = None,
        st_embedder: SentenceTransformerChunkEmbedder | None = None,
        dense_embeddings: np.ndarray | None = None,
        faiss_index: Any = None,
        chroma_collection: Any = None,
        embed_fn: EmbedFn | None = None,
        embedding_dim: int = 0,
    ) -> None:
        self.chunks = chunks
        self.embed_cfg = embed_cfg
        self.store_cfg = store_cfg
        self.device_used = device_used
        self._tfidf_embedder = tfidf_embedder
        self._tfidf_matrix = tfidf_matrix
        self._st_embedder = st_embedder
        self._dense_embeddings = dense_embeddings
        self._faiss_index = faiss_index
        self._chroma_collection = chroma_collection
        self._embed_fn = embed_fn
        self.embedding_dim = embedding_dim
        self._bm25 = BM25LexicalIndex([c.text for c in chunks])
        self._cross_encoders: dict[str, Any] = {}

    @classmethod
    def build(
        cls,
        chunks: list[RAGChunk],
        *,
        embed_cfg: RAGEmbeddingConfig,
        store_cfg: RAGVectorStoreConfig,
        requested_device: DeviceMode = "auto",
        embed_fn: EmbedFn | None = None,
    ) -> tuple[LocalVectorStore, dict[str, Any]]:
        if not chunks:
            raise DataError(
                code="YAM-DAT-006",
                origin="rag.store.build",
                cause="Cannot build RAG vector store from zero chunks.",
            )

        t0 = time.perf_counter()
        needs_torch = embed_cfg.backend == "sentence_transformers" and embed_fn is None
        if needs_torch and requested_device != "cpu":
            hw = detect_hardware(requested_device, probe_gpu=True)
            device_used = resolve_backend_device(requested_device, backend="torch", hardware=hw)
        else:
            device_used = "cpu"
        texts = [c.text for c in chunks]
        total_words = sum(c.word_count for c in chunks)

        tfidf_embedder: TfidfChunkEmbedder | None = None
        tfidf_matrix: sparse.csr_matrix | None = None
        st_embedder: SentenceTransformerChunkEmbedder | None = None
        dense_embeddings: np.ndarray | None = None
        faiss_index: Any = None
        embedding_dim = 0

        if embed_fn is not None:
            raw_vec = np.asarray(embed_fn(texts), dtype=np.float32)
            dense_embeddings = _l2_normalize_dense(raw_vec) if embed_cfg.normalize else raw_vec
            embedding_dim = int(dense_embeddings.shape[1])
        elif embed_cfg.backend == "tfidf":
            tfidf_embedder = TfidfChunkEmbedder.fit(texts, max_features=embed_cfg.max_features)
            tfidf_matrix = tfidf_embedder.transform_csr(texts)
            embedding_dim = tfidf_embedder.dim
        else:
            st_embedder = SentenceTransformerChunkEmbedder(
                model_name=embed_cfg.model_name,
                batch_size=embed_cfg.batch_size,
                normalize=embed_cfg.normalize,
                device=device_used,
            )
            dense_embeddings = st_embedder.encode(texts)
            embedding_dim = int(dense_embeddings.shape[1])

        if store_cfg.backend == "faiss":
            if dense_embeddings is None:
                raise DataError(
                    code="YAM-DAT-007",
                    origin="rag.store.faiss",
                    cause="FAISS requires dense embeddings.",
                )
            faiss = _import_faiss()
            faiss_index = faiss.IndexFlatIP(embedding_dim)
            faiss_index.add(np.ascontiguousarray(dense_embeddings, dtype=np.float32))
        elif store_cfg.backend == "chroma":
            if dense_embeddings is None:
                raise DataError(
                    code="YAM-DAT-007",
                    origin="rag.store.chroma",
                    cause="Chroma requires dense embeddings.",
                )
            # Validate import eagerly so missing chromadb fails clearly before save().
            _import_chromadb()

        elapsed = max(1e-6, time.perf_counter() - t0)
        store = cls(
            chunks=chunks,
            embed_cfg=embed_cfg,
            store_cfg=store_cfg,
            device_used=device_used,
            tfidf_embedder=tfidf_embedder,
            tfidf_matrix=tfidf_matrix,
            st_embedder=st_embedder,
            dense_embeddings=dense_embeddings,
            faiss_index=faiss_index,
            embed_fn=embed_fn,
            embedding_dim=embedding_dim,
        )
        build_stats = {
            "embedding_backend": "custom_fn" if embed_fn is not None else embed_cfg.backend,
            "embedding_model": embed_cfg.model_name if embed_cfg.backend == "sentence_transformers" else "tfidf",
            "vector_store_backend": store_cfg.backend,
            "embedding_dim": int(embedding_dim),
            "device_used": device_used,
            "index_build_seconds": round(elapsed, 4),
            "chunks_per_sec": round(len(chunks) / elapsed, 2),
            "embed_words_per_sec": round(total_words / elapsed, 2),
        }
        return store, build_stats

    def save(self, index_dir: str | Path) -> dict[str, str]:
        """Persist chunks, vector index, and metadata to ``index_dir`` without pickle."""
        out_dir = Path(index_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        remove_index(out_dir, keep_chroma=self.store_cfg.backend == "chroma")  # it could be of another kind
        hashes: dict[str, str] = {}

        chunks_path = out_dir / "chunks.parquet"
        pd.DataFrame([c.to_record() for c in self.chunks]).to_parquet(chunks_path, index=False)
        hashes[chunks_path.name] = sha256_file(chunks_path)

        storage_format = "dense_npy"
        if self._tfidf_embedder is not None and self._tfidf_matrix is not None:
            storage_format = "tfidf_sparse_npz"
            vocab_path = out_dir / "tfidf_vocab.json"
            vocab_path.write_text(json.dumps(self._tfidf_embedder.to_dict(), ensure_ascii=False), encoding="utf-8")
            hashes[vocab_path.name] = sha256_file(vocab_path)

            mat_path = out_dir / "tfidf_matrix.npz"
            _save_csr_no_pickle(mat_path, self._tfidf_matrix)
            hashes[mat_path.name] = sha256_file(mat_path)
        elif self.store_cfg.backend == "faiss" and self._faiss_index is not None:
            storage_format = "faiss_flat_ip"
            faiss = _import_faiss()
            faiss_path = out_dir / "index.faiss"
            faiss.write_index(self._faiss_index, str(faiss_path))
            hashes[faiss_path.name] = sha256_file(faiss_path)
        elif self.store_cfg.backend == "chroma" and self._dense_embeddings is not None:
            storage_format = "chroma_persistent"
            chromadb = _import_chromadb()
            chroma_dir = out_dir / "chroma_db"
            client = chromadb.PersistentClient(path=str(chroma_dir))
            for old in client.list_collections():
                client.delete_collection(getattr(old, "name", old))
            collection = client.create_collection(
                name=self.store_cfg.collection_name,
                metadata={"hnsw:space": "cosine"},
            )
            max_batch = 2000
            get_max_bs = getattr(client, "get_max_batch_size", None)
            if callable(get_max_bs):
                try:
                    max_batch = min(2000, max(1, int(get_max_bs())))
                except Exception:
                    max_batch = 2000

            for start in range(0, len(self.chunks), max_batch):
                end = min(len(self.chunks), start + max_batch)
                batch_chunks = self.chunks[start:end]
                collection.add(
                    ids=[c.chunk_id for c in batch_chunks],
                    embeddings=self._dense_embeddings[start:end].tolist(),
                    documents=[c.text for c in batch_chunks],
                    metadatas=[
                        {"doc_id": c.doc_id, "chunk_index": c.chunk_index, "label": c.label, "idx": i}
                        for i, c in enumerate(batch_chunks, start=start)
                    ],
                )
            self._chroma_collection = collection
        elif self._dense_embeddings is not None:
            emb_path = out_dir / "embeddings.npy"
            np.save(emb_path, self._dense_embeddings.astype(np.float32), allow_pickle=False)
            hashes[emb_path.name] = sha256_file(emb_path)

        meta_path = out_dir / "index_meta.json"
        meta = {
            "version": 1,
            "storage_format": storage_format,
            "chunk_count": len(self.chunks),
            "embedding_dim": int(self.embedding_dim),
            "embedding": self.embed_cfg.model_dump(mode="json"),
            "vector_store": self.store_cfg.model_dump(mode="json"),
            "files_sha256": hashes,
        }
        meta_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")
        hashes[meta_path.name] = sha256_file(meta_path)
        return hashes

    @classmethod
    def load(
        cls,
        index_dir: str | Path,
        *,
        requested_device: DeviceMode = "auto",
        embed_fn: EmbedFn | None = None,
    ) -> LocalVectorStore:
        """Load a persisted ``LocalVectorStore`` from ``index_dir`` safely (zero pickle)."""
        root = Path(index_dir)
        meta_path = root / "index_meta.json"
        chunks_path = root / "chunks.parquet"
        if not meta_path.exists() or not chunks_path.exists():
            raise DataError(
                code="YAM-DAT-008",
                origin=str(root),
                cause=f"RAG index metadata or chunks missing in '{root}'.",
                hint="Pass a valid run's 'rag/index' directory produced by yamelias.",
            )

        try:
            meta = json.loads(meta_path.read_text(encoding="utf-8"))
            embed_cfg = RAGEmbeddingConfig.model_validate(meta["embedding"])
            store_cfg = RAGVectorStoreConfig.model_validate(meta["vector_store"])
        except Exception as exc:
            raise DataError(
                code="YAM-DAT-008",
                origin=str(meta_path),
                cause=f"Corrupt or invalid RAG index metadata in '{meta_path}': {exc}",
                hint="Rebuild the index with 'yamelias-rag' or 'yamelias run <config.yml> --only rag'.",
            ) from None

        recorded_hashes = meta.get("files_sha256")
        if isinstance(recorded_hashes, dict):
            for fname, expected_digest in recorded_hashes.items():
                if fname == "index_meta.json":
                    continue
                target_file = root / str(fname)
                if not target_file.exists():
                    raise DataError(
                        code="YAM-DAT-008",
                        origin=str(target_file),
                        cause=f"Persisted RAG index file missing: '{fname}'.",
                        hint="Rebuild the index with 'yamelias-rag' or 'yamelias run <config.yml> --only rag'.",
                    )
                actual_digest = sha256_file(target_file)
                if actual_digest != str(expected_digest):
                    raise DataError(
                        code="YAM-DAT-008",
                        origin=str(target_file),
                        cause=f"SHA-256 integrity mismatch for RAG index file '{fname}'.",
                        hint="Do not load tampered or corrupted index files; rebuild the RAG index.",
                    )

        storage_format = str(meta.get("storage_format", "dense_npy"))

        try:
            df = pd.read_parquet(chunks_path)
        except Exception as exc:
            raise DataError(
                code="YAM-DAT-008",
                origin=str(chunks_path),
                cause=f"Could not read RAG chunks parquet '{chunks_path}': {exc}",
            ) from None

        chunks = _chunks_from_dataframe(df)

        needs_torch = embed_cfg.backend == "sentence_transformers" and embed_fn is None
        if needs_torch and requested_device != "cpu":
            hw = detect_hardware(requested_device, probe_gpu=True)
            device_used = resolve_backend_device(requested_device, backend="torch", hardware=hw)
        else:
            device_used = "cpu"

        tfidf_embedder: TfidfChunkEmbedder | None = None
        tfidf_matrix: sparse.csr_matrix | None = None
        st_embedder: SentenceTransformerChunkEmbedder | None = None
        dense_embeddings: np.ndarray | None = None
        faiss_index: Any = None
        chroma_collection: Any = None

        if storage_format == "tfidf_sparse_npz":
            vocab_payload = json.loads((root / "tfidf_vocab.json").read_text(encoding="utf-8"))
            tfidf_embedder = TfidfChunkEmbedder.from_dict(vocab_payload)
            tfidf_matrix = _load_csr_no_pickle(root / "tfidf_matrix.npz")
        else:
            if embed_fn is None and embed_cfg.backend == "sentence_transformers":
                st_embedder = SentenceTransformerChunkEmbedder(
                    model_name=embed_cfg.model_name,
                    batch_size=embed_cfg.batch_size,
                    normalize=embed_cfg.normalize,
                    device=device_used,
                )
            if storage_format == "faiss_flat_ip":
                faiss = _import_faiss()
                faiss_index = faiss.read_index(str(root / "index.faiss"))
            elif storage_format == "chroma_persistent":
                chromadb = _import_chromadb()
                client = chromadb.PersistentClient(path=str(root / "chroma_db"))
                chroma_collection = client.get_collection(store_cfg.collection_name)
            else:
                dense_embeddings = np.load(root / "embeddings.npy", allow_pickle=False).astype(np.float32)

        return cls(
            chunks=chunks,
            embed_cfg=embed_cfg,
            store_cfg=store_cfg,
            device_used=device_used,
            tfidf_embedder=tfidf_embedder,
            tfidf_matrix=tfidf_matrix,
            st_embedder=st_embedder,
            dense_embeddings=dense_embeddings,
            faiss_index=faiss_index,
            chroma_collection=chroma_collection,
            embed_fn=embed_fn,
            embedding_dim=int(meta.get("embedding_dim", 0)),
        )

    def _encode_query_dense(self, query: str) -> np.ndarray:
        if self._embed_fn is not None:
            raw = np.asarray(self._embed_fn([query]), dtype=np.float32)
            return _l2_normalize_dense(raw) if self.embed_cfg.normalize else raw.reshape(1, -1)
        if self._st_embedder is not None:
            return self._st_embedder.encode([query])
        raise StepExecutionError(
            code="YAM-RUN-013",
            origin="rag.store.encode_query",
            cause="Dense query encoder is not initialized for this vector store.",
        )

    def _search_vector(self, query: str, top_k: int) -> list[tuple[int, float]]:
        k = min(top_k, len(self.chunks))
        if k <= 0:
            return []

        if self._tfidf_embedder is not None and self._tfidf_matrix is not None:
            q_csr = self._tfidf_embedder.transform_csr([query])
            scores = np.asarray((self._tfidf_matrix @ q_csr.T).toarray(), dtype=np.float64).ravel()
            order = np.argsort(-scores, kind="mergesort")[:k]
            return [(int(i), float(scores[i])) for i in order if scores[i] > 0.0]

        q_vec = self._encode_query_dense(query)
        if self._faiss_index is not None:
            dists, idxs = self._faiss_index.search(np.ascontiguousarray(q_vec, dtype=np.float32), k)
            return [
                (int(idx), float(score))
                for idx, score in zip(idxs[0].tolist(), dists[0].tolist())
                if idx >= 0 and float(score) > 0.0
            ]

        if self._chroma_collection is not None:
            res = self._chroma_collection.query(query_embeddings=q_vec.tolist(), n_results=k)
            metas = (res.get("metadatas") or [[]])[0]
            dists = (res.get("distances") or [[]])[0]
            out: list[tuple[int, float]] = []
            for m, d in zip(metas, dists):
                idx = int(m.get("idx", -1))
                sim = float(1.0 - float(d))
                if 0 <= idx < len(self.chunks) and sim > 0.0:
                    out.append((idx, sim))
            return out

        if self._dense_embeddings is None:
            return []
        scores = (self._dense_embeddings @ q_vec[0]).astype(np.float64)
        order = np.argsort(-scores, kind="mergesort")[:k]
        return [(int(i), float(scores[i])) for i in order if scores[i] > 0.0]

    def _rerank(
        self,
        query: str,
        candidates: list[tuple[int, float]],
        *,
        reranker_cfg: RAGRerankerConfig,
        rerank_fn: RerankFn | None = None,
    ) -> list[tuple[int, float]]:
        if not candidates:
            return []
        texts = [self.chunks[idx].text for idx, _ in candidates]
        if rerank_fn is not None:
            scores = [float(s) for s in rerank_fn(query, texts)]
        else:
            model = self._cross_encoders.get(reranker_cfg.model_name)
            if model is None:
                disable_hub_kernels_by_default()
                try:
                    from sentence_transformers import CrossEncoder
                except ImportError as exc:
                    raise StepExecutionError(
                        code="YAM-RUN-013",
                        origin="rag.retrieval.reranker",
                        cause="CrossEncoder reranking requires 'sentence-transformers'.",
                        hint="Install with: pip install 'yamelias[rag]'",
                    ) from exc
                model = CrossEncoder(reranker_cfg.model_name, device=self.device_used)
                self._cross_encoders[reranker_cfg.model_name] = model
            raw_scores = model.predict([(query, t) for t in texts])
            scores = [float(s) for s in raw_scores]

        if len(scores) != len(candidates):
            raise StepExecutionError(
                code="YAM-RUN-013",
                origin="rag.retrieval.reranker",
                cause=f"Reranker returned {len(scores)} scores for {len(candidates)} candidates.",
            )
        paired = [(candidates[i][0], scores[i]) for i in range(len(candidates))]
        paired.sort(key=lambda item: (-item[1], item[0]))
        return paired

    def search(
        self,
        query: str,
        *,
        mode: RAGRetrievalMode = "dense",
        top_k: int = 5,
        rrf_k: int = 60,
        reranker_cfg: RAGRerankerConfig | None = None,
        rerank_fn: RerankFn | None = None,
    ) -> tuple[list[RetrievedChunk], float]:
        """Retrieve top-k chunks using dense, lexical (BM25), or hybrid (RRF) search + optional reranker."""
        t0 = time.perf_counter()
        use_reranker = bool(reranker_cfg is not None and reranker_cfg.enabled)
        fetch_k = min(
            len(self.chunks),
            reranker_cfg.candidate_k if use_reranker and reranker_cfg is not None else top_k,
        )

        if mode == "dense":
            ranked = self._search_vector(query, fetch_k)
            source_label = "dense"
        elif mode == "lexical":
            ranked = self._bm25.search(query, fetch_k)
            source_label = "lexical"
        else:
            dense_hits = self._search_vector(query, fetch_k)
            lex_hits = self._bm25.search(query, fetch_k)
            fused: dict[int, float] = {}
            for r_idx, (c_idx, _) in enumerate(dense_hits, start=1):
                fused[c_idx] = fused.get(c_idx, 0.0) + 1.0 / (rrf_k + r_idx)
            for r_idx, (c_idx, _) in enumerate(lex_hits, start=1):
                fused[c_idx] = fused.get(c_idx, 0.0) + 1.0 / (rrf_k + r_idx)
            ranked = sorted(fused.items(), key=lambda kv: (-kv[1], kv[0]))[:fetch_k]
            source_label = "hybrid_rrf"

        if use_reranker and reranker_cfg is not None and ranked:
            ranked = self._rerank(query, ranked, reranker_cfg=reranker_cfg, rerank_fn=rerank_fn)
            source_label = f"{source_label}+rerank"

        final_hits = ranked[:top_k]
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        results = [
            RetrievedChunk(
                chunk=self.chunks[idx],
                score=round(float(score), 6),
                rank=rank,
                source=source_label,
            )
            for rank, (idx, score) in enumerate(final_hits, start=1)
        ]
        return results, round(elapsed_ms, 3)
