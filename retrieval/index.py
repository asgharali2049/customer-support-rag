"""FAISS persistence and index construction for chunk embeddings."""

from __future__ import annotations

import hashlib
import json
import logging
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Sequence, TypedDict
from uuid import uuid4

import faiss
import numpy as np
from numpy.typing import NDArray

from config.settings import settings
from ingestion.chunker import ChunkRecord
from retrieval.embeddings import Encoder, get_encoder

logger = logging.getLogger(__name__)


class SearchResult(ChunkRecord):
    """A stored chunk with its cosine similarity score."""

    similarity_score: float


class IndexManifest(TypedDict):
    """Metadata used to verify that a persisted index matches its source."""

    embedding_model: str
    embedding_dimension: int
    vector_count: int
    chunks_sha256: str
    metadata_sha256: str


@dataclass
class VectorStore:
    """FAISS index and its chunk metadata in corresponding vector order."""

    index: faiss.Index
    chunks: list[ChunkRecord]
    model_name: str

    @property
    def embedding_dimension(self) -> int:
        return self.index.d

    def search(
        self,
        query_embedding: NDArray[np.float32],
        top_k: int = 5,
    ) -> list[SearchResult]:
        if top_k <= 0:
            raise ValueError("top_k must be greater than zero")
        query = np.asarray(query_embedding, dtype=np.float32)
        if query.ndim == 1:
            query = query.reshape(1, -1)
        if query.shape != (1, self.embedding_dimension):
            raise ValueError("Query embedding dimension does not match the index")
        if not np.isfinite(query).all():
            raise ValueError("Query embedding contains non-finite values")
        norm = float(np.linalg.norm(query[0]))
        if not np.isclose(norm, 1.0, atol=1e-4):
            raise ValueError("Query embedding must be normalized")

        scores, indexes = self.index.search(
            np.ascontiguousarray(query), min(top_k, len(self.chunks))
        )
        results: list[SearchResult] = []
        for score, index_position in zip(scores[0], indexes[0], strict=True):
            if index_position < 0:
                continue
            chunk = self.chunks[int(index_position)]
            results.append({**chunk, "similarity_score": float(score)})
        return results


def _chunks_hash(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for block in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _read_chunks(path: Path) -> list[ChunkRecord]:
    records: list[ChunkRecord] = []
    with path.open("r", encoding="utf-8") as chunks_file:
        for line_number, line in enumerate(chunks_file, start=1):
            if not line.strip():
                continue
            try:
                chunk = json.loads(line)
            except json.JSONDecodeError as error:
                raise ValueError(f"Invalid chunk JSON at line {line_number}") from error
            required = {
                "chunk_id",
                "document_id",
                "source_filename",
                "relative_path",
                "page_number",
                "document_group",
                "chunk_text",
                "chunk_index",
            }
            if not isinstance(chunk, dict) or not required.issubset(chunk):
                raise ValueError(f"Incomplete chunk record at line {line_number}")
            if not all(isinstance(chunk[key], str) for key in (
                "chunk_id",
                "document_id",
                "source_filename",
                "relative_path",
                "chunk_text",
            )):
                raise ValueError(f"Invalid string metadata at line {line_number}")
            if chunk["document_group"] not in ("product_document", "faq"):
                raise ValueError(f"Invalid document group at line {line_number}")
            if not isinstance(chunk["page_number"], int) or chunk["page_number"] < 1:
                raise ValueError(f"Invalid page number at line {line_number}")
            if not isinstance(chunk["chunk_index"], int) or chunk["chunk_index"] < 0:
                raise ValueError(f"Invalid chunk index at line {line_number}")
            records.append(chunk)

    if not records:
        raise ValueError(f"No chunks found in {path}")
    chunk_ids = [record["chunk_id"] for record in records]
    if len(set(chunk_ids)) != len(chunk_ids):
        raise ValueError(f"Duplicate chunk IDs found in {path}")
    return records


def _paths(project_root: Path) -> tuple[Path, Path, Path]:
    index_dir = project_root / "artifacts" / "faiss"
    return (
        project_root / "data" / "processed" / "chunks.jsonl",
        index_dir / "index.faiss",
        index_dir / "manifest.json",
    )


def load_vector_store(
    project_root: Path | None = None,
    model_name: str | None = None,
) -> VectorStore:
    """Load a persisted index only if its source and manifest are valid."""
    root = (project_root or settings.project_root).resolve()
    chunks_path, index_path, manifest_path = _paths(root)
    metadata_path = index_path.with_name("chunks.jsonl")
    expected_model = model_name or settings.embedding_model

    for path in (chunks_path, index_path, manifest_path, metadata_path):
        if not path.is_file():
            raise FileNotFoundError(f"Required index file not found: {path}")

    with manifest_path.open("r", encoding="utf-8") as manifest_file:
        manifest: IndexManifest = json.load(manifest_file)
    if manifest.get("embedding_model") != expected_model:
        raise ValueError("Persisted index uses a different embedding model")
    if manifest.get("chunks_sha256") != _chunks_hash(chunks_path):
        raise ValueError("Persisted index is stale: chunks.jsonl has changed")

    with metadata_path.open("r", encoding="utf-8") as metadata_file:
        chunks = [json.loads(line) for line in metadata_file if line.strip()]
    if manifest.get("metadata_sha256") != _chunks_hash(metadata_path):
        raise ValueError("Persisted chunk metadata is corrupt or incomplete")
    index = faiss.read_index(str(index_path))
    if index.ntotal != len(chunks) or index.ntotal != manifest.get("vector_count"):
        raise ValueError("Persisted FAISS index and chunk metadata do not align")
    if index.d != manifest.get("embedding_dimension"):
        raise ValueError("Persisted FAISS index dimension does not match manifest")
    if not chunks or len({chunk["chunk_id"] for chunk in chunks}) != len(chunks):
        raise ValueError("Persisted chunk metadata is empty or contains duplicate IDs")
    return VectorStore(index=index, chunks=chunks, model_name=expected_model)


def _write_jsonl_atomic(path: Path, records: Sequence[ChunkRecord]) -> None:
    temporary_path = path.with_name(f".{path.name}.{uuid4().hex}.tmp")
    try:
        with temporary_path.open("w", encoding="utf-8", newline="\n") as output:
            for record in records:
                output.write(json.dumps(record, ensure_ascii=False) + "\n")
        os.replace(temporary_path, path)
    finally:
        temporary_path.unlink(missing_ok=True)


def save_vector_store(
    store: VectorStore,
    project_root: Path,
    chunks_hash: str,
) -> None:
    """Persist index, aligned metadata, and a source-verification manifest."""
    index_dir = project_root / "artifacts" / "faiss"
    index_dir.mkdir(parents=True, exist_ok=True)
    index_path = index_dir / "index.faiss"
    metadata_path = index_dir / "chunks.jsonl"
    manifest_path = index_dir / "manifest.json"

    temporary_index = index_dir / f".index.{uuid4().hex}.tmp"
    try:
        faiss.write_index(store.index, str(temporary_index))
        os.replace(temporary_index, index_path)
    finally:
        temporary_index.unlink(missing_ok=True)

    _write_jsonl_atomic(metadata_path, store.chunks)
    manifest: IndexManifest = {
        "embedding_model": store.model_name,
        "embedding_dimension": store.embedding_dimension,
        "vector_count": len(store.chunks),
        "chunks_sha256": chunks_hash,
        "metadata_sha256": _chunks_hash(metadata_path),
    }
    temporary_manifest = index_dir / f".manifest.{uuid4().hex}.tmp"
    try:
        temporary_manifest.write_text(
            json.dumps(manifest, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )
        os.replace(temporary_manifest, manifest_path)
    finally:
        temporary_manifest.unlink(missing_ok=True)


def build_or_load_index(
    project_root: Path | None = None,
    *,
    force_rebuild: bool = False,
    encoder: Encoder | None = None,
) -> VectorStore:
    """Reuse a valid index or create one from the current chunk JSONL."""
    root = (project_root or settings.project_root).resolve()
    chunks_path, _, _ = _paths(root)
    if not chunks_path.is_file():
        raise FileNotFoundError(f"Chunk file not found: {chunks_path}")
    source_hash = _chunks_hash(chunks_path)
    model_name = encoder.model_name if encoder else settings.embedding_model

    if not force_rebuild:
        try:
            store = load_vector_store(root, model_name)
            if store.chunks and source_hash == _chunks_hash(chunks_path):
                logger.info("Loaded persisted FAISS index with %d vectors", store.index.ntotal)
                return store
        except (OSError, ValueError, RuntimeError, json.JSONDecodeError) as error:
            logger.warning("Persisted index is not reusable: %s", error)

    chunks = _read_chunks(chunks_path)
    active_encoder = encoder or get_encoder(model_name)
    embeddings = active_encoder.encode([chunk["chunk_text"] for chunk in chunks])
    if embeddings.shape[0] != len(chunks):
        raise ValueError("Embedding count does not match chunk count")
    if not np.isfinite(embeddings).all():
        raise ValueError("Embeddings contain non-finite values")
    norms = np.linalg.norm(embeddings, axis=1)
    if not np.allclose(norms, 1.0, atol=1e-4):
        raise ValueError("Embeddings must be normalized before FAISS indexing")

    index = faiss.IndexFlatIP(int(embeddings.shape[1]))
    index.add(np.ascontiguousarray(embeddings, dtype=np.float32))
    store = VectorStore(index=index, chunks=chunks, model_name=model_name)
    save_vector_store(store, root, source_hash)
    logger.info("Built and saved FAISS IndexFlatIP with %d vectors", index.ntotal)
    return store


def main() -> None:
    """Build the index, reusing it when its manifest still matches."""
    logging.basicConfig(
        level=settings.log_level,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )
    build_or_load_index()


if __name__ == "__main__":
    main()
