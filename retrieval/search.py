"""Reusable semantic retrieval over the persisted FAISS index."""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path

from config.settings import settings
from retrieval.embeddings import Encoder, get_encoder
from retrieval.index import SearchResult, VectorStore, load_vector_store


class Retriever:
    """Embed questions and return ranked chunks with complete provenance."""

    def __init__(
        self,
        store: VectorStore | None = None,
        encoder: Encoder | None = None,
        project_root: Path | None = None,
    ) -> None:
        self.store = store or load_vector_store(project_root)
        self.encoder = encoder or get_encoder(self.store.model_name)
        if self.encoder.model_name != self.store.model_name:
            raise ValueError("Retriever encoder model does not match the FAISS index")

    def retrieve(
        self,
        question: str,
        top_k: int | None = None,
    ) -> list[SearchResult]:
        if not question.strip():
            raise ValueError("question must not be empty")
        effective_top_k = settings.retrieval_top_k if top_k is None else top_k
        if effective_top_k <= 0:
            raise ValueError("top_k must be greater than zero")
        query_embedding = self.encoder.encode([question])
        return self.store.search(query_embedding, effective_top_k)


@lru_cache(maxsize=4)
def get_retriever(project_root: Path | None = None) -> Retriever:
    """Reuse the loaded FAISS index and embedding model across questions."""
    return Retriever(project_root=project_root)


def retrieve(
    question: str,
    top_k: int | None = None,
    project_root: Path | None = None,
) -> list[SearchResult]:
    """Convenience function for generation and evaluation callers."""
    return get_retriever(project_root).retrieve(question, top_k)
