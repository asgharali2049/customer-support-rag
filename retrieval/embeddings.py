"""Sentence Transformer embeddings for chunks and user queries."""

from __future__ import annotations

import logging
from functools import lru_cache
from typing import Protocol, Sequence

import numpy as np
from numpy.typing import NDArray

from config.settings import settings

logger = logging.getLogger(__name__)
EmbeddingMatrix = NDArray[np.float32]


class Encoder(Protocol):
    """Interface used by the index and retriever."""

    model_name: str

    def encode(self, texts: Sequence[str]) -> EmbeddingMatrix: ...


class SentenceTransformerEncoder:
    """Lazily load and apply the configured normalized sentence model."""

    def __init__(self, model_name: str | None = None, model: object | None = None):
        self.model_name = model_name or settings.embedding_model
        self._model = model
        if self._model is None:
            from sentence_transformers import SentenceTransformer

            logger.info("Loading sentence embedding model %s", self.model_name)
            self._model = SentenceTransformer(self.model_name)

    def encode(self, texts: Sequence[str]) -> EmbeddingMatrix:
        if not texts:
            dimension = self.embedding_dimension
            return np.empty((0, dimension), dtype=np.float32)

        model = self._model
        if model is None:
            raise RuntimeError("Sentence Transformer model was not initialized")
        encoded = model.encode(  # type: ignore[attr-defined]
            list(texts),
            convert_to_numpy=True,
            normalize_embeddings=True,
            show_progress_bar=False,
        )
        embeddings = np.asarray(encoded, dtype=np.float32)
        if embeddings.ndim != 2 or embeddings.shape[0] != len(texts):
            raise ValueError("Encoder returned an unexpected embedding shape")
        if embeddings.shape[1] == 0 or not np.isfinite(embeddings).all():
            raise ValueError("Encoder returned invalid embedding values")

        norms = np.linalg.norm(embeddings, axis=1)
        if not np.allclose(norms, 1.0, atol=1e-4):
            raise ValueError("Encoder returned embeddings that are not normalized")
        return np.ascontiguousarray(embeddings, dtype=np.float32)

    @property
    def embedding_dimension(self) -> int:
        model = self._model
        if model is None:
            raise RuntimeError("Sentence Transformer model was not initialized")
        dimension = model.get_sentence_embedding_dimension()  # type: ignore[attr-defined]
        if not isinstance(dimension, int) or dimension <= 0:
            raise ValueError("Sentence Transformer returned an invalid dimension")
        return dimension


@lru_cache(maxsize=2)
def get_encoder(model_name: str | None = None) -> SentenceTransformerEncoder:
    """Reuse loaded encoder instances across retrieval calls."""
    return SentenceTransformerEncoder(model_name)
