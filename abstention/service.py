"""Evidence-threshold decision and grounded answer orchestration."""

from __future__ import annotations

from typing import Callable, Protocol, TypedDict

from config.settings import settings
from generation.ollama_client import GenerationResult, generate_grounded_answer
from retrieval.index import SearchResult
from retrieval.search import get_retriever

ABSTENTION_MESSAGE = (
    "I couldn't find sufficiently relevant information in the available "
    "documentation to answer this question reliably."
)


class AnswerResponse(TypedDict):
    """Structured response returned by the support question service."""

    answer: str
    abstained: bool
    reason: str
    retrieved_sources: list[SearchResult]
    similarity_scores: list[float]
    threshold_used: float
    generation_status: str


Generator = Callable[[str, list[SearchResult]], GenerationResult]


class RetrievalProvider(Protocol):
    """Minimal retrieval interface needed by the answer service."""

    def retrieve(
        self, question: str, top_k: int | None = None
    ) -> list[SearchResult]: ...


def answer_question(
    question: str,
    *,
    retriever: RetrievalProvider | None = None,
    threshold: float | None = None,
    top_k: int | None = None,
    generator: Generator | None = None,
) -> AnswerResponse:
    """Retrieve evidence, abstaining below threshold before any LLM call."""
    effective_threshold = (
        settings.similarity_threshold if threshold is None else threshold
    )
    if not -1.0 <= effective_threshold <= 1.0:
        raise ValueError("similarity threshold must be between -1 and 1")
    active_retriever = retriever or get_retriever()
    sources = active_retriever.retrieve(question, top_k)
    scores = [source["similarity_score"] for source in sources]
    maximum_score = max(scores, default=float("-inf"))

    if maximum_score < effective_threshold:
        return {
            "answer": ABSTENTION_MESSAGE,
            "abstained": True,
            "reason": (
                "The highest retrieval similarity score is below the configured "
                "relevance threshold. Similarity is a relevance signal, not proof "
                "of evidence sufficiency."
            ),
            "retrieved_sources": sources,
            "similarity_scores": scores,
            "threshold_used": effective_threshold,
            "generation_status": "not_called",
        }

    active_generator = generator or generate_grounded_answer
    generation = active_generator(question, sources)
    if generation.status != "success":
        return {
            "answer": "Evidence was retrieved, but answer generation is currently unavailable.",
            "abstained": False,
            "reason": generation.error or "Answer generation did not succeed.",
            "retrieved_sources": sources,
            "similarity_scores": scores,
            "threshold_used": effective_threshold,
            "generation_status": generation.status,
        }
    return {
        "answer": generation.answer,
        "abstained": False,
        "reason": "Retrieved evidence met the relevance threshold and was sent for grounded generation.",
        "retrieved_sources": sources,
        "similarity_scores": scores,
        "threshold_used": effective_threshold,
        "generation_status": generation.status,
    }
