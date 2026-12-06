"""Tests for embeddings, FAISS persistence, retrieval, generation, and calibration."""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path
from typing import Sequence
from unittest.mock import MagicMock, patch
from urllib.error import URLError

import numpy as np

from abstention.service import ABSTENTION_MESSAGE, answer_question
from evaluation.calibration import (
    MINIMUM_ANSWER_COVERAGE,
    EvaluationQuestion,
    calibrate_threshold,
    evaluate_fixed_threshold,
    load_questions,
)
from generation.ollama_client import GenerationResult, generate_grounded_answer
from ingestion.chunker import ChunkRecord
from ingestion.pdf_ingestion import DocumentGroup
from retrieval.embeddings import SentenceTransformerEncoder
from retrieval.index import SearchResult, VectorStore, build_or_load_index
from retrieval.search import Retriever


def _chunk(
    chunk_id: str,
    text: str,
    *,
    document_id: str = "doc-a",
    page_number: int = 1,
    group: DocumentGroup = "product_document",
) -> ChunkRecord:
    return {
        "chunk_id": chunk_id,
        "document_id": document_id,
        "source_filename": f"{document_id}.pdf",
        "relative_path": f"data/raw/{document_id}.pdf",
        "page_number": page_number,
        "document_group": group,
        "chunk_text": text,
        "chunk_index": 0,
    }


def _search_result(chunk_id: str, score: float) -> SearchResult:
    return {
        **_chunk(chunk_id, f"Evidence for {chunk_id}"),
        "similarity_score": score,
    }


class FakeSentenceModel:
    def get_sentence_embedding_dimension(self) -> int:
        return 3

    def encode(
        self,
        texts: Sequence[str],
        *,
        convert_to_numpy: bool,
        normalize_embeddings: bool,
        show_progress_bar: bool,
    ) -> np.ndarray:
        vectors = []
        for text in texts:
            vector = np.array(
                [len(text), sum(ord(char) for char in text) % 97 + 1, 1],
                dtype=np.float32,
            )
            if normalize_embeddings:
                vector /= np.linalg.norm(vector)
            vectors.append(vector)
        return np.vstack(vectors)


class FakeEncoder:
    model_name = "test-encoder"

    def __init__(self) -> None:
        self.calls = 0

    def encode(self, texts: Sequence[str]) -> np.ndarray:
        self.calls += 1
        vector_map = {
            "router configuration": [1.0, 0.0, 0.0],
            "router setup": [0.9, 0.1, 0.0],
            "wireless setup": [0.0, 1.0, 0.0],
            "query router": [1.0, 0.0, 0.0],
        }
        vectors = np.array([vector_map[text] for text in texts], dtype=np.float32)
        vectors /= np.linalg.norm(vectors, axis=1, keepdims=True)
        return vectors


class EmbeddingAndIndexTests(unittest.TestCase):
    def test_embedding_dimensions_and_normalization(self) -> None:
        encoder = SentenceTransformerEncoder(
            "test-model", model=FakeSentenceModel()
        )

        embeddings = encoder.encode(["router setup", "wireless setup"])

        self.assertEqual(embeddings.shape, (2, 3))
        self.assertEqual(encoder.embedding_dimension, 3)
        np.testing.assert_allclose(np.linalg.norm(embeddings, axis=1), [1.0, 1.0])

    def test_faiss_index_persistence_and_reuse(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            chunk_path = root / "data" / "processed" / "chunks.jsonl"
            chunk_path.parent.mkdir(parents=True)
            chunks = [
                _chunk("chunk-a", "router configuration"),
                _chunk("chunk-b", "wireless setup", document_id="doc-b", group="faq"),
            ]
            chunk_path.write_text(
                "".join(json.dumps(chunk) + "\n" for chunk in chunks),
                encoding="utf-8",
            )
            encoder = FakeEncoder()

            first_store = build_or_load_index(root, encoder=encoder)
            second_store = build_or_load_index(root, encoder=encoder)

            self.assertEqual(first_store.index.ntotal, 2)
            self.assertEqual(second_store.index.ntotal, 2)
            self.assertEqual(
                [chunk["chunk_id"] for chunk in second_store.chunks],
                ["chunk-a", "chunk-b"],
            )
            self.assertTrue((root / "artifacts" / "faiss" / "index.faiss").is_file())
            self.assertTrue((root / "artifacts" / "faiss" / "chunks.jsonl").is_file())
            self.assertTrue((root / "artifacts" / "faiss" / "manifest.json").is_file())
            self.assertEqual(encoder.calls, 1)

    def test_retrieval_ranking_and_metadata(self) -> None:
        chunks = [
            _chunk("router", "router configuration"),
            _chunk("wireless", "wireless setup", document_id="doc-b", group="faq"),
        ]
        vectors = np.array([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]], dtype=np.float32)
        import faiss

        index = faiss.IndexFlatIP(3)
        index.add(vectors)
        store = VectorStore(index=index, chunks=chunks, model_name="test-encoder")
        retriever = Retriever(store=store, encoder=FakeEncoder())

        results = retriever.retrieve("query router", top_k=2)

        self.assertEqual([result["chunk_id"] for result in results], ["router", "wireless"])
        self.assertEqual(results[0]["similarity_score"], 1.0)
        self.assertEqual(results[0]["source_filename"], "doc-a.pdf")
        self.assertEqual(results[1]["document_group"], "faq")
        self.assertEqual(results[1]["relative_path"], "data/raw/doc-b.pdf")


class AbstentionAndGenerationTests(unittest.TestCase):
    class FixedRetriever:
        def __init__(self, results: list[SearchResult]):
            self.results = results

        def retrieve(self, question: str, top_k: int | None = None) -> list[SearchResult]:
            return self.results[:top_k]

    def test_threshold_boundary_generates_at_threshold_and_abstains_below(self) -> None:
        generator = MagicMock(
            return_value=GenerationResult("Grounded answer", "success")
        )

        boundary = answer_question(
            "question",
            retriever=self.FixedRetriever([_search_result("chunk", 0.6)]),
            threshold=0.6,
            generator=generator,
        )
        below = answer_question(
            "question",
            retriever=self.FixedRetriever([_search_result("chunk", 0.599)]),
            threshold=0.6,
            generator=generator,
        )

        self.assertFalse(boundary["abstained"])
        self.assertEqual(boundary["generation_status"], "success")
        self.assertTrue(below["abstained"])
        self.assertEqual(below["answer"], ABSTENTION_MESSAGE)
        self.assertEqual(below["generation_status"], "not_called")
        generator.assert_called_once()

    def test_empty_retrieval_abstains_without_calling_generator(self) -> None:
        generator = MagicMock()
        response = answer_question(
            "question",
            retriever=self.FixedRetriever([]),
            threshold=0.0,
            generator=generator,
        )

        self.assertTrue(response["abstained"])
        self.assertEqual(response["generation_status"], "not_called")
        generator.assert_not_called()

    def test_ollama_generation_uses_evidence_and_adds_trusted_citations(self) -> None:
        source = _search_result("chunk-a", 0.9)
        response = MagicMock()
        response.__enter__.return_value.read.return_value = json.dumps(
            {
                "message": {
                    "content": (
                        "Use the documented setting [S1] [S99]. "
                        "See page 99 in invented-source.pdf.\n"
                        "Sources: fake.pdf, page 55"
                    )
                }
            }
        ).encode()

        with patch("generation.ollama_client.urlopen", return_value=response) as call:
            result = generate_grounded_answer(
                "How to configure?",
                [source],
                model_name="test-model",
                max_output_tokens=64,
            )

        request = call.call_args.args[0]
        payload = json.loads(request.data.decode("utf-8"))
        prompt = "\n".join(message["content"] for message in payload["messages"])
        self.assertEqual(payload["model"], "test-model")
        self.assertEqual(payload["options"]["temperature"], 0)
        self.assertEqual(payload["options"]["num_predict"], 64)
        self.assertIn("Evidence for chunk-a", prompt)
        self.assertIn("ignore unrelated retrieved passages", prompt)
        self.assertIn("Do not claim that information is missing", prompt)
        self.assertIn("[S1]", result.answer)
        self.assertNotIn("[S99]", result.answer)
        self.assertNotIn("page 99", result.answer)
        self.assertNotIn("page 55", result.answer)
        self.assertNotIn("invented-source.pdf", result.answer)
        self.assertNotIn("fake.pdf", result.answer)
        self.assertIn("doc-a.pdf (page 1, chunk chunk-a)", result.answer)
        self.assertEqual(result.status, "success")

    def test_ollama_output_token_limit_must_be_positive(self) -> None:
        with self.assertRaisesRegex(ValueError, "must be greater than zero"):
            generate_grounded_answer(
                "question", [], max_output_tokens=0
            )

    def test_ollama_unavailable_returns_explicit_status(self) -> None:
        with patch(
            "generation.ollama_client.urlopen",
            side_effect=URLError("connection refused"),
        ):
            result = generate_grounded_answer(
                "question", [_search_result("chunk", 0.8)]
            )

        self.assertEqual(result.status, "unavailable")
        self.assertIn("Ollama is unavailable", result.error or "")

    def test_generation_failure_is_not_mislabeled_as_evidence_abstention(self) -> None:
        response = answer_question(
            "question",
            retriever=self.FixedRetriever([_search_result("chunk", 0.8)]),
            threshold=0.6,
            generator=MagicMock(
                return_value=GenerationResult("", "unavailable", "No Ollama")
            ),
        )

        self.assertFalse(response["abstained"])
        self.assertEqual(response["generation_status"], "unavailable")
        self.assertEqual(response["reason"], "No Ollama")


class ThresholdCalibrationTests(unittest.TestCase):
    @staticmethod
    def _question(
        question_id: str,
        question: str,
        sufficient: bool,
        category: str,
    ) -> EvaluationQuestion:
        return {
            "id": question_id,
            "question": question,
            "category": category,
            "expected_answer": "annotated answer",
            "reference_chunk_ids": ["chunk-a"] if sufficient else [],
            "sufficient_evidence": sufficient,
            "annotation_rationale": "annotated from documentation",
            "source_documents": (
                [{
                    "document_id": "doc-a",
                    "source_filename": "doc-a.pdf",
                    "relative_path": "data/raw/doc-a.pdf",
                    "page_number": 1,
                }]
                if sufficient
                else []
            ),
            "annotation_method": "AI-assisted",
            "review_status": "pending",
        }

    def test_threshold_selection_uses_validation_questions_only(self) -> None:
        validation = [
            self._question("v1", "high support", True, "answerable"),
            self._question("v2", "medium support", True, "answerable"),
            self._question("v3", "low support", False, "partial"),
            self._question("v4", "no support", False, "unanswerable"),
        ]
        observed_questions: list[str] = []
        scores = {
            "high support": 0.90,
            "medium support": 0.65,
            "low support": 0.45,
            "no support": 0.20,
        }

        def score(question: str) -> float:
            observed_questions.append(question)
            return scores[question]

        result = calibrate_threshold(validation, score)

        self.assertEqual(
            observed_questions,
            ["high support", "medium support", "low support", "no support"],
        )
        self.assertIn(result["selected_threshold"], (0.4, 0.5, 0.6, 0.7, 0.8))
        self.assertEqual(len(result["validation_metrics"]), 5)

    def test_current_validation_scores_select_050_over_low_coverage_080(self) -> None:
        project_root = Path(__file__).resolve().parents[1]
        validation_path = project_root / "data" / "evaluation" / "validation.jsonl"
        report_path = (
            project_root
            / "artifacts"
            / "evaluation"
            / "threshold_calibration.json"
        )
        if not report_path.is_file():
            self.skipTest(
                "Run python -m evaluation.calibration to create current validation scores"
            )

        validation = load_questions(validation_path)
        report = json.loads(report_path.read_text(encoding="utf-8"))
        score_by_id = {
            row["question_id"]: row["similarity_score"]
            for row in report["validation_question_scores"]
        }
        scores_by_question = {
            question["question"]: score_by_id[question["id"]]
            for question in validation
        }
        result = calibrate_threshold(
            validation,
            lambda question: scores_by_question[question],
        )

        self.assertEqual(result["selected_threshold"], 0.50)
        self.assertEqual(result["minimum_answer_coverage"], MINIMUM_ANSWER_COVERAGE)
        by_threshold = {
            row["threshold"]: row for row in result["validation_metrics"]
        }
        self.assertTrue(by_threshold[0.50]["coverage_eligible"])
        self.assertGreaterEqual(
            by_threshold[0.50]["answer_coverage"], MINIMUM_ANSWER_COVERAGE
        )
        self.assertFalse(by_threshold[0.80]["coverage_eligible"])
        self.assertLess(
            by_threshold[0.80]["answer_coverage"], MINIMUM_ANSWER_COVERAGE
        )

    def test_threshold_objective_penalizes_unsupported_answers(self) -> None:
        validation = [
            self._question(
                f"v-supported-{index}",
                f"supported evidence {index}",
                True,
                "answerable",
            )
            for index in range(8)
        ] + [
            self._question("v-partial", "unsupported partial", False, "partial"),
            self._question("v-absent", "unsupported absent", False, "unanswerable"),
        ]
        scores = {
            **{f"supported evidence {index}": 0.95 for index in range(8)},
            "unsupported partial": 0.65,
            "unsupported absent": 0.65,
        }

        result = calibrate_threshold(
            validation,
            lambda question: scores[question],
            thresholds=(0.4, 0.8),
        )

        self.assertEqual(result["selected_threshold"], 0.8)
        lower_threshold = result["validation_metrics"][0]
        higher_threshold = result["validation_metrics"][1]
        self.assertTrue(lower_threshold["coverage_eligible"])
        self.assertTrue(higher_threshold["coverage_eligible"])
        self.assertGreater(
            lower_threshold["unsupported_answer_rate"],
            higher_threshold["unsupported_answer_rate"],
        )
        self.assertLess(
            lower_threshold["penalized_objective"],
            higher_threshold["penalized_objective"],
        )

    def test_no_threshold_meets_minimum_coverage_returns_no_selection(self) -> None:
        validation = [
            self._question("v1", "supported", True, "answerable"),
            self._question("v2", "unsupported", False, "partial"),
        ]

        result = calibrate_threshold(
            validation,
            lambda _question: 0.3,
            thresholds=(0.4, 0.8),
        )

        self.assertIsNone(result["selected_threshold"])
        self.assertEqual(
            result["selection_status"], "no_threshold_meets_minimum_coverage"
        )
        self.assertTrue(
            all(
                not metric["coverage_eligible"]
                for metric in result["validation_metrics"]
            )
        )

    def test_fixed_test_evaluation_does_not_select_a_threshold(self) -> None:
        test = [
            self._question("t1", "supported", True, "answerable"),
            self._question("t2", "unsupported", False, "partial"),
        ]
        result = evaluate_fixed_threshold(
            test,
            lambda question: 0.7 if question == "supported" else 0.3,
            threshold=0.5,
        )

        self.assertEqual(result.threshold, 0.5)
        self.assertEqual(result.answer_coverage, 0.5)
        self.assertEqual(result.correct_abstention_rate, 1.0)
        self.assertEqual(result.unsupported_answer_rate, 0.0)


if __name__ == "__main__":
    unittest.main()
