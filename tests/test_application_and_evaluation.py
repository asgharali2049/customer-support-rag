"""Tests for application-independent status and evaluation helpers."""

from __future__ import annotations

import json
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path
from typing import Sequence
from unittest.mock import MagicMock, patch

from config.settings import Settings
from evaluation.calibration import EvaluationQuestion, load_questions
from evaluation.experiments import run_experiments
from evaluation.metrics import calculate_metrics
from generation.ollama_client import GenerationResult
from retrieval.index import SearchResult
from services.app_logic import (
    get_system_status,
    load_experiment_report,
    resolve_source_file,
)


def _question(
    question_id: str,
    question: str,
    sufficient_evidence: bool,
    category: str,
) -> EvaluationQuestion:
    return {
        "id": question_id,
        "question": question,
        "category": category,
        "expected_answer": "human annotated expected answer",
        "reference_chunk_ids": ["chunk-a"] if sufficient_evidence else [],
        "sufficient_evidence": sufficient_evidence,
        "annotation_rationale": "human-verified rationale",
        "source_documents": (
            [{
                "document_id": "doc-a",
                "source_filename": "manual.pdf",
                "relative_path": "data/raw/manual.pdf",
                "page_number": 3,
            }]
            if sufficient_evidence
            else []
        ),
        "annotation_method": "AI-assisted",
        "review_status": "pending",
    }


def _source(question: str, score: float) -> SearchResult:
    return {
        "chunk_id": f"chunk-{question}",
        "document_id": "doc-a",
        "source_filename": "manual.pdf",
        "relative_path": "data/raw/manual.pdf",
        "page_number": 3,
        "document_group": "product_document",
        "chunk_text": "Documented source passage.",
        "chunk_index": 0,
        "similarity_score": score,
    }


class EvaluationMetricTests(unittest.TestCase):
    def test_metrics_use_documented_denominators_and_human_accuracy(self) -> None:
        rows = [
            {
                "predicted_abstention": False,
                "generation_status": "success",
                "sufficient_evidence": True,
                "answer_correct": True,
            },
            {
                "predicted_abstention": False,
                "generation_status": "success",
                "sufficient_evidence": True,
                "answer_correct": False,
            },
            {
                "predicted_abstention": True,
                "generation_status": "not_called",
                "sufficient_evidence": False,
            },
            {
                "predicted_abstention": False,
                "generation_status": "success",
                "sufficient_evidence": False,
            },
        ]

        metrics = calculate_metrics(rows)

        self.assertEqual(metrics["answer_accuracy"], {
            "value": 0.5,
            "numerator": 1,
            "denominator": 2,
        })
        self.assertEqual(metrics["answer_coverage"]["value"], 0.75)
        self.assertEqual(metrics["correct_abstention_rate"]["value"], 0.5)
        self.assertEqual(metrics["unsupported_answer_rate"]["value"], 1 / 3)

    def test_metrics_return_null_for_undefined_denominators(self) -> None:
        metrics = calculate_metrics([])
        self.assertIsNone(metrics["answer_accuracy"]["value"])
        self.assertIsNone(metrics["answer_coverage"]["value"])
        self.assertIsNone(metrics["correct_abstention_rate"]["value"])
        self.assertIsNone(metrics["unsupported_answer_rate"]["value"])

    def test_experiments_share_test_retrieval_and_keep_splits_independent(self) -> None:
        validation = [
            *[
                _question(
                    f"v-answer-{index}",
                    f"validation answer {index}",
                    True,
                    "answerable",
                )
                for index in range(8)
            ],
            _question("v-partial", "validation partial", False, "partial"),
            _question("v-unknown", "validation unknown", False, "unanswerable"),
        ]
        test = [
            _question("t-answer", "test answer", True, "answerable"),
            _question("t-unknown", "test unknown", False, "unanswerable"),
        ]
        retrieval_calls: list[tuple[str, int]] = []

        def retrieve(question: str, top_k: int) -> list[SearchResult]:
            retrieval_calls.append((question, top_k))
            score = 0.9 if "answer" in question else 0.2
            return [_source(question, score)]

        generate = MagicMock(
            return_value=GenerationResult("Grounded test response", "success")
        )
        result = run_experiments(
            validation,
            test,
            retrieve,
            generate,
            fixed_threshold=0.6,
            top_k=5,
            thresholds=(0.4, 0.8),
        )

        test_question_calls = [
            question for question, _ in retrieval_calls if question.startswith("test ")
        ]
        self.assertEqual(test_question_calls, ["test answer", "test unknown"])
        self.assertEqual(len(result["records"]), 6)
        self.assertEqual(result["status"], "provisional_ai_assisted")
        self.assertEqual(result["annotation_review_status"], "pending")
        self.assertEqual(generate.call_count, len(test))
        self.assertTrue(
            all(
                row["annotation_review_status"] == "pending"
                for row in result["records"]
            )
        )
        self.assertEqual(result["threshold_selection"]["selected_threshold"], 0.8)
        self.assertTrue(
            all(row["answer_correct"] is None for row in result["records"])
        )
        self.assertEqual(
            [
                row["predicted_abstention"]
                for row in result["records"]
                if row["question_id"] == "t-unknown"
            ],
            [False, True, True],
        )
        with self.assertRaisesRegex(ValueError, "disjoint"):
            run_experiments(
                validation,
                [validation[0]],
                retrieve,
                generate,
                fixed_threshold=0.6,
                top_k=5,
            )

    def test_answer_judgment_is_not_applied_to_insufficient_question(self) -> None:
        validation = [
            _question("v-answer", "validation answer", True, "answerable"),
            _question("v-partial", "validation partial", False, "partial"),
        ]
        test = [_question("t-unknown", "test unknown", False, "unanswerable")]
        result = run_experiments(
            validation,
            test,
            lambda question, top_k: [_source(question, 0.9)],
            lambda question, sources: GenerationResult("Unsupported", "success"),
            fixed_threshold=0.6,
            top_k=5,
            thresholds=(0.4, 0.8),
            answer_judgments={
                ("baseline", "t-unknown"): True,
                ("fixed_threshold", "t-unknown"): True,
            },
        )
        self.assertTrue(all(row["answer_correct"] is None for row in result["records"]))


class ApplicationStatusTests(unittest.TestCase):
    def test_load_questions_requires_ai_review_metadata(self) -> None:
        record = _question("q1", "Question?", True, "answerable")
        with tempfile.TemporaryDirectory() as temporary_directory:
            path = Path(temporary_directory) / "questions.jsonl"
            path.write_text(json.dumps(record) + "\n", encoding="utf-8")
            loaded = load_questions(path)
            self.assertEqual(loaded[0]["annotation_method"], "AI-assisted")
            self.assertEqual(loaded[0]["review_status"], "pending")

            record["review_status"] = "machine_verified"
            path.write_text(json.dumps(record) + "\n", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "review_status"):
                load_questions(path)

    def test_system_status_handles_missing_index_and_available_ollama(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_directory:
            custom_settings = replace(
                Settings(project_root=Path(temporary_directory)),
                ollama_model="local-model",
            )
            response = MagicMock()
            response.__enter__.return_value.read.return_value = json.dumps(
                {"models": [{"name": "local-model"}]}
            ).encode()
            with (
                patch("services.app_logic.load_vector_store", side_effect=FileNotFoundError("missing")),
                patch("services.app_logic.urlopen", return_value=response),
            ):
                status = get_system_status(custom_settings)

        self.assertIsNone(status["indexed_chunks"])
        self.assertIn("missing", status["index_status"])
        self.assertTrue(status["ollama_available"])
        self.assertTrue(status["ollama_model_available"])

    def test_source_file_resolution_rejects_path_traversal(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            source = root / "data" / "manual.pdf"
            source.parent.mkdir()
            source.write_bytes(b"%PDF")
            self.assertEqual(resolve_source_file(root, "data/manual.pdf"), source)
            self.assertIsNone(resolve_source_file(root, "../outside.pdf"))

    def test_pending_or_unannotated_reports_are_not_displayable(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_directory:
            path = Path(temporary_directory) / "report.json"
            path.write_text(json.dumps({"status": "pending"}), encoding="utf-8")
            self.assertIsNone(load_experiment_report(path))
            path.write_text(
                json.dumps(
                    {
                        "status": "complete",
                        "test_question_ids": [],
                        "test_metrics": {},
                    }
                ),
                encoding="utf-8",
            )
            self.assertIsNone(load_experiment_report(path))

            path.write_text(
                json.dumps(
                    {
                        "status": "provisional_ai_assisted",
                        "test_question_ids": ["t1"],
                        "test_metrics": {},
                        "annotation_review_status": "pending",
                    }
                ),
                encoding="utf-8",
            )
            self.assertIsNotNone(load_experiment_report(path))

    def test_settings_validate_chunk_topk_and_similarity_values(self) -> None:
        with self.assertRaisesRegex(ValueError, "CHUNK_OVERLAP"):
            Settings(chunk_size=100, chunk_overlap=100)
        with self.assertRaisesRegex(ValueError, "RETRIEVAL_TOP_K"):
            Settings(retrieval_top_k=0)
        with self.assertRaisesRegex(ValueError, "SIMILARITY_THRESHOLD"):
            Settings(similarity_threshold=1.1)


if __name__ == "__main__":
    unittest.main()
