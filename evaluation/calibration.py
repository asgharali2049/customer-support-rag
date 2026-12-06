"""Validation-only calibration of retrieval similarity thresholds."""

from __future__ import annotations

import json
import logging
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Sequence, TypedDict

from config.settings import settings

logger = logging.getLogger(__name__)
DEFAULT_THRESHOLDS = (0.40, 0.50, 0.60, 0.70, 0.80)
MINIMUM_ANSWER_COVERAGE = 0.70


class EvaluationQuestion(TypedDict):
    id: str
    question: str
    category: str
    expected_answer: str
    reference_chunk_ids: list[str]
    sufficient_evidence: bool
    annotation_rationale: str
    source_documents: list[dict[str, object]]
    annotation_method: str
    review_status: str


class ThresholdMetrics(TypedDict):
    threshold: float
    answer_coverage: float
    coverage_eligible: bool
    correct_abstention_rate: float
    unsupported_answer_rate: float
    balanced_accuracy: float
    penalized_objective: float
    answered_questions: int
    abstained_questions: int
    insufficient_evidence_questions: int
    unanswered_sufficient_evidence_questions: int


class CalibrationResult(TypedDict):
    selected_threshold: float | None
    minimum_answer_coverage: float
    selection_metric: str
    selection_status: str
    validation_metrics: list[ThresholdMetrics]


ScoreFunction = Callable[[str], float]


@dataclass(frozen=True)
class EvaluationOutcome:
    """Final metrics for a fixed, already selected threshold."""

    threshold: float
    answer_coverage: float
    correct_abstention_rate: float
    unsupported_answer_rate: float
    answered_questions: int
    abstained_questions: int
    insufficient_evidence_questions: int
    unanswered_sufficient_evidence_questions: int


def load_questions(path: Path) -> list[EvaluationQuestion]:
    """Read evaluation records from JSONL and validate required annotations."""
    questions: list[EvaluationQuestion] = []
    seen_ids: set[str] = set()
    with path.open("r", encoding="utf-8") as input_file:
        for line_number, line in enumerate(input_file, start=1):
            if not line.strip():
                continue
            try:
                record = json.loads(line)
            except json.JSONDecodeError as error:
                raise ValueError(f"Invalid JSON at {path}:{line_number}") from error
            if not isinstance(record, dict):
                raise ValueError(f"Expected a JSON object at {path}:{line_number}")

            required = {
                "id",
                "question",
                "category",
                "expected_answer",
                "reference_chunk_ids",
                "sufficient_evidence",
                "annotation_rationale",
                "source_documents",
                "annotation_method",
                "review_status",
            }
            if not required.issubset(record):
                raise ValueError(f"Missing schema fields at {path}:{line_number}")
            if record["category"] not in ("answerable", "unanswerable", "partial"):
                raise ValueError(f"Invalid category at {path}:{line_number}")
            if not isinstance(record["sufficient_evidence"], bool):
                raise ValueError(
                    f"Invalid sufficient_evidence at {path}:{line_number}"
                )
            if record["category"] == "answerable" and not record["sufficient_evidence"]:
                raise ValueError("Answerable records must have sufficient evidence")
            if record["category"] != "answerable" and record["sufficient_evidence"]:
                raise ValueError(
                    "Unanswerable and partial records cannot have sufficient evidence"
                )
            if not isinstance(record["id"], str) or not record["id"]:
                raise ValueError(f"Invalid question ID at {path}:{line_number}")
            if record["id"] in seen_ids:
                raise ValueError(f"Duplicate question ID {record['id']!r}")
            if not isinstance(record["question"], str) or not record["question"].strip():
                raise ValueError(f"Invalid question text at {path}:{line_number}")
            if not isinstance(record["expected_answer"], str) or not record["expected_answer"]:
                raise ValueError(f"Invalid expected_answer at {path}:{line_number}")
            if not isinstance(record["annotation_rationale"], str) or not record[
                "annotation_rationale"
            ]:
                raise ValueError(
                    f"Invalid annotation_rationale at {path}:{line_number}"
                )
            if record["annotation_method"] != "AI-assisted":
                raise ValueError(
                    f"Unexpected annotation_method at {path}:{line_number}"
                )
            if record["review_status"] not in ("pending", "verified"):
                raise ValueError(f"Invalid review_status at {path}:{line_number}")
            if not isinstance(record["source_documents"], list):
                raise ValueError(f"Invalid source_documents at {path}:{line_number}")
            for source in record["source_documents"]:
                if (
                    not isinstance(source, dict)
                    or not isinstance(source.get("document_id"), str)
                    or not isinstance(source.get("source_filename"), str)
                    or not isinstance(source.get("relative_path"), str)
                    or not isinstance(source.get("page_number"), int)
                    or source["page_number"] < 1
                ):
                    raise ValueError(
                        f"Invalid source document metadata at {path}:{line_number}"
                    )
            if set(record) != required:
                raise ValueError(
                    f"Unexpected or missing fields at {path}:{line_number}"
                )
            if not isinstance(record["reference_chunk_ids"], list) or not all(
                isinstance(chunk_id, str) and chunk_id
                for chunk_id in record["reference_chunk_ids"]
            ):
                raise ValueError(
                    f"Invalid reference_chunk_ids at {path}:{line_number}"
                )
            if record["category"] == "answerable" and not record["reference_chunk_ids"]:
                raise ValueError("Answerable records require reference chunk IDs")
            if record["category"] == "unanswerable" and record["reference_chunk_ids"]:
                raise ValueError("Unanswerable records cannot cite reference chunks")
            seen_ids.add(record["id"])
            questions.append(record)
    return questions


def _metrics_for_threshold(
    questions: Sequence[EvaluationQuestion],
    scores: Sequence[float],
    threshold: float,
) -> ThresholdMetrics:
    if len(questions) != len(scores):
        raise ValueError("Question count and similarity score count differ")
    if any(not math.isfinite(score) or not -1.0 <= score <= 1.0 for score in scores):
        raise ValueError("Similarity scores must be finite values between -1 and 1")
    sufficient_count = sum(question["sufficient_evidence"] for question in questions)
    insufficient_count = len(questions) - sufficient_count
    if sufficient_count == 0 or insufficient_count == 0:
        raise ValueError(
            "Threshold selection requires both sufficient- and insufficient-evidence "
            "validation questions"
        )

    answered = [score >= threshold for score in scores]
    answered_count = sum(answered)
    abstained_count = len(questions) - answered_count
    answered_sufficient = sum(
        answer and question["sufficient_evidence"]
        for question, answer in zip(questions, answered, strict=True)
    )
    correct_abstentions = sum(
        not answer and not question["sufficient_evidence"]
        for question, answer in zip(questions, answered, strict=True)
    )
    unsupported_answers = sum(
        answer and not question["sufficient_evidence"]
        for question, answer in zip(questions, answered, strict=True)
    )
    answer_coverage = answered_count / len(questions)
    sufficient_coverage = answered_sufficient / sufficient_count
    correct_abstention_rate = correct_abstentions / insufficient_count
    return {
        "threshold": threshold,
        "answer_coverage": answer_coverage,
        "coverage_eligible": answer_coverage >= MINIMUM_ANSWER_COVERAGE,
        "correct_abstention_rate": correct_abstention_rate,
        "unsupported_answer_rate": (
            unsupported_answers / answered_count if answered_count else 0.0
        ),
        "balanced_accuracy": (sufficient_coverage + correct_abstention_rate) / 2,
        "penalized_objective": (
            (sufficient_coverage + correct_abstention_rate) / 2
            - (
                unsupported_answers / answered_count
                if answered_count
                else 0.0
            )
        ),
        "answered_questions": answered_count,
        "abstained_questions": abstained_count,
        "insufficient_evidence_questions": insufficient_count,
        "unanswered_sufficient_evidence_questions": (
            sufficient_count - answered_sufficient
        ),
    }


def calibrate_threshold(
    validation_questions: Sequence[EvaluationQuestion],
    score_function: ScoreFunction,
    thresholds: Sequence[float] = DEFAULT_THRESHOLDS,
) -> CalibrationResult:
    """Select among thresholds meeting minimum validation answer coverage."""
    if not validation_questions:
        raise ValueError("Validation dataset is empty")
    if not thresholds:
        raise ValueError("At least one candidate threshold is required")
    if any(not -1.0 <= threshold <= 1.0 for threshold in thresholds):
        raise ValueError("Cosine similarity thresholds must be between -1 and 1")
    scores = [
        score_function(question["question"]) for question in validation_questions
    ]
    metrics = [
        _metrics_for_threshold(validation_questions, scores, threshold)
        for threshold in thresholds
    ]
    eligible_metrics = [
        metric for metric in metrics if metric["coverage_eligible"]
    ]
    selected = (
        max(
            eligible_metrics,
            key=lambda metric: (
                metric["penalized_objective"],
                metric["threshold"],
            ),
        )
        if eligible_metrics
        else None
    )
    return {
        "selected_threshold": selected["threshold"] if selected else None,
        "minimum_answer_coverage": MINIMUM_ANSWER_COVERAGE,
        "selection_metric": (
            "among_thresholds_with_answer_coverage_at_least_0.70: "
            "mean_sufficient_evidence_coverage_and_correct_abstention_rate_"
            "minus_unsupported_answer_rate"
        ),
        "selection_status": (
            "selected" if selected else "no_threshold_meets_minimum_coverage"
        ),
        "validation_metrics": metrics,
    }


def evaluate_fixed_threshold(
    questions: Sequence[EvaluationQuestion],
    score_function: ScoreFunction,
    threshold: float,
) -> EvaluationOutcome:
    """Evaluate one fixed threshold without selecting or tuning it."""
    if not -1.0 <= threshold <= 1.0:
        raise ValueError("Cosine similarity threshold must be between -1 and 1")
    scores = [score_function(question["question"]) for question in questions]
    metrics = _metrics_for_threshold(questions, scores, threshold)
    return EvaluationOutcome(
        threshold=threshold,
        answer_coverage=metrics["answer_coverage"],
        correct_abstention_rate=metrics["correct_abstention_rate"],
        unsupported_answer_rate=metrics["unsupported_answer_rate"],
        answered_questions=metrics["answered_questions"],
        abstained_questions=metrics["abstained_questions"],
        insufficient_evidence_questions=metrics["insufficient_evidence_questions"],
        unanswered_sufficient_evidence_questions=metrics[
            "unanswered_sufficient_evidence_questions"
        ],
    )


def _write_report(path: Path, report: dict[str, object]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )


def main() -> None:
    """Calibrate on validation data and optionally report once on held-out test."""
    logging.basicConfig(
        level=settings.log_level,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )
    root = settings.project_root
    validation_path = root / "data" / "evaluation" / "validation.jsonl"
    test_path = root / "data" / "evaluation" / "test.jsonl"
    report_path = settings.threshold_evaluation_dir / "threshold_calibration.json"
    if not validation_path.is_file():
        report: dict[str, object] = {
            "status": "validation_dataset_missing",
            "validation_path": validation_path.relative_to(root).as_posix(),
            "candidate_thresholds": list(DEFAULT_THRESHOLDS),
            "selected_threshold": None,
            "test_evaluation": "not_run_without_validation_calibration",
            "note": (
                "No empirical threshold was selected. Add annotated validation "
                "records; test data is never used for threshold selection."
            ),
        }
        _write_report(report_path, report)
        logger.warning("Validation data not found; no threshold was selected")
        return

    from retrieval.search import Retriever

    retriever = Retriever()
    scores_by_question: dict[str, float] = {}

    def score_question(question: str) -> float:
        if question in scores_by_question:
            return scores_by_question[question]
        results = retriever.retrieve(
            question, top_k=settings.retrieval_top_k
        )
        score = results[0]["similarity_score"] if results else -1.0
        scores_by_question[question] = score
        return score

    validation_questions = load_questions(validation_path)
    calibration = calibrate_threshold(validation_questions, score_question)
    validation_question_scores = [
        {
            "question_id": question["id"],
            "similarity_score": scores_by_question[question["question"]],
        }
        for question in validation_questions
    ]
    report = {
        "status": "provisional_ai_assisted",
        "annotation_method": "AI-assisted",
        "annotation_review_status": (
            "pending"
            if any(question["review_status"] == "pending" for question in validation_questions)
            else "verified"
        ),
        "metric_status": (
            "provisional_not_human_verified"
            if any(question["review_status"] == "pending" for question in validation_questions)
            else "reviewed_annotations"
        ),
        "validation_path": validation_path.relative_to(root).as_posix(),
        "validation_question_scores": validation_question_scores,
        **calibration,
        "test_evaluation": None,
        "note": (
            "Threshold selection used validation data only. AI-assisted "
            "annotations with pending review make this selection provisional; "
            "human review is required before empirical reporting. Thresholds "
            "below the minimum validation answer coverage of 70% are ineligible."
        ),
    }
    if calibration["selected_threshold"] is None:
        report["test_evaluation"] = (
            "not_run_no_threshold_meets_minimum_validation_answer_coverage"
        )
        logger.warning(
            "No candidate threshold meets the minimum validation answer coverage "
            "of %.0f%%; held-out test evaluation was not run",
            MINIMUM_ANSWER_COVERAGE * 100,
        )
    elif test_path.is_file():
        test_questions = load_questions(test_path)
        if test_questions:
            validation_ids = {question["id"] for question in validation_questions}
            test_ids = {question["id"] for question in test_questions}
            if validation_ids & test_ids:
                raise ValueError("Validation and test datasets contain overlapping IDs")
            test_result = evaluate_fixed_threshold(
                test_questions,
                score_question,
                calibration["selected_threshold"],
            )
            report["test_evaluation"] = {
                "path": test_path.relative_to(root).as_posix(),
                **test_result.__dict__,
            }
        else:
            report["test_evaluation"] = {
                "path": test_path.relative_to(root).as_posix(),
                "status": "empty_dataset",
            }
    _write_report(report_path, report)
    if calibration["selected_threshold"] is not None:
        logger.info(
            "Selected threshold %.2f using validation data only",
            calibration["selected_threshold"],
        )


if __name__ == "__main__":
    main()
