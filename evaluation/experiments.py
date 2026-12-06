"""Run fair baseline and thresholded RAG comparisons on held-out questions."""

from __future__ import annotations

import csv
import json
import logging
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import TypedDict

from config.settings import settings
from evaluation.calibration import (
    DEFAULT_THRESHOLDS,
    EvaluationQuestion,
    calibrate_threshold,
    load_questions,
)
from evaluation.metrics import calculate_metrics
from generation.ollama_client import GenerationResult
from retrieval.index import SearchResult

logger = logging.getLogger(__name__)
VARIANTS = ("baseline", "fixed_threshold", "validation_threshold")
FIXED_EXPERIMENT_THRESHOLD = 0.60


class ExperimentRecord(TypedDict):
    question_id: str
    configuration: str
    category: str
    question: str
    predicted_answer: str
    predicted_abstention: bool
    expected_answer: str
    sufficient_evidence: bool
    retrieved_sources: list[SearchResult]
    similarity_score: float | None
    threshold: float | None
    generation_status: str
    answer_correct: bool | None
    annotation_review_status: str
    answer_review_status: str
    evaluation_outcome: str


RetrieverFunction = Callable[[str, int], list[SearchResult]]
GeneratorFunction = Callable[[str, list[SearchResult]], GenerationResult]


def _prediction(
    question: EvaluationQuestion,
    configuration: str,
    sources: list[SearchResult],
    threshold: float | None,
    generator: GeneratorFunction,
    generated_result: GenerationResult | None = None,
) -> ExperimentRecord:
    max_score = max(
        (source["similarity_score"] for source in sources),
        default=float("-inf"),
    )
    abstained = threshold is not None and max_score < threshold
    answer_correct: bool | None = None

    if abstained:
        answer = (
            "I couldn't find sufficiently relevant information in the available "
            "documentation to answer this question reliably."
        )
        generation_status = "not_called"
    else:
        generated = generated_result or generator(question["question"], sources)
        answer = generated.answer
        generation_status = generated.status

    review_status = question.get("review_status", "pending")
    if generation_status not in ("success", "not_called"):
        outcome = "generation_error"
    elif review_status != "verified":
        if abstained and not question["sufficient_evidence"]:
            outcome = "provisional_correct_abstention"
        elif abstained:
            outcome = "provisional_missed_sufficient_evidence"
        elif not question["sufficient_evidence"]:
            outcome = "provisional_unsupported_answer"
        else:
            outcome = "requires_human_answer_review"
    elif abstained and not question["sufficient_evidence"]:
        outcome = "correct_abstention"
    elif abstained:
        outcome = "missed_sufficient_evidence"
    elif not question["sufficient_evidence"]:
        outcome = "unsupported_answer"
    elif generation_status != "success":
        outcome = "generation_error"
    else:
        outcome = "requires_human_answer_review"

    return {
        "question_id": question["id"],
        "configuration": configuration,
        "category": question["category"],
        "question": question["question"],
        "predicted_answer": answer,
        "predicted_abstention": abstained,
        "expected_answer": question["expected_answer"],
        "sufficient_evidence": question["sufficient_evidence"],
        "retrieved_sources": sources,
        "similarity_score": max_score if sources else None,
        "threshold": threshold,
        "generation_status": generation_status,
        "answer_correct": answer_correct,
        "annotation_review_status": review_status,
        "answer_review_status": "pending" if not abstained else "not_applicable",
        "evaluation_outcome": outcome,
    }


def run_experiments(
    validation_questions: Sequence[EvaluationQuestion],
    test_questions: Sequence[EvaluationQuestion],
    retrieve: RetrieverFunction,
    generate: GeneratorFunction,
    *,
    fixed_threshold: float,
    top_k: int,
    thresholds: Sequence[float] = DEFAULT_THRESHOLDS,
    answer_judgments: Mapping[tuple[str, str], bool] | None = None,
) -> dict[str, object]:
    """Calibrate on validation, then evaluate all configurations on same test set."""
    if not validation_questions:
        raise ValueError("Validation questions are required to run experiments")
    if not test_questions:
        raise ValueError("Held-out test questions are required to run experiments")
    if top_k <= 0:
        raise ValueError("top_k must be greater than zero")
    if not -1.0 <= fixed_threshold <= 1.0:
        raise ValueError("fixed_threshold must be between -1 and 1")
    validation_ids = {question["id"] for question in validation_questions}
    test_ids = {question["id"] for question in test_questions}
    if validation_ids & test_ids:
        raise ValueError("Validation and test question IDs must be disjoint")
    if answer_judgments is not None:
        unknown_judgments = {
            question_id
            for _, question_id in answer_judgments
            if question_id not in test_ids
        }
        if unknown_judgments:
            raise ValueError(
                "Answer judgments reference non-test question IDs: "
                + ", ".join(sorted(unknown_judgments))
            )

    validation_sources = {
        question["id"]: retrieve(question["question"], top_k)
        for question in validation_questions
    }
    validation_scores = {
        question["question"]: max(
            (
                source["similarity_score"]
                for source in validation_sources[question["id"]]
            ),
            default=-1.0,
        )
        for question in validation_questions
    }
    calibration = calibrate_threshold(
        validation_questions,
        lambda question: validation_scores[question],
        thresholds,
    )
    selected_threshold = calibration["selected_threshold"]
    if selected_threshold is None:
        raise ValueError(
            "No validation threshold meets the minimum answer coverage of "
            f"{calibration['minimum_answer_coverage']:.0%}; cannot run the "
            "validation-threshold experiment"
        )

    records: list[ExperimentRecord] = []
    records_by_configuration: dict[str, list[ExperimentRecord]] = {
        variant: [] for variant in VARIANTS
    }
    for question in test_questions:
        # Retrieve once per test item so all configurations see identical evidence.
        sources = retrieve(question["question"], top_k)
        configurations: tuple[tuple[str, float | None], ...] = (
            ("baseline", None),
            ("fixed_threshold", fixed_threshold),
            ("validation_threshold", selected_threshold),
        )
        maximum_score = max(
            (source["similarity_score"] for source in sources),
            default=float("-inf"),
        )
        needs_generation = any(
            threshold is None or maximum_score >= threshold
            for _, threshold in configurations
        )
        generated_result = (
            generate(question["question"], sources) if needs_generation else None
        )
        for configuration, threshold in configurations:
            row = _prediction(
                question,
                configuration,
                sources,
                threshold,
                generate,
                generated_result,
            )
            if (
                answer_judgments is not None
                and not row["predicted_abstention"]
                and row["generation_status"] == "success"
                and row["sufficient_evidence"]
            ):
                row["answer_correct"] = answer_judgments.get(
                    (configuration, question["id"])
                )
                if row["answer_correct"] is not None:
                    row["answer_review_status"] = "verified"
                    row["evaluation_outcome"] = (
                        "correct_answer"
                        if row["answer_correct"]
                        else "incorrect_answer"
                    )
            records.append(row)
            records_by_configuration[configuration].append(row)

    return {
        "status": (
            "provisional_ai_assisted"
            if any(question.get("review_status", "pending") != "verified" for question in test_questions)
            or any(question.get("review_status", "pending") != "verified" for question in validation_questions)
            else "complete"
        ),
        "annotation_method": "AI-assisted",
        "annotation_review_status": (
            "pending"
            if any(
                question.get("review_status", "pending") != "verified"
                for question in [*validation_questions, *test_questions]
            )
            else "verified"
        ),
        "metric_status": (
            "provisional_not_human_verified"
            if any(
                question.get("review_status", "pending") != "verified"
                for question in [*validation_questions, *test_questions]
            )
            else "reviewed_annotations"
        ),
        "retrieval_configuration": {"top_k": top_k},
        "fixed_threshold": FIXED_EXPERIMENT_THRESHOLD,
        "threshold_selection": {
            "validation_question_ids": sorted(validation_ids),
            "selected_threshold": selected_threshold,
            "selection_metric": calibration["selection_metric"],
            "candidate_thresholds": list(thresholds),
            "validation_metrics": calibration["validation_metrics"],
        },
        "test_question_ids": sorted(test_ids),
        "test_metrics": {
            configuration: calculate_metrics(configuration_records)
            for configuration, configuration_records in records_by_configuration.items()
        },
        "records": records,
        "answer_accuracy_note": (
            "Answer accuracy uses only explicit human answer_correct judgments "
            "for answered, sufficient-evidence questions. Unjudged answers are "
            "excluded and the metric is null when no answers have been reviewed."
        ),
        "metric_note": (
            "Coverage, correct-abstention, and unsupported-answer metrics are "
            "computed from the supplied evidence labels. Because these labels "
            "are AI-assisted and pending human review, these metrics are "
            "provisional and must not be reported as verified empirical results."
        ),
    }


def load_answer_judgments(path: Path) -> dict[tuple[str, str], bool]:
    """Load optional human answer correctness judgments from JSONL."""
    judgments: dict[tuple[str, str], bool] = {}
    with path.open("r", encoding="utf-8") as judgment_file:
        for line_number, line in enumerate(judgment_file, start=1):
            if not line.strip():
                continue
            try:
                record = json.loads(line)
            except json.JSONDecodeError as error:
                raise ValueError(f"Invalid judgment JSON at line {line_number}") from error
            if not isinstance(record, dict) or set(record) != {
                "question_id",
                "configuration",
                "answer_correct",
            }:
                raise ValueError(f"Invalid judgment fields on line {line_number}")
            if (
                not isinstance(record["question_id"], str)
                or record["configuration"] not in VARIANTS
                or not isinstance(record["answer_correct"], bool)
            ):
                raise ValueError(f"Invalid judgment values on line {line_number}")
            key = (record["configuration"], record["question_id"])
            if key in judgments:
                raise ValueError(f"Duplicate answer judgment: {key}")
            judgments[key] = record["answer_correct"]
    return judgments


def _write_outputs(output_dir: Path, result: dict[str, object]) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    json_path = output_dir / "experiment_results.json"
    csv_path = output_dir / "experiment_results.csv"
    json_path.write_text(
        json.dumps(result, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )

    records = result.get("records", [])
    fieldnames = [
        "question_id",
        "configuration",
        "category",
        "question",
        "predicted_answer",
        "predicted_abstention",
        "expected_answer",
        "sufficient_evidence",
        "retrieved_sources",
        "similarity_score",
        "threshold",
        "generation_status",
        "answer_correct",
        "annotation_review_status",
        "answer_review_status",
        "evaluation_outcome",
    ]
    with csv_path.open("w", newline="", encoding="utf-8") as csv_file:
        writer = csv.DictWriter(csv_file, fieldnames=fieldnames)
        writer.writeheader()
        for record in records:
            writer.writerow(
                {
                    **record,
                    "retrieved_sources": json.dumps(
                        record["retrieved_sources"], ensure_ascii=False
                    ),
                }
            )


def main() -> None:
    """Run the experiment if real validation and held-out test sets are present."""
    logging.basicConfig(
        level=settings.log_level,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )
    root = settings.project_root
    validation_path = root / "data" / "evaluation" / "validation.jsonl"
    test_path = root / "data" / "evaluation" / "test.jsonl"
    judgment_path = root / "data" / "evaluation" / "answer_judgments.jsonl"
    output_dir = settings.threshold_evaluation_dir
    if not validation_path.is_file() or not test_path.is_file():
        missing = [
            path.relative_to(root).as_posix()
            for path in (validation_path, test_path)
            if not path.is_file()
        ]
        result: dict[str, object] = {
            "status": "pending",
            "missing_files": missing,
            "test_metrics": None,
            "records": [],
            "note": (
                "No experiments were run. Add real human-annotated validation and "
                "test questions; no placeholder metrics are generated."
            ),
        }
        _write_outputs(output_dir, result)
        logger.warning("Experiments pending; missing datasets: %s", ", ".join(missing))
        return

    validation = load_questions(validation_path)
    test = load_questions(test_path)
    judgments = (
        load_answer_judgments(judgment_path) if judgment_path.is_file() else None
    )
    from generation.ollama_client import generate_grounded_answer
    from retrieval.search import get_retriever

    retriever = get_retriever()

    def generate_for_experiment(
        question: str, sources: list[SearchResult]
    ) -> GenerationResult:
        return generate_grounded_answer(
            question, sources, max_output_tokens=128
        )

    result = run_experiments(
        validation,
        test,
        lambda question, top_k: retriever.retrieve(question, top_k),
        generate_for_experiment,
        fixed_threshold=FIXED_EXPERIMENT_THRESHOLD,
        top_k=settings.retrieval_top_k,
        answer_judgments=judgments,
    )
    result["generation_max_output_tokens"] = 128
    result["validation_dataset"] = validation_path.relative_to(root).as_posix()
    result["test_dataset"] = test_path.relative_to(root).as_posix()
    result["answer_judgments"] = (
        judgment_path.relative_to(root).as_posix() if judgments is not None else None
    )
    _write_outputs(output_dir, result)
    logger.info("Wrote comparison results to %s", output_dir)


if __name__ == "__main__":
    main()
