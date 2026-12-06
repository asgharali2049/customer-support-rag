"""Metrics for annotated answer and abstention evaluations."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import TypedDict


class Metric(TypedDict):
    value: float | None
    numerator: int
    denominator: int


class EvaluationMetrics(TypedDict):
    answer_accuracy: Metric
    answer_coverage: Metric
    correct_abstention_rate: Metric
    unsupported_answer_rate: Metric


def calculate_metrics(
    outcomes: Sequence[Mapping[str, object]],
) -> EvaluationMetrics:
    """Calculate metrics from real evidence labels and optional human judgments.

    ``answer_correct`` must be an explicit human judgment (bool). Unreviewed
    generated answers are excluded from answer accuracy, not counted as errors.
    """
    total = len(outcomes)
    if not total:
        return {
            "answer_accuracy": {"value": None, "numerator": 0, "denominator": 0},
            "answer_coverage": {"value": None, "numerator": 0, "denominator": 0},
            "correct_abstention_rate": {
                "value": None,
                "numerator": 0,
                "denominator": 0,
            },
            "unsupported_answer_rate": {
                "value": None,
                "numerator": 0,
                "denominator": 0,
            },
        }

    answered = [
        row
        for row in outcomes
        if row.get("predicted_abstention") is False
        and row.get("generation_status") == "success"
    ]
    insufficient = [
        row for row in outcomes if row.get("sufficient_evidence") is False
    ]
    correct_abstentions = [
        row
        for row in insufficient
        if row.get("predicted_abstention") is True
    ]
    unsupported_answers = [
        row
        for row in answered
        if row.get("sufficient_evidence") is False
    ]
    judged_answers = [
        row
        for row in answered
        if row.get("sufficient_evidence") is True
        and isinstance(row.get("answer_correct"), bool)
    ]
    correct_answers = [
        row for row in judged_answers if row.get("answer_correct") is True
    ]

    return {
        "answer_accuracy": {
            "value": len(correct_answers) / len(judged_answers) if judged_answers else None,
            "numerator": len(correct_answers),
            "denominator": len(judged_answers),
        },
        "answer_coverage": {
            "value": len(answered) / total,
            "numerator": len(answered),
            "denominator": total,
        },
        "correct_abstention_rate": {
            "value": (
                len(correct_abstentions) / len(insufficient)
                if insufficient
                else None
            ),
            "numerator": len(correct_abstentions),
            "denominator": len(insufficient),
        },
        "unsupported_answer_rate": {
            "value": (
                len(unsupported_answers) / len(answered) if answered else None
            ),
            "numerator": len(unsupported_answers),
            "denominator": len(answered),
        },
    }
