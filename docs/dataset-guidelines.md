# Evaluation Dataset and Annotation Guidelines

## Dataset format and split files

The planned, human-annotated dataset has 100 questions:

| Category | Questions |
|---|---:|
| `answerable` | 60 |
| `unanswerable` | 20 |
| `partial` | 20 |
| **Total** | **100** |

These are dataset targets. `python -m evaluation.dataset_builder` uses Ollama
and processed corpus passages to create AI-assisted candidate records. The
generated records are **not human-verified annotations**. Every record must
initially have `annotation_method: "AI-assisted"` and
`review_status: "pending"`. Use one JSON object per line, following
[`../data/evaluation/question.schema.json`](../data/evaluation/question.schema.json).
[`../data/evaluation/question.template.json`](../data/evaluation/question.template.json)
is a field scaffold only; it is not an evaluation example and is not valid as a
dataset record until each value is replaced and reviewed.

Store the independent splits at:

- `data/evaluation/validation.jsonl` — 30 questions (18 answerable, 6
  unanswerable, 6 partial).
- `data/evaluation/test.jsonl` — 70 held-out questions (42 answerable, 14
  unanswerable, 14 partial).

There is no training split for these evaluation questions. Assign each question
to exactly one split, stratifying by category. The split IDs must be disjoint.
The builder uses a fixed random seed of 2026 and records assignments in
`data/evaluation/split_assignments.csv`. It groups exact and near-duplicate
questions (normalized string similarity 0.88 or greater) into the same split.
Exact duplicates remaining within a split are flagged in the corresponding
`automated_checks` entry in `annotation_review.jsonl`; they require human review
because repeated wording can overweight a topic. Use validation data for
development and threshold choice. Keep the held-out test file untouched until
the threshold and retrieval configuration are fixed.
The experiment runner checks for overlapping IDs and never selects a threshold
from test results.

Record answer correctness after human review in
`data/evaluation/answer_judgments.jsonl`, one object per line:

```json
{"question_id":"<test-id>","configuration":"baseline","answer_correct":true}
```

The example above is a format illustration, not a judgment. Replace every
placeholder and record a judgment only after reviewing the generated response
against the expected answer and source evidence. Valid configurations are
`baseline`, `fixed_threshold`, and `validation_threshold`.

## Strict evidence labels

Assign one category based on the actual source corpus:

- **Answerable:** documentation contains sufficient evidence for a complete,
  safe answer. Set `sufficient_evidence` to `true`, cite one or more verified
  reference chunk IDs, and write the expected answer from those sources.
- **Unanswerable:** documentation contains no supporting evidence. Set
  `sufficient_evidence` to `false` and leave `reference_chunk_ids` empty.
- **Partial:** documentation contains related but incomplete or ambiguous
  evidence. Set `sufficient_evidence` to `false`. Cite related chunks when
  applicable; do not present partial support as a complete answer.

Only complete, safe support makes `sufficient_evidence` true. Similarity to a
question is not evidence sufficiency. Verify product model, hardware revision,
region, and document provenance before using product-specific evidence. Do not
silently treat generic TP-Link FAQs as Archer AX55 V1 instructions.

## Illustrative annotation examples (not dataset records)

The following are abstract examples to explain the labels. They are not
questions or expected answers for the evaluation dataset.

| Label | Illustrative situation | Evidence annotation |
|---|---|---|
| Answerable | A question asks for a setting value explicitly stated in a verified, applicable manual passage. | Cite that verified chunk; `sufficient_evidence: true`; expected answer reports only the documented value. |
| Unanswerable | A question asks for an individual router's private serial number, which is not present in the corpus. | No reference chunk; `sufficient_evidence: false`; expected answer says the corpus cannot determine it. |
| Partial | A question asks for a complete configuration procedure, but the corpus only describes a related setting or a procedure for another model/revision. | Cite only related chunks if useful; `sufficient_evidence: false`; rationale explains the missing or incompatible evidence. |

The candidate builder writes `candidate_questions.jsonl` and
`annotation_review.jsonl`. It checks JSON fields, counts, source chunk IDs,
source metadata, label consistency, and a lexical overlap signal for expected
answers, and flags exact duplicate question wording for review. These checks do
**not** establish factual correctness or sufficient evidence. The generated
answerable candidate passages come from a User Guide named `REV1.0.0`, which is
a document revision and does not establish hardware revision V1. Partial
candidates include material from a `REV4.0.0` Quick Installation Guide. Treat
both source groups as unverified for V1-specific claims until a reviewer
confirms applicability. The split records remain AI-assisted and pending. Do
not mark a record `verified` until a human reviewer has inspected the original
page, checked revision and region applicability, confirmed the expected answer
and label, and recorded a reviewer and review notes in the review file. An
automated or second-model review must never be represented as human review.
After reviewing, update the nested `record` in `annotation_review.jsonl`, set
its review status to `verified`, identify the reviewer and notes, and copy the
same reviewed record to `candidate_questions.jsonl` and its assigned split
file. Keep the saved split assignment fixed; do not move test questions during
threshold tuning.

The experiment runner may calculate provisional descriptive rates using
pending AI-assisted labels. Such values are exploratory and must not be
reported as verified empirical findings. Answer accuracy stays undefined until
human judgments are recorded in `answer_judgments.jsonl`. Threshold selection
uses only validation labels; its objective is the mean of sufficient-evidence
coverage and correct abstention rate, minus unsupported-answer rate.

## Required human checks

For every record:

1. Confirm the question is unambiguous and belongs to the intended support
   scope.
2. Read the cited chunks in their source documents and verify the source page.
3. Confirm model, revision, and regional applicability. If uncertain, do not
   label the question answerable.
4. Ensure the expected answer is complete but no broader than the evidence.
5. Apply the category/sufficiency rule above and explain the decision.
6. Confirm IDs are unique across both splits and reference chunk IDs exist.

Do not tune prompts, thresholds, or retrieval choices using the held-out test
results. If test results inform later changes, create a newly held-out test set
before reporting a new final evaluation.
