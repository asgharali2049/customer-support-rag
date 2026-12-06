# Experimental Methodology

## Research question and hypothesis

The project studies whether a document-grounded customer-support system can
answer Archer AX55 questions while abstaining when its available evidence does
not support a complete, safe answer. The research hypothesis is that an
evidence-relevance threshold may reduce unsupported responses, potentially at
the cost of answering fewer sufficiently supported questions. This is a
hypothesis to test, not a conclusion or a guaranteed effect.

## Dataset and split separation

The intended dataset has 100 human-annotated questions: 60 answerable, 20
unanswerable, and 20 partial. Target splits are 30% validation and 70% held-out
test, stratified by category. The exact target counts and annotation rules are
in [dataset-guidelines.md](dataset-guidelines.md).

There is no training split for this evaluation set. Validation is used for
threshold selection and development. Test IDs must not overlap validation IDs.
Do not inspect test outcomes to choose a threshold or prompt. The experiment
runner uses the same Top-K setting and the same retrieved evidence per test
question in all three configurations.

The dataset builder creates AI-assisted question candidates and stratified
splits with seed 2026. All generated records have `review_status: pending`.
Metrics computed from these labels are exploratory and explicitly marked
provisional; they are not verified empirical findings. Human annotation review
and answer-correctness judgments are still required. Answer accuracy is null
until those judgments are recorded.

## Compared configurations

- **A — Baseline RAG:** retrieve Top-K evidence and call the answer generator
  without a similarity threshold gate.
- **B — Fixed-threshold RAG:** use 0.60 for all test questions, independent of
  any application-time threshold override.
- **C — Validation-selected threshold:** choose from 0.40, 0.50, 0.60, 0.70,
  and 0.80 using validation data only, then freeze that value for test
  evaluation.

For A, B, and C, the retrieved chunks are computed once for a test question and
shared between configurations. Generation is run independently for each
configuration that does not abstain. A service failure is recorded as a
generation error, not counted as a correct abstention. The experiment runner
uses the configured Ollama model with a 128-token output limit for each
generated answer; the same generated response is shared across configurations
for a question.

## Threshold selection

For each validation question, use the maximum cosine similarity among the
configured Top-K retrieved passages. A question is answered at a candidate
threshold when its maximum score is greater than or equal to that threshold.
Otherwise, the system abstains.

Threshold selection uses the validation-only objective:

`0.5 * (sufficient-evidence answer coverage + correct abstention rate) - unsupported-answer rate`

Apply a minimum validation answer-coverage constraint of **70%** first. A
candidate threshold is eligible only when its answer coverage is at least
0.70; discard all lower-coverage candidates before comparing objective values.
Select the eligible candidate with the highest penalized objective, breaking
ties in favor of the higher threshold. If no candidate meets 70% coverage,
make no selection and do not evaluate a validation-selected threshold on the
test set. The calibration report lists all candidate metrics and marks
eligibility explicitly.

The unsupported-answer rate is unsupported generated answers divided by all
generated non-abstained answers. Candidate thresholds and objective values are
computed from validation data only. The held-out test split is only evaluated
after selection and never influences eligibility, the objective, or threshold
selection.

Similarity is only a semantic relevance signal. It can rank related but
incomplete passages highly, and a threshold cannot establish factual
correctness, hardware revision applicability, or complete evidence. Human
annotation and answer review are needed to measure these limitations.

## Metrics and denominators

Metrics are calculated separately for each configuration. Empty denominators
produce a null / pending value rather than a misleading zero.

- **Answer Accuracy:** `human-judged correct generated answers / all human-
  judged generated answers for sufficient-evidence questions`. Correctness
  requires an explicit entry in `answer_judgments.jsonl`; it is not inferred
  from retrieval scores or an LLM self-assessment.
- **Answer Coverage:** `successfully generated non-abstained answers / all
  annotated questions`. Generation failures are not successful answers.
- **Correct Abstention Rate:** `abstentions on insufficient-evidence questions
  / all insufficient-evidence questions`. Partial and unanswerable records have
  insufficient evidence under the dataset rule.
- **Unsupported-Answer Rate:** `successfully generated non-abstained answers
  for insufficient-evidence questions / all successfully generated
  non-abstained answers`. This is the fraction of generated answers unsupported
  by the annotation label; also report numerator and denominator.

Answer accuracy may remain pending even after A/B/C predictions run until
humans review generated answers. Coverage, correct abstention, and unsupported
answer counts use the evidence sufficiency labels and system outcomes.

## Reproducibility and reporting

The experiment JSON and CSV record question ID, category, predicted answer or
abstention, expected answer, evidence sufficiency, retrieved source metadata,
similarity score, threshold, generation status, and evaluation outcome. The
JSON report also records selected validation threshold, candidates, and
validation metrics. Keep source documents, chunk file, model names, settings,
annotation version, and judgments fixed or document any changes between
comparisons.

Do not report that abstention improves performance unless the actual held-out
results support that claim. If test outcomes lead to a system change, use a new
held-out set for the next final comparison.
