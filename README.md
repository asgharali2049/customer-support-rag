# Customer Support RAG with Evidence-Based Abstention

University research prototype for document-grounded customer support questions
about the TP-Link Archer AX55 router. The repository implements the ingestion,
chunking, embedding, retrieval, generation, abstention, and evaluation
workflows. The Streamlit UI is a demonstration interface, not a production
router support service.

## Research problem, objectives, and hypothesis

Router support instructions are distributed across manuals, setup guides,
datasheets, and FAQs. Generic model responses can sound plausible while
confusing product models, hardware revisions, regions, or procedures. This
project investigates whether answers can be grounded in an inspectable
document corpus and whether the system can abstain when retrieved evidence is
not relevant enough to answer.

Objectives:

1. Preserve page-level source provenance through the whole pipeline.
2. Compare document retrieval and grounded answer generation on annotated
   questions.
3. Measure answer coverage, answer correctness, correct abstention, and
   unsupported answers without claiming performance before human evaluation.

The hypothesis is that relevance-threshold abstention may reduce unsupported
answers at the cost of coverage. This is a hypothesis; the repository does not
claim that abstention improves performance.

## Key features

- Recursive PDF discovery and page-by-page text extraction.
- Conservative text cleaning and overlapping, page-local chunking.
- Normalized Sentence Transformer embeddings and persistent FAISS similarity
  search.
- Local Ollama answer generation grounded in retrieved passages, with
  application-added source citations.
- Similarity-based abstention with visible evidence, scores, and source
  metadata.
- A Streamlit demonstration UI and an evaluation workflow that keeps
  validation threshold selection separate from held-out testing.

## System architecture

1. Discover source PDFs under `data/raw/` and `data/faqs/`.
2. Extract each PDF page using PyMuPDF and store provenance in
   `data/processed/pages.jsonl`.
3. Clean extraction artifacts conservatively and create overlapping,
   page-local chunks in `data/processed/chunks.jsonl`.
4. Encode chunks and questions using `sentence-transformers/all-MiniLM-L6-v2`.
5. Search normalized vectors with FAISS `IndexFlatIP` (cosine similarity).
6. Pass retrieved evidence to a local Ollama model only when the highest
   retrieval score meets the configured threshold.
7. Display answer, status, retrieved evidence, scores, and source documents in
   Streamlit.
8. Compare baseline and thresholded configurations on the fixed test split;
   results based on pending AI-assisted annotations are labeled provisional.

See [docs/architecture.md](docs/architecture.md) for the complete data flow.

## Technology stack

- Python 3.10+
- PyMuPDF for PDF extraction
- Sentence Transformers (`all-MiniLM-L6-v2`) and NumPy for normalized embeddings
- FAISS CPU `IndexFlatIP` for similarity search
- Ollama local HTTP API for generation
- Streamlit for the research demonstration UI
- Python `unittest` for tests

## Dataset and document sources

PDF source folders:

- `data/raw/` — product documents (user guide, quick installation guide,
  datasheet, and any further product documents).
- `data/faqs/` — general FAQ documents, retained as the separate `faq` group.

Page and chunk provenance includes document ID, filename, project-relative
path, document group, and page number. Group membership does not establish
hardware-revision applicability. Verify model, revision, and region before
treating any document as authoritative product-specific evidence.

The proposed annotated evaluation dataset contains 60 answerable, 20
unanswerable, and 20 partial questions. The target split is 30% validation and
70% held-out test, stratified across categories. There are currently no
human-verified question records in this repository: the 100 current records
are AI-assisted candidates pending review. The question schema and field
scaffold are in `data/evaluation/`; the scaffold is not a dataset record. See
[docs/dataset-guidelines.md](docs/dataset-guidelines.md) for split and
annotation instructions.

The corpus contains 16 documents, including 13 generic FAQs. Generic FAQ
content is not necessarily Archer AX55-specific. The User Guide filename
contains `REV1.0.0`, which is a document revision and does not verify hardware
revision V1. Hardware applicability for the `REV4.0.0` Quick Installation
Guide is unresolved. Review document model, region, and hardware applicability
before treating any passage as authoritative V1 evidence.

## Ingestion and chunking methodology

`python -m ingestion` discovers PDFs recursively and extracts page text
separately. It writes one JSONL object per page and an ingestion report
containing empty pages and extraction errors.

`python -m ingestion.chunker` cleans whitespace, repeated adjacent lines, and
common extraction artifacts without summarizing technical text. It creates
sentence-aware chunks of at most 500 characters with 100 characters of
overlap by default. `CHUNK_SIZE` and `CHUNK_OVERLAP` can be set in the process
environment. Page and document boundaries are never crossed.

The current corpus records 229 extracted pages and 849 chunks. Regenerate
these files from the unchanged PDFs using the commands above.

## Embeddings and FAISS retrieval

The configured Sentence Transformer produces 384-dimensional normalized
vectors. The FAISS `IndexFlatIP` index uses inner product as cosine similarity
because both document and query vectors are normalized. Default retrieval
returns Top-5 results, configurable with `RETRIEVAL_TOP_K`.

The index is saved under `artifacts/faiss/` with aligned chunk metadata and a
manifest. The manifest verifies source chunk contents, metadata integrity,
model name, index dimension, and vector count. A valid matching index is reused
by `python -m retrieval.index`.

## Ollama generation

The application sends the user question and retrieved evidence to the local
Ollama `/api/chat` endpoint. The prompt asks the model to answer only from the
provided evidence, identify missing information, and avoid inventing page
references. The application adds citations from retrieved source metadata.
Generation errors are surfaced in the response status.

Configure `OLLAMA_MODEL` and `OLLAMA_BASE_URL` through environment variables.
The default model is `llama3.2:latest`. Install and start Ollama separately;
the application does not download an LLM:

```powershell
ollama pull llama3.2:latest
ollama serve
```

Retrieved evidence and citations remain visible separately from generated text.
Model-generated prose is not guaranteed factually correct.

## Evidence-based abstention

If the maximum retrieval similarity is below `SIMILARITY_THRESHOLD` (default
`0.60`), the system abstains without calling Ollama. At or above the threshold,
it requests a grounded answer. Top-K and threshold are shown in the UI and can
be overridden in the command-line question service.

Similarity is only a relevance signal; it is not a probability, correctness
score, or proof of complete evidence. A partial question can retrieve a related
high-scoring chunk and still receive a generated response. Annotation-based
metrics and human review are required to quantify that failure mode. The
current pipeline does not claim that a similarity threshold alone establishes
evidence sufficiency.

## Threshold calibration and evaluation

`python -m evaluation.dataset_builder` generates 100 AI-assisted candidate
questions from the processed corpus, assigns disjoint stratified splits using
seed 2026, and writes an annotation review queue. Generated examples are
pending human verification and must not be described as human-annotated.
`python -m evaluation.calibration` compares 0.40, 0.50, 0.60, 0.70, and 0.80
using validation data only. It first excludes thresholds with less than 70%
validation answer coverage, then selects the eligible threshold maximizing
`0.5 * (sufficient-evidence coverage + correct abstention rate) - unsupported-
answer rate`. If none meet the coverage constraint, it records no selection
and does not evaluate a selected threshold on test data. Test data is never
used for threshold selection.

`python -m evaluation.experiments` compares:

- **A — Baseline RAG:** no similarity abstention gate.
- **B — Fixed threshold:** fixed 0.60, regardless of a separately configured
  application threshold.
- **C — Validation-selected threshold:** threshold selected using validation
  data only.

The same Top-K and test retrieval results are used across configurations. The
runner writes machine-readable JSON and CSV under `artifacts/evaluation/`.
Results are not produced from placeholder questions. Answer accuracy requires
explicit human judgments in `data/evaluation/answer_judgments.jsonl`.

### Experimental results (provisional)

The evaluation dataset contains 100 AI-assisted candidates: 60 answerable,
20 unanswerable, and 20 partial. Validation contains 30 questions (18/6/6);
the held-out test contains 70 (42/14/14). All 100 annotations remain pending
human review.

Threshold 0.50 was selected using validation data only, after excluding
thresholds with less than 70% validation answer coverage. Test data was not
used for threshold selection. The confirmed held-out comparison is:

| Metric | A — Baseline | B — Fixed 0.60 | C — Selected 0.50 |
|---|---:|---:|---:|
| Answer coverage | 100% | 65.7% | 87.1% |
| Correct abstention | 0% | 39.3% | 21.4% |
| Unsupported-answer rate | 40% | 37.0% | 36.1% |
| Answer accuracy | Undefined | Undefined | Undefined |

These are **provisional results, not human-verified findings**. Answer accuracy
is undefined because no human answer judgments have been recorded. The
measurements do not prove the research hypothesis; evidence-sufficiency labels
are AI-assisted and pending review.

Repository note: the existing `artifacts/evaluation/experiment_results.json`
and `.csv` may reflect an earlier experiment using threshold 0.80 for C. They
were not modified in this documentation-only cleanup and should not be cited as
the source for the confirmed 0.50 comparison. The calibration report contains
validation selection results, not the held-out A/B/C metrics. See
[`artifacts/evaluation/threshold_calibration.json`](artifacts/evaluation/threshold_calibration.json)
and
[`artifacts/evaluation/experiment_results.json`](artifacts/evaluation/experiment_results.json),
noting this version difference.

Metric formulas and denominators:

- **Answer Accuracy:** human-judged correct generated answers / all
  human-judged generated answers for sufficient-evidence questions.
- **Answer Coverage:** successful non-abstained answers / all annotated
  questions.
- **Correct Abstention Rate:** abstentions on insufficient-evidence questions
  / all insufficient-evidence questions.
- **Unsupported-Answer Rate:** successful non-abstained answers on
  insufficient-evidence questions / all successful non-abstained answers.

Undefined metrics are null, not zero. See
[docs/experimental-methodology.md](docs/experimental-methodology.md).

## Installation and execution

From the project root in PowerShell:

```powershell
py -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
Copy-Item .env.example .env
```

`config/settings.py` reads process environment variables; it does not
automatically load `.env`. Set variables in the shell or your environment
manager. For example, set them in the current PowerShell session with:

```powershell
$env:EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
$env:RETRIEVAL_TOP_K = "5"
$env:SIMILARITY_THRESHOLD = "0.60"
$env:OLLAMA_MODEL = "llama3.2:latest"
$env:OLLAMA_BASE_URL = "http://localhost:11434"
```

The corresponding configuration values are:

```text
EMBEDDING_MODEL=sentence-transformers/all-MiniLM-L6-v2
RETRIEVAL_TOP_K=5
SIMILARITY_THRESHOLD=0.60
OLLAMA_MODEL=llama3.2:latest
OLLAMA_BASE_URL=http://localhost:11434
```

Run the end-to-end available pipeline from the project root:

```powershell
python -m ingestion
python -m ingestion.chunker
python -m retrieval.index
python -m evaluation.dataset_builder
python -m evaluation.calibration
python -m evaluation.experiments
streamlit run app.py
```

If existing page and chunk JSONL files are current, ingestion and chunking may
be skipped. The index command reuses a valid saved index. Ask a single question
without opening the UI:

```powershell
python -m services.ask "How do I log in to the router web interface?"
```

## Tests and verification

Run the complete test suite:

```powershell
python -m unittest discover -s tests -v
```

Tests cover PDF extraction, cleaning, chunking, metadata, normalized embeddings,
FAISS persistence, retrieval ranking, abstention boundaries, Ollama mocks,
calibration split isolation, application status helpers, and metric
denominators. The last recorded full suite completed with **36 tests passing**;
the calibration regression and validation/test-separation checks also passed
after the coverage-constraint change. Live model output can vary; automated
generation tests use mocks.

## Project structure

```text
customer-support-rag/
├── abstention/       # Similarity-gated response logic
├── artifacts/
│   └── evaluation/   # Calibration and experiment reports
├── config/           # Central settings
├── data/
│   ├── evaluation/   # Schema, candidate dataset, splits, review queue
│   ├── faqs/         # Locally supplied FAQ PDFs (not committed)
│   ├── processed/    # Generated page and chunk JSONL (not committed)
│   └── raw/          # Locally supplied product PDFs (not committed)
├── docs/             # Architecture, methodology, dataset guide, manifest
├── evaluation/       # Dataset creation, calibration, metrics, experiments
├── generation/       # Local Ollama client
├── ingestion/        # PDF extraction, cleaning, chunking
├── retrieval/        # Embeddings, FAISS index, semantic search
├── services/         # App logic and command-line question service
├── tests/            # Unit tests
├── app.py            # Streamlit entry point
├── requirements.txt
└── README.md
```

## Implemented and pending

**Implemented:** PDF ingestion, text cleaning/chunking, sentence embeddings,
FAISS indexing/reuse, semantic retrieval, Ollama integration, similarity
threshold abstention, validation-only calibration logic, AI-assisted dataset
candidate workflow, provisional three-configuration experiment outputs,
human-judgment metrics, and Streamlit UI.

**Pending:** human review and correction of the generated dataset, re-running
calibration and test evaluation on reviewed labels, human answer correctness
judgments, and any verified research conclusion about the hypothesis. The
current 100-question set and saved metrics are provisional AI-assisted outputs,
not human-validated empirical findings.

## Known limitations and future improvements

- Similarity thresholds do not prove evidence completeness, factual accuracy,
  or correct hardware-revision applicability.
- Generic FAQ content may not apply to a particular Archer AX55 revision or
  region; curate and verify the corpus before relying on it.
- PDF extraction can retain layout artifacts; inspect source pages for
  important annotations.
- The current answer-accuracy metric requires human judgments and does not
  automatically judge free-form responses.
- Evaluation remains provisional until the non-overlapping validation and test
  splits have been human-reviewed and generated answers have human judgments.
- Future work may include revision-aware corpus filtering, improved chunk
  boundaries, citation correctness review, uncertainty calibration, and
  Streamlit usability testing.
