# System Architecture and Data Flow

## Implemented pipeline

```text
data/raw/**/*.pdf ─────┐
                       ├─> PyMuPDF page extraction
data/faqs/**/*.pdf ────┘        │
                                v
                    data/processed/pages.jsonl
                                │
                       conservative cleanup
                     + page-local chunking
                                v
                    data/processed/chunks.jsonl
                                │
               all-MiniLM-L6-v2 normalized vectors
                                │
                     FAISS IndexFlatIP
                                v
                 artifacts/faiss/index.faiss
                 artifacts/faiss/chunks.jsonl
                 artifacts/faiss/manifest.json
                                │
Question -> normalized query embedding -> Top-K semantic retrieval
                                │
               similarity relevance threshold
                    /                     \
              below threshold          at/above threshold
                  |                           |
        fixed abstention response      local Ollama chat
                                              |
                              generated answer + application-
                                controlled source references
                                              |
                                    Streamlit interface
```

## Provenance

Page records and chunks retain `document_id`, `source_filename`,
`relative_path`, `document_group`, and 1-based `page_number`. Chunk metadata
also includes a stable chunk ID and document-local chunk index. The vector
index and its separately persisted chunk metadata share vector order. A
manifest records the embedding model, vector count, embedding dimension, and
SHA-256 hashes used to detect stale or mismatched artifacts.

The `product_document` and `faq` groups remain distinct. Group membership does
not assert that a document applies to a particular Archer AX55 hardware
revision. The retrieved source panel exposes the original file path and lets
the user download the source PDF when it is present in the workspace.

## Request path

The Streamlit app calls `answer_question`. `Retriever` embeds the user question
with the same configured Sentence Transformer as the index and searches the
FAISS inner-product index. Because stored vectors and query vectors are
normalized, inner product is used as cosine similarity. Returned hits include
the original chunk text and full provenance.

If the maximum hit score is below the configured threshold, generation is not
called. Otherwise, the Ollama client sends the question and retrieved evidence
to the configured local model. The prompt requires evidence-only responses and
identification of missing information. Source labels and the final filename /
page / chunk citation footer are created from retrieved metadata, not trusted
to model-generated page references.

Similarity is a relevance signal, not a probability, factuality score, or proof
that evidence is sufficient. A score above threshold can still produce an
incomplete answer; human-annotated evaluation is required to assess that risk.

## Evaluation and UI

Evaluation consumes separately maintained
`data/evaluation/validation.jsonl` and `test.jsonl` files. Threshold selection
uses validation only. The experiment runner retrieves the same Top-K sources
once per test question for each configuration, then compares:

1. Baseline RAG without an abstention gate.
2. RAG with the configured fixed threshold.
3. RAG with a threshold selected using validation data.

The dashboard displays metrics only for a completed report tied to existing
annotated split files. Answer accuracy is reported only for answers with
explicit human correctness judgments. No model-only estimate is presented as
ground truth.

## Entry points

- `python -m ingestion` extracts pages from the source PDF folders.
- `python -m ingestion.chunker` generates page-local chunks.
- `python -m retrieval.index` builds or reuses the FAISS index.
- `python -m evaluation.calibration` compares candidate thresholds on
  validation data only.
- `python -m evaluation.experiments` runs the three test configurations when
  real validation and test datasets are available.
- `streamlit run app.py` starts the interactive application.

Embeddings and indexes are local generated artifacts. Ollama must be running
with the configured model installed. The application does not download an LLM.
