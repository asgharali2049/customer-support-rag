"""Text-aware, page-preserving chunk generation."""

from __future__ import annotations

import json
import logging
import re
from pathlib import Path
from typing import Iterable, TypedDict

from config.settings import settings
from ingestion.pdf_ingestion import DocumentGroup, PageRecord
from ingestion.text_cleaner import clean_text

logger = logging.getLogger(__name__)


class ChunkRecord(TypedDict):
    """Chunk text with document and page provenance."""

    chunk_id: str
    document_id: str
    source_filename: str
    relative_path: str
    page_number: int
    document_group: DocumentGroup
    chunk_text: str
    chunk_index: int


class ChunkingResult(TypedDict):
    """Chunks and basic processing totals."""

    chunks: list[ChunkRecord]
    pages_processed: int
    empty_pages_skipped: int


_SENTENCE_BOUNDARY = re.compile(r"(?<=[.!?])(?:[\"'’”)\]]*)\s+")


def _validate_chunk_settings(chunk_size: int, overlap: int) -> None:
    if chunk_size <= 0:
        raise ValueError("chunk_size must be greater than zero")
    if overlap < 0:
        raise ValueError("overlap cannot be negative")
    if overlap >= chunk_size:
        raise ValueError("overlap must be smaller than chunk_size")


def _sentence_starts(text: str) -> list[int]:
    return [match.end() for match in _SENTENCE_BOUNDARY.finditer(text)]


def split_text(
    text: str,
    chunk_size: int = 500,
    overlap: int = 100,
) -> list[str]:
    """Split text near sentence boundaries with bounded, word-aligned overlap."""
    _validate_chunk_settings(chunk_size, overlap)
    normalized_text = re.sub(r"\s+", " ", text).strip()
    if not normalized_text:
        return []

    sentence_starts = _sentence_starts(normalized_text)
    chunks: list[str] = []
    start = 0

    while start < len(normalized_text):
        hard_end = min(start + chunk_size, len(normalized_text))
        if hard_end == len(normalized_text):
            end = hard_end
        else:
            sentence_ends = [
                boundary
                for boundary in sentence_starts
                if start < boundary <= hard_end
            ]
            if sentence_ends:
                end = max(sentence_ends)
            else:
                word_boundary = normalized_text.rfind(" ", start + 1, hard_end + 1)
                end = word_boundary if word_boundary > start else hard_end

        chunk_text = normalized_text[start:end].strip()
        if chunk_text:
            chunks.append(chunk_text)
        if end == len(normalized_text):
            break

        target_start = max(start + 1, end - overlap)
        next_sentence_start = next(
            (
                boundary
                for boundary in sentence_starts
                if target_start <= boundary < end
            ),
            None,
        )
        if next_sentence_start is not None:
            next_start = next_sentence_start
        else:
            word_boundary = normalized_text.find(" ", target_start, end)
            next_start = word_boundary + 1 if word_boundary >= 0 else target_start

        if next_start <= start:
            next_start = start + max(1, end - start - overlap)
        start = next_start

    return chunks


def _validate_page_record(record: object, line_number: int) -> PageRecord:
    if not isinstance(record, dict):
        raise ValueError(f"Page record on line {line_number} must be a JSON object")

    string_fields = ("document_id", "source_filename", "relative_path", "text")
    for field in string_fields:
        if not isinstance(record.get(field), str):
            raise ValueError(
                f"Page record on line {line_number} has invalid {field!r}"
            )
    if record.get("document_group") not in ("product_document", "faq"):
        raise ValueError(
            f"Page record on line {line_number} has invalid 'document_group'"
        )
    page_number = record.get("page_number")
    if not isinstance(page_number, int) or isinstance(page_number, bool) or page_number < 1:
        raise ValueError(
            f"Page record on line {line_number} has invalid 'page_number'"
        )

    group = record["document_group"]
    return {
        "document_id": record["document_id"],
        "source_filename": record["source_filename"],
        "relative_path": record["relative_path"],
        "document_group": group,
        "page_number": page_number,
        "text": record["text"],
    }


def chunk_pages(
    pages: Iterable[PageRecord],
    chunk_size: int | None = None,
    overlap: int | None = None,
) -> ChunkingResult:
    """Create chunks independently for each page, with document-level indexes."""
    effective_chunk_size = settings.chunk_size if chunk_size is None else chunk_size
    effective_overlap = settings.chunk_overlap if overlap is None else overlap
    _validate_chunk_settings(effective_chunk_size, effective_overlap)

    chunks: list[ChunkRecord] = []
    chunk_indexes: dict[str, int] = {}
    pages_processed = 0
    empty_pages_skipped = 0

    for page in pages:
        pages_processed += 1
        cleaned_text = clean_text(page["text"])
        if not cleaned_text.strip():
            empty_pages_skipped += 1
            logger.debug(
                "Skipping empty page %d of %s",
                page["page_number"],
                page["relative_path"],
            )
            continue

        page_chunks = split_text(
            cleaned_text,
            chunk_size=effective_chunk_size,
            overlap=effective_overlap,
        )
        for chunk_text in page_chunks:
            chunk_index = chunk_indexes.get(page["document_id"], 0)
            chunk_indexes[page["document_id"]] = chunk_index + 1
            chunks.append(
                {
                    "chunk_id": f"{page['document_id']}-chunk-{chunk_index:04d}",
                    "document_id": page["document_id"],
                    "source_filename": page["source_filename"],
                    "relative_path": page["relative_path"],
                    "page_number": page["page_number"],
                    "document_group": page["document_group"],
                    "chunk_text": chunk_text,
                    "chunk_index": chunk_index,
                }
            )

    return {
        "chunks": chunks,
        "pages_processed": pages_processed,
        "empty_pages_skipped": empty_pages_skipped,
    }


def _read_pages(pages_path: Path) -> list[PageRecord]:
    pages: list[PageRecord] = []
    with pages_path.open("r", encoding="utf-8") as pages_file:
        for line_number, line in enumerate(pages_file, start=1):
            if not line.strip():
                continue
            try:
                record = json.loads(line)
            except json.JSONDecodeError as error:
                raise ValueError(
                    f"Invalid JSON in {pages_path} on line {line_number}"
                ) from error
            pages.append(_validate_page_record(record, line_number))
    return pages


def chunk_jsonl(
    project_root: Path | None = None,
    chunk_size: int | None = None,
    overlap: int | None = None,
) -> dict[str, int]:
    """Read extracted pages and write chunk records to the processed directory."""
    root = (project_root or settings.project_root).resolve()
    processed_dir = root / "data" / "processed"
    pages_path = processed_dir / "pages.jsonl"
    chunks_path = processed_dir / "chunks.jsonl"

    if not pages_path.is_file():
        raise FileNotFoundError(f"Extracted page file not found: {pages_path}")

    result = chunk_pages(_read_pages(pages_path), chunk_size, overlap)
    with chunks_path.open("w", encoding="utf-8", newline="\n") as chunks_file:
        for chunk in result["chunks"]:
            chunks_file.write(json.dumps(chunk, ensure_ascii=False) + "\n")

    summary = {
        "pages_processed": result["pages_processed"],
        "chunks_generated": len(result["chunks"]),
        "empty_pages_skipped": result["empty_pages_skipped"],
    }
    logger.info(
        "Chunking complete: %d pages processed, %d chunks generated, "
        "%d empty pages skipped",
        summary["pages_processed"],
        summary["chunks_generated"],
        summary["empty_pages_skipped"],
    )
    return summary


def main() -> None:
    """Run chunk generation using project settings."""
    logging.basicConfig(
        level=settings.log_level,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )
    chunk_jsonl()


if __name__ == "__main__":
    main()
