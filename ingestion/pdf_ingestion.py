"""Page-by-page PDF text extraction with source provenance."""

from __future__ import annotations

import hashlib
import json
import logging
from pathlib import Path
from typing import Literal, TypedDict

import pymupdf as fitz

from config.settings import settings

logger = logging.getLogger(__name__)

DocumentGroup = Literal["product_document", "faq"]


class PageRecord(TypedDict):
    """Extracted text and provenance for one PDF page."""

    document_id: str
    source_filename: str
    relative_path: str
    document_group: DocumentGroup
    page_number: int
    text: str


def _relative_path(path: Path, project_root: Path) -> str:
    """Return a project-relative POSIX path for stable metadata."""
    return path.resolve().relative_to(project_root.resolve()).as_posix()


def _document_id(relative_path: str, group: DocumentGroup) -> str:
    """Build a stable ID from source location without inferring document facts."""
    digest = hashlib.sha256(f"{group}:{relative_path}".encode("utf-8")).hexdigest()
    return f"{group}-{digest[:16]}"


def discover_pdfs(project_root: Path) -> list[tuple[Path, DocumentGroup]]:
    """Recursively discover PDFs in the product and FAQ source directories."""
    sources: tuple[tuple[Path, DocumentGroup], ...] = (
        (project_root / "data" / "raw", "product_document"),
        (project_root / "data" / "faqs", "faq"),
    )
    discovered: dict[Path, DocumentGroup] = {}

    for source_dir, group in sources:
        if not source_dir.is_dir():
            logger.warning("PDF source directory does not exist: %s", source_dir)
            continue
        for path in source_dir.rglob("*"):
            if path.is_file() and path.suffix.lower() == ".pdf":
                resolved_path = path.resolve()
                discovered[resolved_path] = group

    return sorted(
        discovered.items(),
        key=lambda item: _relative_path(item[0], project_root),
    )


def ingest_pdfs(
    project_root: Path | None = None,
) -> dict[str, object]:
    """Extract all discovered PDFs and write page JSONL and an ingestion report."""
    root = (project_root or settings.project_root).resolve()
    processed_dir = root / "data" / "processed"
    pages_path = processed_dir / "pages.jsonl"
    report_path = processed_dir / "ingestion_report.json"
    processed_dir.mkdir(parents=True, exist_ok=True)

    sources = (
        (root / "data" / "raw", "product_document"),
        (root / "data" / "faqs", "faq"),
    )
    input_directories = [
        {
            "document_group": group,
            "path": _relative_path(source_dir, root),
            "exists": source_dir.is_dir(),
        }
        for source_dir, group in sources
    ]
    report: dict[str, object] = {
        "input_directories": input_directories,
        "summary": {
            "files_discovered": 0,
            "documents_processed": 0,
            "documents_failed": 0,
            "pages_extracted": 0,
            "empty_text_pages": 0,
        },
        "files": [],
        "errors": [],
    }

    discovered = discover_pdfs(root)
    summary = report["summary"]
    files = report["files"]
    errors = report["errors"]
    assert isinstance(summary, dict)
    assert isinstance(files, list)
    assert isinstance(errors, list)
    summary["files_discovered"] = len(discovered)

    page_records: list[PageRecord] = []
    for path, group in discovered:
        relative_path = _relative_path(path, root)
        document_id = _document_id(relative_path, group)
        file_report: dict[str, object] = {
            "document_id": document_id,
            "source_filename": path.name,
            "relative_path": relative_path,
            "document_group": group,
            "status": "processed",
            "page_count": 0,
            "empty_text_pages": [],
            "page_errors": [],
        }

        try:
            with fitz.open(path) as document:
                file_report["page_count"] = len(document)
                for page_number, page in enumerate(document, start=1):
                    try:
                        text = page.get_text("text")
                    except Exception as error:
                        logger.exception(
                            "Could not extract page %d from %s",
                            page_number,
                            relative_path,
                        )
                        page_error = {
                            "page_number": page_number,
                            "error_type": type(error).__name__,
                            "message": str(error),
                        }
                        file_report["page_errors"].append(page_error)
                        errors.append(
                            {
                                "relative_path": relative_path,
                                "document_id": document_id,
                                **page_error,
                            }
                        )
                        text = ""

                    page_records.append(
                        {
                            "document_id": document_id,
                            "source_filename": path.name,
                            "relative_path": relative_path,
                            "document_group": group,
                            "page_number": page_number,
                            "text": text,
                        }
                    )
                    summary["pages_extracted"] += 1
                    if not text.strip():
                        file_report["empty_text_pages"].append(page_number)
                        summary["empty_text_pages"] += 1

            summary["documents_processed"] += 1
            logger.info("Processed PDF: %s", relative_path)
        except Exception as error:
            logger.exception("Could not open PDF %s", relative_path)
            file_report["status"] = "failed"
            file_report["error"] = {
                "error_type": type(error).__name__,
                "message": str(error),
            }
            summary["documents_failed"] += 1
            errors.append(
                {
                    "relative_path": relative_path,
                    "document_id": document_id,
                    **file_report["error"],
                }
            )

        files.append(file_report)

    with pages_path.open("w", encoding="utf-8", newline="\n") as pages_file:
        for record in page_records:
            pages_file.write(json.dumps(record, ensure_ascii=False) + "\n")

    with report_path.open("w", encoding="utf-8", newline="\n") as report_file:
        json.dump(report, report_file, ensure_ascii=False, indent=2)
        report_file.write("\n")

    logger.info(
        "Ingestion complete: %d discovered, %d processed, %d failed, %d pages",
        summary["files_discovered"],
        summary["documents_processed"],
        summary["documents_failed"],
        summary["pages_extracted"],
    )
    return report


def main() -> None:
    """Run ingestion using project settings."""
    logging.basicConfig(
        level=settings.log_level,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )
    ingest_pdfs()
