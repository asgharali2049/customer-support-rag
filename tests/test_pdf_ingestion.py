"""Tests for page-level PDF ingestion and error reporting."""

import json
import tempfile
import unittest
from pathlib import Path

import pymupdf as fitz

from ingestion.pdf_ingestion import ingest_pdfs


class PdfIngestionTests(unittest.TestCase):
    def setUp(self) -> None:
        self.temporary_directory = tempfile.TemporaryDirectory()
        self.project_root = Path(self.temporary_directory.name)
        self.raw_dir = self.project_root / "data" / "raw"
        self.faq_dir = self.project_root / "data" / "faqs"
        self.processed_dir = self.project_root / "data" / "processed"
        self.raw_dir.mkdir(parents=True)
        self.faq_dir.mkdir(parents=True)

    def tearDown(self) -> None:
        self.temporary_directory.cleanup()

    @staticmethod
    def _create_pdf(path: Path, pages: list[str | None]) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        document = fitz.open()
        for text in pages:
            page = document.new_page()
            if text:
                page.insert_text((72, 72), text)
        document.save(path)
        document.close()

    def _read_pages(self) -> list[dict[str, object]]:
        pages_path = self.processed_dir / "pages.jsonl"
        return [
            json.loads(line)
            for line in pages_path.read_text(encoding="utf-8").splitlines()
        ]

    def test_extracts_pages_with_metadata_and_one_based_numbers(self) -> None:
        product_pdf = self.raw_dir / "nested" / "manual.PDF"
        faq_pdf = self.faq_dir / "setup.pdf"
        self._create_pdf(product_pdf, ["First page text", "Second page text"])
        self._create_pdf(faq_pdf, ["FAQ instructions"])

        report = ingest_pdfs(self.project_root)
        records = self._read_pages()

        self.assertEqual(report["summary"]["files_discovered"], 2)
        self.assertEqual(report["summary"]["pages_extracted"], 3)
        faq_records = [
            record for record in records if record["document_group"] == "faq"
        ]
        product_records = [
            record
            for record in records
            if record["document_group"] == "product_document"
        ]
        self.assertEqual([record["page_number"] for record in faq_records], [1])
        self.assertEqual(
            [record["page_number"] for record in product_records], [1, 2]
        )

        product_record = product_records[0]
        self.assertEqual(product_record["source_filename"], "manual.PDF")
        self.assertEqual(
            product_record["relative_path"], "data/raw/nested/manual.PDF"
        )
        self.assertEqual(product_record["document_group"], "product_document")
        self.assertTrue(str(product_record["document_id"]).startswith("product_document-"))
        self.assertIn("First page text", str(product_record["text"]))

        faq_record = faq_records[0]
        self.assertEqual(faq_record["relative_path"], "data/faqs/setup.pdf")
        self.assertEqual(faq_record["document_group"], "faq")

    def test_reports_pages_with_empty_text(self) -> None:
        self._create_pdf(self.raw_dir / "blank-page.pdf", ["Text", None])

        report = ingest_pdfs(self.project_root)

        self.assertEqual(report["summary"]["empty_text_pages"], 1)
        file_report = report["files"][0]
        self.assertEqual(file_report["empty_text_pages"], [2])
        self.assertEqual(self._read_pages()[1]["text"], "")

    def test_malformed_pdf_is_reported_without_stopping_other_files(self) -> None:
        valid_pdf = self.faq_dir / "valid.pdf"
        self._create_pdf(valid_pdf, ["Still processed"])
        broken_pdf = self.raw_dir / "broken.pdf"
        broken_pdf.write_bytes(b"not a PDF")

        report = ingest_pdfs(self.project_root)

        self.assertEqual(report["summary"]["files_discovered"], 2)
        self.assertEqual(report["summary"]["documents_processed"], 1)
        self.assertEqual(report["summary"]["documents_failed"], 1)
        self.assertEqual(len(self._read_pages()), 1)
        failed_file = next(item for item in report["files"] if item["status"] == "failed")
        self.assertEqual(failed_file["relative_path"], "data/raw/broken.pdf")
        self.assertEqual(report["errors"][0]["relative_path"], "data/raw/broken.pdf")

    def test_discovers_nested_pdfs_and_ignores_non_pdf_files(self) -> None:
        self._create_pdf(self.raw_dir / "subdirectory" / "guide.pdf", ["Guide"])
        (self.raw_dir / "subdirectory" / "notes.txt").write_text(
            "Not a PDF", encoding="utf-8"
        )
        self._create_pdf(self.faq_dir / "article.pdf", ["FAQ"])

        report = ingest_pdfs(self.project_root)

        self.assertEqual(report["summary"]["files_discovered"], 2)
        self.assertEqual(
            {item["relative_path"] for item in report["files"]},
            {"data/raw/subdirectory/guide.pdf", "data/faqs/article.pdf"},
        )


if __name__ == "__main__":
    unittest.main()
