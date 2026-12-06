"""Tests for conservative text cleanup and page-local chunking."""

from __future__ import annotations

import unittest

from ingestion.chunker import chunk_pages, split_text
from ingestion.pdf_ingestion import DocumentGroup, PageRecord
from ingestion.text_cleaner import clean_text


def _page(
    document_id: str,
    page_number: int,
    text: str,
    *,
    group: DocumentGroup = "product_document",
) -> PageRecord:
    return {
        "document_id": document_id,
        "source_filename": f"{document_id}.pdf",
        "relative_path": f"data/raw/{document_id}.pdf",
        "document_group": group,
        "page_number": page_number,
        "text": text,
    }


class TextCleaningTests(unittest.TestCase):
    def test_normalizes_whitespace_line_breaks_and_duplicate_pdf_lines(self) -> None:
        text = "  First line  \r\nFirst line\r\n \t\r\n\r\nSecond line\fThird line  "

        self.assertEqual(clean_text(text), "First line\n\nSecond line\nThird line")

    def test_preserves_technical_text_and_fixes_common_pdf_artifacts(self) -> None:
        text = (
            "Router at 192.168.0.1; visit https://tplinkwifi.net/path.\n"
            "Archer AX55 V1: set DHCP to 192.168.1.1 and Wi-Fi to 5 GHz.\n"
            "Use â€œSecure Sharingâ€\u009d at 90Â°."
        )

        cleaned = clean_text(text)

        self.assertIn("192.168.0.1", cleaned)
        self.assertIn("https://tplinkwifi.net/path.", cleaned)
        self.assertIn("Archer AX55 V1", cleaned)
        self.assertIn("DHCP", cleaned)
        self.assertIn("5 GHz", cleaned)
        self.assertIn("“Secure Sharing”", cleaned)
        self.assertIn("90°", cleaned)


class ChunkingTests(unittest.TestCase):
    def test_chunks_respect_size_and_preserve_overlap(self) -> None:
        text = " ".join(f"token{index:04d}" for index in range(120))

        chunks = split_text(text, chunk_size=100, overlap=20)

        self.assertGreater(len(chunks), 1)
        self.assertTrue(all(len(chunk) <= 100 for chunk in chunks))
        second_start = text.index(chunks[1])
        first_end = text.index(chunks[0]) + len(chunks[0])
        self.assertGreater(first_end - second_start, 10)
        self.assertLessEqual(first_end - second_start, 20)

    def test_prefers_sentence_boundaries_when_available(self) -> None:
        text = (
            "First sentence is complete. "
            "Second sentence is also complete. "
            "Third sentence finishes the text."
        )

        chunks = split_text(text, chunk_size=45, overlap=8)

        self.assertGreater(len(chunks), 1)
        self.assertTrue(chunks[0].endswith("."))
        self.assertTrue(all(len(chunk) <= 45 for chunk in chunks))

    def test_short_and_empty_pages(self) -> None:
        pages = [
            _page("doc-a", 1, "Short page."),
            _page("doc-a", 2, " \n\t "),
        ]

        result = chunk_pages(pages)

        self.assertEqual(result["pages_processed"], 2)
        self.assertEqual(result["empty_pages_skipped"], 1)
        self.assertEqual(len(result["chunks"]), 1)
        self.assertEqual(result["chunks"][0]["chunk_text"], "Short page.")

    def test_preserves_metadata_and_assigns_unique_document_indexes(self) -> None:
        page = _page("doc-a", 3, "A long page. " * 20, group="faq")
        result = chunk_pages([page], chunk_size=60, overlap=10)
        chunks = result["chunks"]

        self.assertGreater(len(chunks), 1)
        self.assertEqual(len({chunk["chunk_id"] for chunk in chunks}), len(chunks))
        self.assertEqual([chunk["chunk_index"] for chunk in chunks], list(range(len(chunks))))
        for chunk in chunks:
            self.assertEqual(chunk["document_id"], "doc-a")
            self.assertEqual(chunk["source_filename"], "doc-a.pdf")
            self.assertEqual(chunk["relative_path"], "data/raw/doc-a.pdf")
            self.assertEqual(chunk["page_number"], 3)
            self.assertEqual(chunk["document_group"], "faq")

    def test_never_combines_pages_or_documents(self) -> None:
        pages = [
            _page("doc-a", 1, "A page one. " * 20),
            _page("doc-a", 2, "B page two. " * 20),
            _page("doc-b", 1, "C another document. " * 20, group="faq"),
        ]

        chunks = chunk_pages(pages, chunk_size=60, overlap=10)["chunks"]

        self.assertTrue(chunks)
        for chunk in chunks:
            if chunk["document_id"] == "doc-a" and chunk["page_number"] == 1:
                self.assertIn("A page one.", chunk["chunk_text"])
                self.assertNotIn("B page two.", chunk["chunk_text"])
            elif chunk["document_id"] == "doc-a" and chunk["page_number"] == 2:
                self.assertIn("B page two.", chunk["chunk_text"])
                self.assertNotIn("A page one.", chunk["chunk_text"])
            else:
                self.assertEqual(chunk["document_id"], "doc-b")
                self.assertIn("C another document.", chunk["chunk_text"])
        self.assertEqual(
            {(chunk["document_id"], chunk["page_number"]) for chunk in chunks},
            {("doc-a", 1), ("doc-a", 2), ("doc-b", 1)},
        )
        self.assertEqual(
            [chunk["chunk_index"] for chunk in chunks if chunk["document_id"] == "doc-a"],
            list(range(sum(chunk["document_id"] == "doc-a" for chunk in chunks))),
        )


if __name__ == "__main__":
    unittest.main()
