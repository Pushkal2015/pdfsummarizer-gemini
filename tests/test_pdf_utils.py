import unittest
from io import BytesIO

from langchain_core.documents import Document
from pypdf import PdfWriter

from src.pdf_utils import extract_pdf_pages, split_pdf_pages


class PdfUtilsTests(unittest.TestCase):
    def test_extract_rejects_non_pdf_input(self):
        with self.assertRaisesRegex(ValueError, "could not be read as a PDF"):
            extract_pdf_pages(b"not a PDF")

    def test_extract_rejects_empty_input(self):
        with self.assertRaisesRegex(ValueError, "empty"):
            extract_pdf_pages(b"")

    def test_extract_rejects_pdf_without_selectable_text(self):
        writer = PdfWriter()
        writer.add_blank_page(width=72, height=72)
        output = BytesIO()
        writer.write(output)

        with self.assertRaisesRegex(ValueError, "No selectable text"):
            extract_pdf_pages(output.getvalue())

    def test_extract_rejects_password_protected_pdf(self):
        writer = PdfWriter()
        writer.add_blank_page(width=72, height=72)
        writer.encrypt("secret")
        output = BytesIO()
        writer.write(output)

        with self.assertRaisesRegex(ValueError, "password-protected"):
            extract_pdf_pages(output.getvalue())

    def test_split_preserves_page_metadata_and_creates_multiple_chunks(self):
        pages = [Document(page_content="word " * 80, metadata={"page": 2})]

        chunks = split_pdf_pages(pages, chunk_size=80, chunk_overlap=10)

        self.assertGreater(len(chunks), 1)
        self.assertTrue(all(chunk.metadata["page"] == 2 for chunk in chunks))

    def test_split_rejects_invalid_overlap(self):
        with self.assertRaisesRegex(ValueError, "smaller than chunk size"):
            split_pdf_pages(
                [Document(page_content="text", metadata={"page": 1})],
                chunk_size=10,
                chunk_overlap=10,
            )


if __name__ == "__main__":
    unittest.main()
