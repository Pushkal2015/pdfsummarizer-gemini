import re
from io import BytesIO

from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter
from pypdf import PdfReader
from pypdf.errors import PdfReadError


def extract_pdf_pages(pdf_bytes: bytes) -> list[Document]:
    if not pdf_bytes:
        raise ValueError("The uploaded PDF is empty.")

    try:
        reader = PdfReader(BytesIO(pdf_bytes), strict=False)
    except (PdfReadError, ValueError, OSError, KeyError) as exc:
        raise ValueError("This file could not be read as a PDF.") from exc

    if reader.is_encrypted and not reader.decrypt(""):
        raise ValueError("This PDF is password-protected. Please upload an unlocked PDF.")

    pages: list[Document] = []
    for page_number, page in enumerate(reader.pages, start=1):
        try:
            text = page.extract_text() or ""
        except (PdfReadError, ValueError, KeyError) as exc:
            raise ValueError(f"Text could not be extracted from PDF page {page_number}.") from exc

        text = re.sub(r"[ \t]+\n", "\n", text)
        text = re.sub(r"\n{3,}", "\n\n", text).strip()
        if text:
            pages.append(Document(page_content=text, metadata={"page": page_number}))

    if not pages:
        raise ValueError(
            "No selectable text was found in this PDF. It may be a scanned document; "
            "OCR is not supported yet."
        )

    return pages


def split_pdf_pages(
    pages: list[Document],
    chunk_size: int = 4000,
    chunk_overlap: int = 400,
) -> list[Document]:
    if chunk_size <= 0:
        raise ValueError("Chunk size must be greater than zero.")
    if chunk_overlap < 0 or chunk_overlap >= chunk_size:
        raise ValueError("Chunk overlap must be non-negative and smaller than chunk size.")

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        add_start_index=True,
    )
    return splitter.split_documents(pages)
