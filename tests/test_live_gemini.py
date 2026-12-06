"""Opt-in integration test that calls the live Gemini API.

Run with:
    $env:RUN_LIVE_GEMINI = "1"
    python -m unittest tests.test_live_gemini -v
"""

import os
import unittest
from io import BytesIO

from langchain_google_genai import ChatGoogleGenerativeAI
from reportlab.lib.pagesizes import letter
from reportlab.pdfgen import canvas

from src.config import DEFAULT_TEMPERATURE, get_api_key, get_model_name
from src.pdf_utils import extract_pdf_pages, split_pdf_pages
from src.summarizer import summarize_documents


def _sample_pdf() -> bytes:
    buffer = BytesIO()
    pdf = canvas.Canvas(buffer, pagesize=letter)
    pdf.drawString(72, 720, "Apollo 11 landed humans on the Moon on July 20, 1969.")
    pdf.drawString(72, 700, "Neil Armstrong and Buzz Aldrin walked on the lunar surface.")
    pdf.drawString(72, 680, "Michael Collins remained in lunar orbit aboard the command module.")
    pdf.showPage()
    pdf.save()
    return buffer.getvalue()


@unittest.skipUnless(
    os.getenv("RUN_LIVE_GEMINI") == "1",
    "set RUN_LIVE_GEMINI=1 to run the live Gemini smoke test",
)
class LiveGeminiTests(unittest.TestCase):
    def test_end_to_end_summary(self):
        api_key = get_api_key()
        if not api_key:
            self.skipTest("GEMINI_API_KEY is not configured")

        pages = extract_pdf_pages(_sample_pdf())
        chunks = split_pdf_pages(pages, chunk_size=1000, chunk_overlap=100)
        llm = ChatGoogleGenerativeAI(
            model=get_model_name(),
            google_api_key=api_key,
            temperature=DEFAULT_TEMPERATURE,
            max_retries=1,
        )

        summary = summarize_documents(llm, chunks)

        self.assertTrue(summary.strip())
        print(f"\nLive summary:\n{summary}")


if __name__ == "__main__":
    unittest.main()
