import re
from hashlib import sha256
from math import ceil
from pathlib import Path

import streamlit as st
from langchain_google_genai import ChatGoogleGenerativeAI

from src.config import (
    DEFAULT_CHUNK_OVERLAP,
    DEFAULT_CHUNK_SIZE,
    DEFAULT_TEMPERATURE,
    MAX_UPLOAD_BYTES,
    MAX_UPLOAD_MB,
    MODEL_NAME,
    get_api_key,
)
from src.pdf_utils import extract_pdf_pages, split_pdf_pages
from src.summarizer import summarize_documents

SAMPLE_PDF = Path(__file__).resolve().parent / "samples" / "sample.pdf"

st.set_page_config(
    page_title="Gemini PDF Summarizer",
    page_icon="📄",
    layout="wide",
)

with st.sidebar:
    st.header("Summary settings")
    summary_style = st.selectbox(
        "Style",
        ("Executive brief", "Detailed", "Key takeaways"),
        help="Choose the structure and level of detail for the summary.",
    )
    target_words = st.slider(
        "Target length (words)",
        min_value=100,
        max_value=2000,
        value=400,
        step=100,
    )
    output_language = st.selectbox(
        "Output language",
        ("English", "Spanish", "French", "German", "Hindi", "Japanese", "Portuguese"),
    )
    include_action_items = st.checkbox("Include action items", value=True)

    with st.expander("Advanced"):
        chunk_size = st.slider(
            "Text chunk size",
            min_value=1000,
            max_value=8000,
            value=DEFAULT_CHUNK_SIZE,
            step=500,
            help="Larger chunks can reduce the number of Gemini requests.",
        )
        chunk_overlap = st.slider(
            "Overlap between chunks",
            min_value=0,
            max_value=min(1000, chunk_size - 1),
            value=min(DEFAULT_CHUNK_OVERLAP, chunk_size - 1),
            step=50,
            help="A small overlap helps preserve context across chunk boundaries.",
        )

    st.caption(f"Model: `{MODEL_NAME}`")
    if st.button("Clear cached results", width="stretch"):
        st.session_state.pop("document_results", None)
        st.rerun()

st.title("📄 Gemini PDF Summarizer")
st.write(
    "Upload one or more text-based PDFs and get faithful summaries powered by "
    "Google Gemini through LangChain. Long documents are automatically summarized "
    "in multiple passes."
)
st.info(
    "Your PDF text is sent to Google Gemini to create the summary. "
    "This app does not save uploaded PDFs to disk."
)

uploaded_files = st.file_uploader(
    "Choose text-based PDF files",
    type=["pdf"],
    accept_multiple_files=True,
    help=(
        f"Maximum file size: {MAX_UPLOAD_MB} MB per file. "
        "Scanned PDFs without selectable text are not supported."
    ),
)
use_sample = st.checkbox("Use bundled sample PDF", value=True)

documents = []
if uploaded_files:
    documents.extend((file.name, file.getvalue()) for file in uploaded_files)
if use_sample:
    documents.append((SAMPLE_PDF.name, SAMPLE_PDF.read_bytes()))

if not documents:
    st.caption("Choose a PDF to see its text preview and summary options.")

settings_fingerprint = (
    summary_style,
    target_words,
    output_language,
    include_action_items,
    chunk_size,
    chunk_overlap,
)
document_records = []
for file_name, pdf_bytes in documents:
    fingerprint = sha256(pdf_bytes).hexdigest()
    record = {
        "name": file_name,
        "fingerprint": fingerprint,
        "pages": [],
        "chunks": [],
        "error": None,
    }
    if len(pdf_bytes) > MAX_UPLOAD_BYTES:
        record["error"] = f"{file_name} exceeds the {MAX_UPLOAD_MB} MB per-file upload limit."
    else:
        try:
            record["pages"] = extract_pdf_pages(pdf_bytes)
            record["chunks"] = split_pdf_pages(
                record["pages"],
                chunk_size=chunk_size,
                chunk_overlap=chunk_overlap,
            )
        except ValueError as exc:
            record["error"] = f"{file_name}: {exc}"
    document_records.append(record)

if document_records:
    valid_records = [record for record in document_records if not record["error"]]
    if valid_records:
        with st.expander("Preview extracted text"):
            selected_preview = st.selectbox(
                "Document preview",
                range(len(valid_records)),
                format_func=lambda index: valid_records[index]["name"],
            )
            preview_pages = valid_records[selected_preview]["pages"][:3]
            preview = "\n\n".join(
                f"Page {page.metadata['page']}\n{page.page_content}" for page in preview_pages
            )
            st.text(preview[:6000])
            if len(valid_records[selected_preview]["pages"]) > 3 or len(preview) > 6000:
                st.caption("Preview shortened. The summary will use all extracted pages.")

    if st.button("Summarize selected PDF(s)", type="primary", disabled=not valid_records):
        api_key = get_api_key()
        if not api_key:
            st.error(
                "Gemini API key is missing. Add GEMINI_API_KEY to the local .env file "
                "or to the app secrets, then restart the app."
            )
        else:
            llm = ChatGoogleGenerativeAI(
                model=MODEL_NAME,
                google_api_key=api_key,
                temperature=DEFAULT_TEMPERATURE,
                max_retries=2,
            )
            results = st.session_state.setdefault("document_results", {})
            for record in valid_records:
                progress_bar = st.progress(0, text=f"Preparing {record['name']}...")

                def update_progress(
                    completed: int,
                    total: int,
                    name: str = record["name"],
                    bar=progress_bar,
                ):
                    bar.progress(
                        completed / total,
                        text=f"{name}: summarizing section {completed} of {total}...",
                    )

                api_call_count = {"count": 0}

                def update_api_calls(count: int, call_count=api_call_count):
                    call_count["count"] = count

                try:
                    summary = summarize_documents(
                        llm,
                        record["chunks"],
                        progress_callback=update_progress,
                        summary_style=summary_style,
                        target_words=target_words,
                        output_language=output_language,
                        include_action_items=include_action_items,
                        call_callback=update_api_calls,
                    )
                    results[record["fingerprint"]] = {
                        "summary": summary,
                        "settings": settings_fingerprint,
                        "api_calls": api_call_count["count"],
                    }
                except Exception as exc:  # SDK/network/quota failures should not crash the app.
                    detail = str(exc).replace(api_key, "***") if api_key else str(exc)
                    st.error(
                        f"Could not summarize {record['name']}. Check your API key, quota, "
                        f"and network connection. Details: {type(exc).__name__}: {detail}"
                    )
                finally:
                    progress_bar.empty()

    for record in document_records:
        if record["error"]:
            st.error(record["error"])

    st.subheader("Documents")
    results = st.session_state.get("document_results", {})
    rows = []
    for record in document_records:
        pages = record["pages"]
        full_text = "\n".join(page.page_content for page in pages)
        word_count = len(re.findall(r"\b[\w'-]+\b", full_text))
        result = results.get(record["fingerprint"], {})
        result_is_current = result.get("settings") == settings_fingerprint
        rows.append(
            {
                "File": record["name"],
                "Pages": len(pages),
                "Words": word_count,
                "Est. tokens": ceil(len(full_text) / 4) if full_text else 0,
                "Chunks": len(record["chunks"]),
                "Strategy": ("Map-reduce" if len(record["chunks"]) > 1 else "Single-pass")
                if record["chunks"]
                else "—",
                "API calls": result.get("api_calls", 0) if result_is_current else 0,
            }
        )
    st.dataframe(rows, hide_index=True, width="stretch")

    for record in document_records:
        result = results.get(record["fingerprint"], {})
        if result.get("settings") == settings_fingerprint and result.get("summary"):
            st.subheader(f"Summary: {record['name']}")
            st.markdown(result["summary"])
            st.download_button(
                "Download summary",
                data=result["summary"],
                file_name=f"{Path(record['name']).stem}-summary.txt",
                mime="text/plain",
                key=f"download-{record['fingerprint']}",
            )
