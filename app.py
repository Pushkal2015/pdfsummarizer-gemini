from hashlib import sha256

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

st.set_page_config(
    page_title="PDF Summarizer",
    page_icon="📄",
    layout="centered",
)

st.title("PDF Summarizer")
st.write("Upload a text-based PDF and get a concise summary powered by Google Gemini.")
st.info(
    "Your PDF text is sent to Google Gemini to create the summary. "
    "This app does not save uploaded PDFs to disk."
)

with st.sidebar:
    st.header("Summary settings")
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

uploaded_file = st.file_uploader(
    "Choose a PDF file",
    type=["pdf"],
    help=(
        f"Maximum file size: {MAX_UPLOAD_MB} MB. "
        "Scanned PDFs without selectable text are not supported."
    ),
)

if uploaded_file is None:
    st.caption("Choose a PDF to see its text preview and summary options.")
    st.stop()

pdf_bytes = uploaded_file.getvalue()
if len(pdf_bytes) > MAX_UPLOAD_BYTES:
    st.error(f"This PDF is larger than {MAX_UPLOAD_MB} MB. Please choose a smaller file.")
    st.stop()

try:
    pages = extract_pdf_pages(pdf_bytes)
except ValueError as exc:
    st.error(str(exc))
    st.stop()

st.success(f"Extracted text from {len(pages)} page(s).")
with st.expander("Preview extracted text"):
    preview = "\n\n".join(
        f"Page {page.metadata['page']}\n{page.page_content}" for page in pages[:3]
    )
    st.text(preview[:6000])
    if len(pages) > 3 or len(preview) > 6000:
        st.caption("Preview shortened. The summary will use all extracted pages.")

file_fingerprint = sha256(pdf_bytes).hexdigest()
settings_fingerprint = (chunk_size, chunk_overlap)
summary_is_current = (
    st.session_state.get("summary_file_fingerprint") == file_fingerprint
    and st.session_state.get("summary_settings_fingerprint") == settings_fingerprint
)

if st.button("Summarize PDF", type="primary", use_container_width=True):
    api_key = get_api_key()
    if not api_key:
        st.error(
            "Gemini API key is missing. Add GEMINI_API_KEY=your_key to the local .env file "
            "or to the app secrets, then restart the app."
        )
        st.stop()

    chunks = split_pdf_pages(
        pages,
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
    )
    llm = ChatGoogleGenerativeAI(
        model=MODEL_NAME,
        google_api_key=api_key,
        temperature=DEFAULT_TEMPERATURE,
        max_retries=2,
    )
    progress_bar = st.progress(0, text="Preparing the PDF...")

    def update_progress(completed: int, total: int) -> None:
        progress_bar.progress(
            completed / total,
            text=f"Summarizing section {completed} of {total}...",
        )

    try:
        summary = summarize_documents(llm, chunks, progress_callback=update_progress)
    except ValueError as exc:
        progress_bar.empty()
        st.error(f"Could not summarize this PDF: {exc}")
        st.stop()
    except Exception as exc:  # SDK/network/quota errors should not crash the app.
        progress_bar.empty()
        detail = str(exc).replace(api_key, "***") if api_key else str(exc)
        st.error(
            "Gemini could not create a summary. Check your API key, quota, and network "
            f"connection, then try again. Details: {type(exc).__name__}: {detail}"
        )
        st.stop()

    progress_bar.empty()
    st.session_state["summary"] = summary
    st.session_state["summary_file_fingerprint"] = file_fingerprint
    st.session_state["summary_settings_fingerprint"] = settings_fingerprint

if summary_is_current and st.session_state.get("summary"):
    st.subheader("Summary")
    st.markdown(st.session_state["summary"])
    st.download_button(
        "Download summary",
        data=st.session_state["summary"],
        file_name=f"{uploaded_file.name.rsplit('.', 1)[0]}-summary.txt",
        mime="text/plain",
        use_container_width=True,
    )
elif st.session_state.get("summary_file_fingerprint") == file_fingerprint:
    st.session_state.pop("summary", None)
    st.session_state.pop("summary_file_fingerprint", None)
    st.session_state.pop("summary_settings_fingerprint", None)
