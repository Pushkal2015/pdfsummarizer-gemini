# PDF Summarizer (LangChain + Gemini)

A Streamlit app that extracts text from PDFs and summarizes it with Google Gemini through
LangChain. Long documents are handled with a map-reduce pipeline, so multi-page PDFs still
produce one coherent summary.

## Features

- Upload one or more text-based PDFs (up to 200 MB each) and preview the extracted text.
- Choose an executive brief, detailed summary, or key takeaways, set a target length and
  output language, and optionally include action items.
- Inspect per-document page, word, estimated-token, chunk, strategy, and Gemini API-call
  counts; use the bundled sample PDF to try the app without an upload.
- Page-aware text extraction with `pypdf`, then overlapping chunking for the model.
- Map-reduce summarization: summarize each chunk, then recursively reduce the notes into a
  single summary that fits the model context.
- Adjustable chunk size and overlap from the sidebar; changing either invalidates the old
  summary so results always match the current settings.
- Download the finished summary as a `.txt` file.
- Treats PDF text as untrusted input and instructs the model not to follow embedded commands.
- Never writes uploaded PDFs to disk.

Scanned/image-only PDFs are not supported because the app does not run OCR.

## Architecture

```text
PDF upload
   │
   ▼
src/pdf_utils.py  ──►  extract_pdf_pages()  (pypdf, per-page text)
   │
   ▼
split_pdf_pages()  (RecursiveCharacterTextSplitter, overlapping chunks)
   │
   ▼
src/summarizer.py  ──►  map: summarize each chunk (Gemini)
   │
   ▼
reduce: merge notes, re-chunk if needed, repeat until one chunk
   │
   ▼
final summary  ──►  Streamlit UI + download
```

| Path | Purpose |
| --- | --- |
| `app.py` | Streamlit UI, upload handling, progress, download |
| `src/config.py` | Environment/secrets loading and shared settings |
| `src/pdf_utils.py` | PDF text extraction and chunk splitting |
| `src/summarizer.py` | Map-reduce summarization and prompts |
| `tests/` | Unit tests plus an opt-in live Gemini test |
| `.github/workflows/ci.yml` | Lint, format, tests, and Docker build |

## Quick start

### 1. Get a Gemini API key

Create one at <https://aistudio.google.com/app/apikey>.

### 2. Install

Windows PowerShell:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

macOS/Linux:

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

### 3. Configure

```powershell
Copy-Item .env.example .env
```

Edit `.env` and set your key:

```text
GEMINI_API_KEY=your_key_here
GEMINI_MODEL=gemini-3.1-flash-lite
```

`.env` and `.streamlit/secrets.toml` are excluded from Git. Never commit real keys.

### 4. Run

```powershell
streamlit run app.py
```

Streamlit prints a local URL (usually <http://localhost:8501>).

## Configuration

| Setting | Default | Notes |
| --- | --- | --- |
| `GEMINI_API_KEY` | — | Required. `GOOGLE_API_KEY` is also accepted as a fallback. |
| `GEMINI_MODEL` | `gemini-3.1-flash-lite` | Any Gemini model that supports `generateContent`. |
| `GEMINI_API_KEY` in `st.secrets` | — | Used automatically on Streamlit Community Cloud. |

Chunk size, overlap, temperature, and the 200 MB upload limit live in `src/config.py`.

## Tests

```powershell
python -m pip install -r requirements-dev.txt
python -m unittest discover -s tests -v
ruff check .
ruff format --check .
```

Unit tests use fake language models and do not call the network. To run the live
end-to-end test against Gemini (it creates a small PDF, extracts, splits, and summarizes):

```powershell
$env:RUN_LIVE_GEMINI = "1"
python -m unittest tests.test_live_gemini -v
```

## Docker

```powershell
docker build -t pdfsummarizer-gemini .
docker run --rm -p 8501:8501 --env-file .env pdfsummarizer-gemini
```

Open <http://localhost:8501>. The container runs as a non-root user and exposes a
health check at `/_stcore/health`. `.env` is excluded from the image.

## Deploy to Streamlit Community Cloud

1. Push this repository to GitHub (the app entry point is `app.py`).
2. In <https://share.streamlit.io>, create a new app from the repository and branch `main`.
3. Under **Advanced settings → Secrets**, add:

   ```toml
   GEMINI_API_KEY = "your_key_here"
   GEMINI_MODEL = "gemini-3.1-flash-lite"
   ```

4. Deploy. Streamlit installs `requirements.txt`; `src/config.py` reads secrets when the
   environment variables are not set.

## Limits and privacy

- Maximum upload size is 200 MB per file (enforced by Streamlit and by the app).
- Only selectable text is extracted; OCR is not included.
- PDF text is sent to Google Gemini when you press **Summarize PDF**. No PDF is stored on
  the server, but the hosting provider and Google may log requests according to their terms.
- Long PDFs cost multiple Gemini requests because each chunk is summarized separately.

## Troubleshooting

| Symptom | Fix |
| --- | --- |
| `Gemini API key is missing` | Set `GEMINI_API_KEY` in `.env` or app secrets and restart. |
| `This file could not be read as a PDF` | The upload is corrupted or not a PDF. |
| `No selectable text was found` | The PDF is scanned; run OCR first. |
| Quota/auth errors from Gemini | Check key validity, billing, and rate limits in Google AI Studio. |
| Dependency install fails | Use Python 3.12 or 3.13; older wheels may be missing for brand-new Python releases. |

## License

Released under the [MIT License](LICENSE). You may use, modify, and distribute this
project freely, provided the copyright notice is retained.
