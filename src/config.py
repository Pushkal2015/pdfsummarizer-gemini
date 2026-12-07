import os
from pathlib import Path

from dotenv import load_dotenv

PROJECT_ROOT = Path(__file__).resolve().parents[1]
load_dotenv(PROJECT_ROOT / ".env")

DEFAULT_MODEL_NAME = "gemini-3.1-flash-lite"
MAX_UPLOAD_MB = 200
MAX_UPLOAD_BYTES = MAX_UPLOAD_MB * 1024 * 1024
DEFAULT_CHUNK_SIZE = 4000
DEFAULT_CHUNK_OVERLAP = 400
DEFAULT_TEMPERATURE = 0.2


def _secret(name: str) -> str | None:
    """Read a value from Streamlit secrets when running on Streamlit Cloud."""
    try:
        import streamlit as st

        value = st.secrets[name]
    except Exception:
        return None
    return str(value).strip() or None


def _setting(name: str) -> str | None:
    value = os.getenv(name)
    if value and value.strip():
        return value.strip()
    return _secret(name)


def get_api_key() -> str | None:
    return _setting("GEMINI_API_KEY") or _setting("GOOGLE_API_KEY")


def get_model_name() -> str:
    return _setting("GEMINI_MODEL") or DEFAULT_MODEL_NAME


# Resolved once at import time so the UI can display it.
MODEL_NAME = get_model_name()
