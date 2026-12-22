"""Read text from an uploaded PDF, DOCX, TXT or MD file, keeping paragraph breaks."""

import os
import tempfile
from pathlib import Path

from src.ai_detector.scanner import load_docx
from src.ingestion import MultiDocumentProcessor

SUPPORTED_TYPES = ["pdf", "docx", "txt", "md"]
MAX_UPLOAD_BYTES = 10 * 1024 * 1024


def extract_text(name: str, data: bytes) -> str:
    suffix = os.path.splitext(name)[1].lower()
    if suffix.lstrip(".") not in SUPPORTED_TYPES:
        raise ValueError(f"Unsupported file type: {suffix or '(no extension)'}")
    if len(data) > MAX_UPLOAD_BYTES:
        raise ValueError("File exceeds the 10 MB limit for this check")
    if suffix in (".txt", ".md"):
        return data.decode("utf-8-sig", errors="replace")

    with tempfile.TemporaryDirectory() as folder:
        path = Path(folder) / f"upload{suffix}"
        path.write_bytes(data)
        if suffix == ".docx":
            return load_docx(path)[0]
        pages = MultiDocumentProcessor().extract_from_pdf(str(path), name)
        return "\n\n".join(page["text"] for page in pages)
