"""Optional, lazy-loaded PaddleX OCR helpers for image-only PDF pages.

Install requirements-ocr.txt to enable this backend. Core app imports stay
lightweight when PaddleOCR is not installed.
"""
from __future__ import annotations

import json
import os
import tempfile
from functools import lru_cache
from typing import Any, Dict, List


class PaddleOCRUnavailable(ImportError):
    """Raised when the optional PaddleOCR runtime is not installed."""


@lru_cache(maxsize=1)
def get_ocr_pipeline():
    """Build the OCR pipeline once, selecting an available device safely."""
    try:
        import paddle
        from paddlex import create_pipeline
    except ImportError as exc:
        raise PaddleOCRUnavailable(
            'PaddleOCR is optional. Install it with "pip install -r requirements-ocr.txt".'
        ) from exc

    requested_device = os.getenv("SCHOLARLENS_OCR_DEVICE", "auto").strip().lower()
    if requested_device == "auto":
        try:
            has_cuda = paddle.is_compiled_with_cuda() and paddle.device.cuda.device_count() > 0
        except Exception:
            has_cuda = False
        device = "gpu:0" if has_cuda else "cpu"
    else:
        device = requested_device or "cpu"
    return create_pipeline(pipeline="OCR", device=device)


def _result_payload(result: Any) -> Dict[str, Any]:
    payload = getattr(result, "json", None)
    if callable(payload):
        payload = payload()
    if payload is None and isinstance(result, dict):
        payload = result
    if isinstance(payload, str):
        payload = json.loads(payload)
    if not isinstance(payload, dict):
        return {}
    nested = payload.get("res")
    return nested if isinstance(nested, dict) else payload


def _recognized_text(result: Any) -> str:
    payload = _result_payload(result)
    texts = payload.get("rec_texts", [])
    scores = payload.get("rec_scores", [])
    if not isinstance(texts, list):
        return ""
    accepted = []
    for index, value in enumerate(texts):
        text = str(value).strip()
        if not text:
            continue
        try:
            score = float(scores[index]) if index < len(scores) else 1.0
        except (TypeError, ValueError):
            score = 1.0
        if score >= 0.25:
            accepted.append(text)
    return "\n".join(accepted)


def recognize_pdf_page(pdf_path: str, page_number: int, pipeline=None) -> str:
    """Render one zero-based PDF page and return recognized text."""
    try:
        import fitz
    except ImportError as exc:
        raise RuntimeError("PyMuPDF is required to render PDF pages for OCR.") from exc

    pipeline = pipeline or get_ocr_pipeline()
    with fitz.open(pdf_path) as pdf:
        page = pdf.load_page(page_number)
        pixmap = page.get_pixmap(matrix=fitz.Matrix(2, 2), alpha=False)
        image_bytes = pixmap.tobytes("png")

    # Close the image before PaddleX opens it. This also works on Windows,
    # where another process cannot reopen an active NamedTemporaryFile.
    with tempfile.TemporaryDirectory(prefix="scholarlens-ocr-") as temp_dir:
        image_path = os.path.join(temp_dir, "page.png")
        with open(image_path, "wb") as image_file:
            image_file.write(image_bytes)
        output = pipeline.predict(
            input=image_path,
            use_doc_orientation_classify=False,
            use_doc_unwarping=False,
            use_textline_orientation=False,
        )
        return "\n".join(
            text for text in (_recognized_text(item) for item in output) if text
        ).strip()
