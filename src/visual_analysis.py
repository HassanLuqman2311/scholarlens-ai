"""Automatic visual-content extraction for uploaded research files."""

from io import BytesIO
import re
from typing import Dict, List, Tuple

from pypdf import PdfReader


MAX_PDF_BYTES = 50 * 1024 * 1024
MAX_PDF_PAGES = 1000
DEFAULT_VISION_MODEL = "gemini-3.8-flash"
DEFAULT_LOCAL_VISION_MODEL = "qwen3-vl:2b-instruct"


def _gemini_client(api_key: str):
    if not api_key:
        raise ValueError("A Gemini API key is required to analyze images and diagrams.")
    try:
        from google import genai
    except ImportError as exc:
        raise ImportError("Install the project's `google-genai` dependency for visual analysis.") from exc
    return genai.Client(api_key=api_key)


def _describe_image(client, image_bytes: bytes, mime_type: str, prompt: str, model_name: str) -> str:
    from google.genai import types

    image_part = types.Part.from_bytes(data=image_bytes, mime_type=mime_type)
    response = client.models.generate_content(model=model_name, contents=[prompt, image_part])
    return (getattr(response, "text", None) or "").strip()


def _describe_image_local(image_bytes: bytes, prompt: str, model_name: str) -> str:
    """Run vision analysis through the local Ollama service."""
    try:
        from ollama import Client
    except ImportError as exc:
        raise ImportError("Install the `ollama` Python package (`pip install ollama`).") from exc
    try:
        response = Client(host="http://localhost:11434").chat(
            model=model_name,
            messages=[{"role": "user", "content": prompt, "images": [image_bytes]}],
        )
    except Exception as exc:
        message = str(exc)
        if "connect" in message.lower() or "refused" in message.lower():
            raise RuntimeError("Ollama is not running at http://localhost:11434. Start Ollama and pull the vision model.") from exc
        raise
    return (response.message.content or "").strip()


def _describe_for_backend(image_bytes: bytes, mime_type: str, prompt: str, api_key: str,
                          model_name: str, backend: str) -> str:
    if backend == "ollama":
        return _describe_image_local(image_bytes, prompt, model_name)
    return _describe_image(_gemini_client(api_key), image_bytes, mime_type, prompt, model_name)


def _vision_chunk(doc_name: str, location: str, description: str, chunk_id: str, page: int, global_id: int) -> Dict:
    text = f"Visual content in {doc_name}, {location}:\n{description.strip()}"
    return {
        "chunk_id": chunk_id,
        "text": text,
        "doc_name": doc_name,
        "doc_label": doc_name,
        "page": page,
        "source_location": location,
        "sub_idx": 0,
        "global_id": global_id,
        "char_length": len(text),
        "content_type": "visual_description",
    }


def _render_pdf_page(document, page_number: int, scale: float = 1.8) -> bytes:
    import pymupdf as fitz

    page = document.load_page(page_number - 1)
    max_dimension = max(page.rect.width, page.rect.height)
    render_scale = min(scale, 4096 / max_dimension) if max_dimension else scale
    pixmap = page.get_pixmap(matrix=fitz.Matrix(render_scale, render_scale), alpha=False)
    return pixmap.tobytes("png")


def analyze_pdf_visuals(
    pdf_bytes: bytes,
    doc_name: str,
    api_key: str,
    global_id_start: int = 0,
    model_name: str = DEFAULT_VISION_MODEL,
    backend: str = "gemini",
) -> Tuple[List[Dict], int, List[str]]:
    """Find figure-bearing/scanned pages and add vision descriptions as RAG chunks."""
    if not pdf_bytes:
        raise ValueError("The PDF is empty.")
    if len(pdf_bytes) > MAX_PDF_BYTES:
        raise ValueError("PDF exceeds the 50 MB visual-analysis limit.")

    try:
        import pymupdf as fitz
    except ImportError as exc:
        raise ImportError("Install PyMuPDF (`pip install pymupdf`) for automatic PDF visual analysis.") from exc

    reader = PdfReader(BytesIO(pdf_bytes))
    page_count = len(reader.pages)
    if page_count > MAX_PDF_PAGES:
        raise ValueError(f"PDF has {page_count} pages; the visual-analysis limit is {MAX_PDF_PAGES}.")

    if backend not in {"gemini", "ollama"}:
        raise ValueError("Vision backend must be 'gemini' or 'ollama'.")
    if backend == "gemini":
        _gemini_client(api_key)
    pdf_doc = fitz.open(stream=pdf_bytes, filetype="pdf")
    visual_chunks: List[Dict] = []
    candidate_pages = 0
    errors: List[str] = []
    caption_pattern = re.compile(r"\b(?:fig(?:ure)?|chart|diagram|scheme)\s*\d*\b", re.IGNORECASE)
    try:
        for page_index in range(page_count):
            page_no = page_index + 1
            page = pdf_doc.load_page(page_index)
            page_text = (reader.pages[page_index].extract_text() or "").strip()
            # Raster images cover photos/scans; vector drawings and captions catch
            # diagrams and plots that are not stored as embedded bitmap images.
            has_visual = bool(page.get_images(full=True)) or bool(page.get_drawings()) or bool(caption_pattern.search(page_text))
            if not has_visual:
                continue
            candidate_pages += 1
            image_bytes = _render_pdf_page(pdf_doc, page_no)
            prompt = f"""This is page {page_no} of an academic document. Extract the page's meaningful visual information for later text search.
Describe each visible figure, chart, table, or diagram. Include its figure number if visible, purpose, labels, axes, values that are clearly legible, arrows, stages, and relationships. Transcribe important text embedded in graphics. If selectable text below is empty, also transcribe the page's readable text so scanned pages remain searchable.
Do not guess unreadable details. Return concise factual prose. If the page has no meaningful visual content, return exactly NO_VISUAL_CONTENT.

Selectable page text:
{page_text[:10000] or '[No selectable text found]'}
"""
            try:
                description = _describe_for_backend(image_bytes, "image/png", prompt, api_key, model_name, backend)
                if description and "NO_VISUAL_CONTENT" not in description.upper():
                    visual_chunks.append(_vision_chunk(
                        doc_name=doc_name,
                        location=f"Page {page_no}",
                        description=description,
                        chunk_id=f"{doc_name}_visual_p{page_no}",
                        page=page_no,
                        global_id=global_id_start + len(visual_chunks),
                    ))
            except Exception as exc:
                errors.append(f"Page {page_no}: {exc}")
    finally:
        pdf_doc.close()
    return visual_chunks, candidate_pages, errors


def analyze_docx_images(
    docx_bytes: bytes,
    doc_name: str,
    api_key: str,
    context_text: str = "",
    global_id_start: int = 0,
    model_name: str = DEFAULT_VISION_MODEL,
    backend: str = "gemini",
) -> Tuple[List[Dict], int, List[str]]:
    """Describe inline images in a DOCX and attach the descriptions to RAG chunks."""
    try:
        from docx import Document
    except ImportError as exc:
        raise ImportError("Install `python-docx` to inspect images in Word files.") from exc

    doc = Document(BytesIO(docx_bytes))
    if backend not in {"gemini", "ollama"}:
        raise ValueError("Vision backend must be 'gemini' or 'ollama'.")
    if backend == "gemini":
        _gemini_client(api_key)
    visual_chunks: List[Dict] = []
    errors: List[str] = []
    image_count = 0
    for image_number, shape in enumerate(doc.inline_shapes, start=1):
        try:
            blip = shape._inline.graphic.graphicData.pic.blipFill.blip
            image_part = doc.part.related_parts[blip.embed]
            image_bytes = image_part.blob
            mime_type = getattr(image_part, "content_type", "image/png")
            if not mime_type.startswith("image/"):
                continue
            image_count += 1
            prompt = f"""Describe this figure/image from the Word document {doc_name} for academic question answering.
Transcribe visible labels and explain visible components, relationships, axes, arrows, and stages. Use nearby document text for context, but do not invent unreadable details. State uncertainty.

Document text context:
{context_text[:8000] or '[No text context available]'}
"""
            description = _describe_for_backend(image_bytes, mime_type, prompt, api_key, model_name, backend)
            if description:
                visual_chunks.append(_vision_chunk(
                    doc_name=doc_name,
                    location=f"Embedded image {image_number}",
                    description=description,
                    chunk_id=f"{doc_name}_visual_img{image_number}",
                    # DOCX image order does not reveal a printed page number.
                    page=0,
                    global_id=global_id_start + len(visual_chunks),
                ))
        except Exception as exc:
            errors.append(f"Embedded image {image_number}: {exc}")
    return visual_chunks, image_count, errors


def analyze_image_file(
    image_bytes: bytes,
    doc_name: str,
    mime_type: str,
    api_key: str,
    global_id: int = 0,
    model_name: str = DEFAULT_VISION_MODEL,
    backend: str = "gemini",
) -> Dict:
    """Analyze a directly uploaded image and return a searchable RAG chunk."""
    description = _describe_for_backend(
        image_bytes,
        mime_type,
        f"Describe this image for document question answering. Transcribe readable text, labels, values, arrows, and relationships. Do not guess unreadable details. Cite it as an image in {doc_name}.",
        api_key,
        model_name,
        backend,
    )
    if not description:
        raise RuntimeError("Vision model returned no description for the image.")
    return _vision_chunk(doc_name, "Image 1", description, f"{doc_name}_visual_img1", 1, global_id)
