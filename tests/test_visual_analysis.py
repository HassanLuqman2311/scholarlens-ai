from io import BytesIO

import pytest
from reportlab.pdfgen import canvas

import src.visual_analysis as visual_analysis


def test_vision_chunk_preserves_source_provenance():
    chunk = visual_analysis._vision_chunk(
        doc_name="paper.pdf",
        location="Page 4",
        description="A three-step workflow with arrows.",
        chunk_id="paper_visual_p4",
        page=4,
        global_id=12,
    )

    assert chunk["doc_name"] == "paper.pdf"
    assert chunk["source_location"] == "Page 4"
    assert chunk["page"] == 4
    assert chunk["content_type"] == "visual_description"
    assert "three-step workflow" in chunk["text"]
    assert chunk["char_length"] == len(chunk["text"])


def test_pdf_visual_metrics_report_model_latency(monkeypatch):
    pdf_buffer = BytesIO()
    pdf = canvas.Canvas(pdf_buffer)
    pdf.line(72, 700, 220, 700)
    pdf.save()
    monkeypatch.setattr(
        visual_analysis,
        "_describe_for_backend",
        lambda *args, **kwargs: "A line diagram.",
    )
    metrics = {}
    chunks, pages, errors = visual_analysis.analyze_pdf_visuals(
        pdf_buffer.getvalue(), "metrics.pdf", api_key="", backend="ollama", metrics=metrics
    )

    assert len(chunks) == 1
    assert pages == 1
    assert errors == []
    assert metrics["descriptions_created"] == 1
    assert metrics["model_request_seconds"] >= 0
    assert metrics["total_seconds"] >= metrics["model_request_seconds"]


def test_pdf_visual_cache_avoids_repeated_model_request(monkeypatch):
    pdf_buffer = BytesIO()
    pdf = canvas.Canvas(pdf_buffer)
    pdf.line(72, 700, 220, 700)
    pdf.save()
    calls = []

    def fake_describe(*args, **kwargs):
        calls.append(1)
        return "A cached flow diagram."

    monkeypatch.setattr(visual_analysis, "_describe_for_backend", fake_describe)
    cache = {}
    first_metrics, second_metrics = {}, {}
    visual_analysis.analyze_pdf_visuals(
        pdf_buffer.getvalue(), "cache.pdf", api_key="", backend="ollama",
        visual_cache=cache, metrics=first_metrics,
    )
    visual_analysis.analyze_pdf_visuals(
        pdf_buffer.getvalue(), "cache.pdf", api_key="", backend="ollama",
        visual_cache=cache, metrics=second_metrics,
    )

    assert len(calls) == 1
    assert first_metrics["cache_hits"] == 0
    assert second_metrics["cache_hits"] == 1
    assert second_metrics["model_request_seconds"] == 0


def test_pdf_vector_diagram_is_analyzed_without_external_model(monkeypatch):
    pdf_buffer = BytesIO()
    pdf = canvas.Canvas(pdf_buffer)
    pdf.drawString(72, 720, "System diagram")
    pdf.line(72, 700, 220, 700)
    pdf.line(220, 700, 220, 650)
    pdf.save()

    def fake_describe(image_bytes, mime_type, prompt, api_key, model_name, backend):
        assert image_bytes
        assert mime_type == "image/png"
        assert backend == "ollama"
        return "A system diagram showing connected stages."

    monkeypatch.setattr(visual_analysis, "_describe_for_backend", fake_describe)
    chunks, candidate_pages, errors = visual_analysis.analyze_pdf_visuals(
        pdf_buffer.getvalue(),
        "diagram.pdf",
        api_key="",
        backend="ollama",
    )

    assert candidate_pages == 1
    assert errors == []
    assert len(chunks) == 1
    assert chunks[0]["source_location"] == "Page 1"
    assert chunks[0]["content_type"] == "visual_description"
    assert "connected stages" in chunks[0]["text"]


def test_pdf_visual_analysis_rejects_empty_input():
    with pytest.raises(ValueError, match="empty"):
        visual_analysis.analyze_pdf_visuals(b"", "empty.pdf", api_key="", backend="ollama")


def test_pdf_visual_analysis_enforces_size_limit(monkeypatch):
    monkeypatch.setattr(visual_analysis, "MAX_PDF_BYTES", 3)

    with pytest.raises(ValueError, match="50 MB"):
        visual_analysis.analyze_pdf_visuals(b"1234", "large.pdf", api_key="", backend="ollama")


def test_docx_image_does_not_claim_an_unknown_page(monkeypatch):
    from docx import Document
    from PIL import Image

    image_buffer = BytesIO()
    Image.new("RGB", (8, 8), color="white").save(image_buffer, format="PNG")
    image_buffer.seek(0)

    document = Document()
    document.add_picture(image_buffer)
    docx_buffer = BytesIO()
    document.save(docx_buffer)

    monkeypatch.setattr(
        visual_analysis,
        "_describe_for_backend",
        lambda *args, **kwargs: "A simple embedded diagram.",
    )
    chunks, images_seen, errors = visual_analysis.analyze_docx_images(
        docx_buffer.getvalue(),
        "notes.docx",
        api_key="",
        backend="ollama",
    )

    assert images_seen == 1
    assert errors == []
    assert len(chunks) == 1
    assert chunks[0]["source_location"] == "Embedded image 1"
    assert chunks[0]["page"] == 0
