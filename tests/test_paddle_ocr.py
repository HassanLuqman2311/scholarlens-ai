from io import BytesIO

from reportlab.pdfgen import canvas

from src.ingestion import MultiDocumentProcessor


def _make_mixed_pdf(path):
    buffer = BytesIO()
    pdf = canvas.Canvas(buffer)
    pdf.drawString(72, 720, "This page already has plenty of selectable text for native extraction.")
    pdf.showPage()
    pdf.showPage()  # Image-only/scanned page: no selectable text.
    pdf.save()
    path.write_bytes(buffer.getvalue())


def test_paddle_ocr_only_runs_on_empty_pdf_pages(tmp_path):
    pdf_path = tmp_path / "mixed.pdf"
    _make_mixed_pdf(pdf_path)
    calls = []

    def fake_ocr(path, page_index):
        calls.append(page_index)
        return "OCR recovered text from the scanned page."

    processor = MultiDocumentProcessor(ocr_reader=fake_ocr)
    chunks, registry = processor.process_multiple_files([str(pdf_path)])

    assert calls == [1]
    assert any("plenty of selectable text" in chunk["text"] for chunk in chunks)
    assert any("OCR recovered text" in chunk["text"] for chunk in chunks)
    assert registry["mixed.pdf"]["ocr"]["pages_attempted"] == 1
    assert registry["mixed.pdf"]["ocr"]["pages_recognized"] == 1
    assert registry["mixed.pdf"]["ocr"]["skipped_pages"] == 1


def test_ocr_page_limit_bounds_work(tmp_path, monkeypatch):
    pdf_path = tmp_path / "many_blank_pages.pdf"
    buffer = BytesIO()
    pdf = canvas.Canvas(buffer)
    for _ in range(3):
        pdf.showPage()
    pdf.save()
    pdf_path.write_bytes(buffer.getvalue())
    monkeypatch.setenv("SCHOLARLENS_MAX_OCR_PAGES_PER_PDF", "1")
    calls = []

    processor = MultiDocumentProcessor(ocr_reader=lambda path, page_index: calls.append(page_index) or "")
    _, registry = processor.process_multiple_files([str(pdf_path)])

    assert calls == [0]
    assert registry["many_blank_pages.pdf"]["ocr"]["candidate_pages"] == 3
    assert registry["many_blank_pages.pdf"]["ocr"]["pages_skipped_by_limit"] == 2
