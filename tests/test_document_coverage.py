from src.hybrid_store import HybridSearchEngine
from src.rag_pipeline import ScholarLensPipeline


def _engine_with_chunks(counts_by_doc):
    engine = object.__new__(HybridSearchEngine)
    engine.indexed_chunks = []
    global_id = 0
    for doc_name, count in counts_by_doc.items():
        for index in range(count):
            engine.indexed_chunks.append({
                "chunk_id": f"{doc_name}-{index}",
                "doc_name": doc_name,
                "global_id": global_id,
                "page": index + 1,
                "text": f"Evidence from {doc_name}, section {index + 1}",
            })
            global_id += 1
    return engine


def test_document_coverage_returns_every_chunk_when_corpus_fits_limit():
    engine = _engine_with_chunks({"paper.pdf": 4, "notes.docx": 3})

    chunks, coverage = engine.document_coverage_search(max_chunks=10)

    assert len(chunks) == 7
    assert coverage == {
        "total_chunks": 7, "documents_total": 2, "selected_chunks": 7,
        "documents_covered": 2, "full_coverage": True,
    }


def test_document_coverage_samples_across_pages_and_documents_for_large_corpus():
    engine = _engine_with_chunks({"large.pdf": 20, "small.pdf": 2})

    chunks, coverage = engine.document_coverage_search(max_chunks=8)

    assert len(chunks) == 8
    assert coverage == {
        "total_chunks": 22, "documents_total": 2, "selected_chunks": 8,
        "documents_covered": 2, "full_coverage": False,
    }
    assert {chunk["doc_name"] for chunk in chunks} == {"large.pdf", "small.pdf"}
    large_pages = [chunk["page"] for chunk in chunks if chunk["doc_name"] == "large.pdf"]
    assert large_pages[0] < large_pages[-1]


def test_document_coverage_respects_single_document_filter():
    engine = _engine_with_chunks({"first.pdf": 3, "second.pdf": 5})

    chunks, coverage = engine.document_coverage_search(doc_filter="second.pdf", max_chunks=10)

    assert len(chunks) == 5
    assert all(chunk["doc_name"] == "second.pdf" for chunk in chunks)
    assert coverage["full_coverage"] is True


def test_model_unavailable_fallback_labels_chunks_as_excerpts_not_a_summary():
    pipeline = object.__new__(ScholarLensPipeline)
    pipeline.mode = "local"
    pipeline.generator = None
    pipeline.gemini_client = None
    pipeline.last_generation_status = "not_run"
    pipeline.last_generation_error = None
    pipeline.grade_relevance = lambda query, chunks: (True, 0.4, "evidence found")
    chunks = [{
        "doc_name": "paper.pdf", "source_location": "Page 1",
        "text": "The experiment studies scheduling.",
    }]

    answer, _, rejected, _ = pipeline.generate_grounded_answer("What is the main idea?", chunks)

    assert not rejected
    assert pipeline.last_generation_status == "evidence_fallback"
    assert "no model-generated synthesis" in answer
    assert "retrieved excerpts rather than a complete synthesized answer" in answer


def test_overview_query_uses_document_context_without_query_term_gate():
    class FakeModels:
        def generate_content(self, **kwargs):
            return type("Response", (), {"text": "The document explains scheduling. [Doc: paper.pdf, Page 1]"})()

    pipeline = object.__new__(ScholarLensPipeline)
    pipeline.mode = "cloud"
    pipeline.gemini_client = type("Client", (), {"models": FakeModels()})()
    pipeline.gemini_model_name = "test-model"
    pipeline.generator = None
    pipeline.last_generation_status = "not_run"
    pipeline.last_generation_error = None
    pipeline.grade_relevance = lambda *args: (_ for _ in ()).throw(AssertionError("overview should use document scope"))
    chunks = [{"doc_name": "paper.pdf", "source_location": "Page 1", "text": "The document explains scheduling."}]

    answer, used_sources, rejected, confidence = pipeline.generate_grounded_answer(
        "What is the main idea?", chunks, is_document_overview=True
    )

    assert "scheduling" in answer
    assert used_sources == chunks
    assert rejected is False
    assert confidence == 0.0
    assert pipeline.last_generation_status == "gemini"
