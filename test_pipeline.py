"""
ScholarLens AI - Automated Unit & Integration Test Suite
Rigorous test runner with explicit programmatic assertions:
1. Multi-format Ingestion & page extraction
2. Context-preserving recursive chunking & lineage
3. BM25 content-token indexing & rank calculation
4. Reciprocal Rank Fusion mathematical consistency
5. Self-reflective guardrail rejection of out-of-domain queries
"""

import os
import sys
import time

# Ensure project root in sys.path
sys.path.insert(0, os.path.abspath(os.path.dirname(__file__)))

from src.ingestion import MultiDocumentProcessor
from src.hybrid_store import HybridSearchEngine
from src.rag_pipeline import ScholarLensPipeline


def run_pipeline_tests(persist_dir="./data/test_chroma"):
    print("=" * 70)
    print("🔬 SCHOLARLENS AI - AUTOMATED VERIFICATION TEST SUITE")
    print("=" * 70)

    sample_pdf = os.path.join(os.path.dirname(__file__), "data", "samples", "sample_paper.pdf")
    assert os.path.exists(sample_pdf), f"FATAL: Benchmark file missing at {sample_pdf}"

    # TEST 1: Ingestion & Provenance Lineage
    print("\n[TEST 1/5] Ingestion & Provenance Verification...")
    processor = MultiDocumentProcessor(chunk_size=700, chunk_overlap=150)
    pages = processor.extract_from_file(sample_pdf, doc_label="sample_paper.pdf")
    
    assert len(pages) == 3, f"Expected 3 pages in sample_paper.pdf, got {len(pages)}"
    assert all("doc_name" in p and "page" in p and len(p["text"]) > 100 for p in pages), "Page metadata corrupted"
    assert pages[0]["doc_name"] == "sample_paper.pdf", "Provenance label did not match original filename"
    print(f"  ✅ Extracted {len(pages)} pages with verified lineage.")

    # TEST 2: Recursive Chunking
    print("\n[TEST 2/5] Context-Preserving Chunking...")
    chunks, registry = processor.process_multiple_files([sample_pdf], doc_labels=["sample_paper.pdf"])
    
    assert len(chunks) >= 6, f"Expected at least 6 overlapping chunks, got {len(chunks)}"
    assert "sample_paper.pdf" in registry, "Corpus registry missing sample document"
    assert all(c["doc_name"] == "sample_paper.pdf" for c in chunks), "Chunk doc_name contains temporary filename"
    assert all("chunk_id" in c and "char_length" in c for c in chunks), "Chunk schema incomplete"
    print(f"  ✅ Generated {len(chunks)} chunks with clean filenames.")

    # TEST 3: Hybrid Search Engine & RRF Rank Monotonicity
    print("\n[TEST 3/5] Hybrid Engine & RRF Rank Monotonicity...")
    engine = HybridSearchEngine(persist_dir=persist_dir)
    engine.index_corpus(chunks)

    rel_query = "What is the formula for Reciprocal Rank Fusion RRF?"
    results = engine.hybrid_search(rel_query, top_k=4)

    assert len(results) > 0, "Hybrid search returned empty results"
    # Verify RRF scores are monotonically non-increasing
    rrf_scores = [c["rrf_score"] for c in results]
    assert all(rrf_scores[i] >= rrf_scores[i+1] for i in range(len(rrf_scores)-1)), "RRF score ordering violated"
    assert results[0]["bm25_score"] > 0, "BM25 score failed to match relevant technical keywords"
    assert len(results[0]["matched_terms"]) > 0, "No query content terms matched in top chunk"
    print(f"  ✅ Top chunk: {results[0]['chunk_id']} (RRF: {results[0]['rrf_score']:.4f}, BM25: {results[0]['bm25_score']:.2f})")
    print(f"  ✅ Matched substantive terms: {results[0]['matched_terms']}")

    # TEST 4: Guardrail Acceptance of In-Domain Query
    print("\n[TEST 4/5] Guardrail Acceptance of Legitimate Technical Query...")
    pipeline = ScholarLensPipeline(mode="local")
    is_accepted, conf, reason = pipeline.grade_relevance(rel_query, results)

    assert is_accepted is True, f"Guardrail incorrectly rejected legitimate query: {reason}"
    assert conf >= 0.25, f"Confidence score unexpectedly low for relevant query: {conf}"
    print(f"  ✅ Legitimate query accepted (Confidence: {conf*100:.1f}%)")

    # TEST 5: Guardrail Rejection of Out-of-Domain Noise
    print("\n[TEST 5/5] Guardrail Rejection of Out-of-Domain Noise...")
    noise_query = "What is the capital city of Australia?"
    noise_results = engine.hybrid_search(noise_query, top_k=3)
    
    noise_accepted, noise_conf, noise_reason = pipeline.grade_relevance(noise_query, noise_results)
    
    assert noise_accepted is False, (
        f"CRITICAL FAILURE: Guardrail accepted out-of-domain query '{noise_query}'! "
        f"Reason: {noise_reason}, Conf: {noise_conf}"
    )
    print(f"  ✅ Out-of-domain query successfully BLOCKED by guardrail.")
    print(f"     Diagnostic: {noise_reason}")

    print("\n" + "=" * 70)
    print("🎉 ALL 5 RIGOROUS ASSERTION TESTS PASSED SUCCESSFULLY!")
    print("=" * 70 + "\n")
    return True


if __name__ == "__main__":
    run_pipeline_tests()


def test_pipeline_suite(tmp_path):
    """Run the integration suite against a disposable vector-store directory."""
    assert run_pipeline_tests(persist_dir=str(tmp_path / "chroma")) is True
