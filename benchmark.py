"""
ScholarLens AI - Empirical Academic Benchmark & Ablation Study Suite
Evaluates real retrieval pipelines on benchmark academic documents:
1. Dense Retrieval Only (Vector / TF-IDF)
2. Sparse Retrieval Only (BM25)
3. Hybrid Reciprocal Rank Fusion (RRF)
4. Self-Reflective Hallucination Guardrail Validation

Measures actual retrieval keyword-hit@1 and latency on a small labeled sample,
plus guardrail classification metrics, then writes results for diagnostic plots.
"""

import os
import sys
import time
import json
from typing import List, Dict, Any
import numpy as np

# Ensure project root in sys.path
sys.path.insert(0, os.path.abspath(os.path.dirname(__file__)))

from src.ingestion import MultiDocumentProcessor
from src.hybrid_store import HybridSearchEngine
from src.rag_pipeline import ScholarLensPipeline

REPORTS_DIR = "./reports"
BENCHMARK_OUTPUT_FILE = os.path.join(REPORTS_DIR, "benchmark_results.json")
os.makedirs(REPORTS_DIR, exist_ok=True)


BENCHMARK_SUITE = [
    {
        "id": "q1",
        "query": "What is the primary objective of ScholarLens hybrid retrieval?",
        "expected_terms": ["dual-retrieval", "hybrid", "bm25", "dense", "vector"],
        "is_relevant": True
    },
    {
        "id": "q2",
        "query": "How is Reciprocal Rank Fusion calculated mathematically?",
        "expected_terms": ["rrf", "rank", "summing", "constant"],
        "is_relevant": True
    },
    {
        "id": "q3",
        "query": "What is the self-reflective relevance grader threshold?",
        "expected_terms": ["threshold", "theta", "0.015", "guardrail", "halted"],
        "is_relevant": True
    },
    {
        "id": "q4",
        "query": "Why does pure dense retrieval suffer from lexical blindness?",
        "expected_terms": ["compression", "alphanumeric", "identifiers", "bi-encoder"],
        "is_relevant": True
    },
    {
        "id": "q5",
        "query": "What is the capital city of Australia?",
        "expected_terms": ["canberra", "australia"],
        "is_relevant": False  # Must be rejected by the guardrail
    },
    {
        "id": "q6",
        "query": "Quantum nuclear propulsion mechanisms in naval submarines",
        "expected_terms": ["submarine", "propulsion", "reactor"],
        "is_relevant": False  # Must be rejected by the guardrail
    }
]


def run_benchmark(sample_file_path: str = "./data/samples/sample_paper.pdf"):
    print("=" * 75)
    print("🔬 SCHOLARLENS AI - EMPIRICAL ABLATION BENCHMARK RUNNER")
    print("=" * 75)

    if not os.path.exists(sample_file_path):
        print(f"[-] Target benchmark document not found at {sample_file_path}")
        return None

    # 1. Ingestion Phase
    print(f"\n[1/4] Ingesting Corpus: {sample_file_path}...")
    t0 = time.perf_counter()
    processor = MultiDocumentProcessor(chunk_size=700, chunk_overlap=150)
    chunks, registry = processor.process_multiple_files([sample_file_path])
    ingest_time = round(time.perf_counter() - t0, 3)
    print(f"      Ingested {len(chunks)} chunks across {len(registry)} document(s) in {ingest_time}s.")

    # 2. Indexing Phase
    print("\n[2/4] Initializing Dual-Index Hybrid Search Engine...")
    engine = HybridSearchEngine(persist_dir="./data/benchmark_chroma")
    engine.index_corpus(chunks)
    pipeline = ScholarLensPipeline(mode="local")
    print("      Hybrid engine successfully initialized.")

    # 3. Execution & Measurement Phase
    print("\n[3/4] Executing Benchmark Queries & Measuring Actual Metrics:\n")
    print(f"{'Query ID':<10} | {'Type':<10} | {'Dense Top-1':<12} | {'BM25 Top-1':<12} | {'RRF Top-1':<12} | {'Guardrail':<10} | {'Latency'}")
    print("-" * 85)

    results_log = []
    dense_latencies = []
    bm25_latencies = []
    hybrid_latencies = []

    dense_hits = 0
    bm25_hits = 0
    hybrid_hits = 0
    guardrail_correct = 0
    total_relevant = sum(1 for b in BENCHMARK_SUITE if b["is_relevant"])
    true_positive = false_positive = true_negative = false_negative = 0

    for b in BENCHMARK_SUITE:
        q = b["query"]
        expected = b["expected_terms"]
        is_rel = b["is_relevant"]

        # Measure each retriever's own top result, then the fused result.
        t_start = time.perf_counter()
        dense_results = engine.dense_search(q, top_k=1)
        dense_ms = round((time.perf_counter() - t_start) * 1000, 2)
        t_start = time.perf_counter()
        sparse_results = engine.sparse_search(q, top_k=1)
        sparse_ms = round((time.perf_counter() - t_start) * 1000, 2)
        t_start = time.perf_counter()
        retrieved = engine.hybrid_search(q, top_k=3)
        hybrid_ms = round((time.perf_counter() - t_start) * 1000, 2)
        dense_latencies.append(dense_ms)
        bm25_latencies.append(sparse_ms)
        hybrid_latencies.append(hybrid_ms)

        dense_top = dense_results[0] if dense_results else {}
        sparse_top = sparse_results[0] if sparse_results else {}
        hybrid_top = retrieved[0] if retrieved else {}
        dense_rank = dense_top.get("dense_rank", -1)
        sparse_rank = sparse_top.get("sparse_rank", -1)
        dense_id = dense_top.get("chunk_id", "None")
        sparse_id = sparse_top.get("chunk_id", "None")
        hybrid_id = hybrid_top.get("chunk_id", "None")

        # Guardrail check
        is_accepted, conf, reason = pipeline.grade_relevance(q, retrieved)

        # Hit evaluation
        def has_term(text, terms):
            t = text.lower()
            return any(term.lower() in t for term in terms)

        hit_hybrid = bool(is_rel and hybrid_top and has_term(hybrid_top.get("text", ""), expected))
        hit_dense = bool(is_rel and dense_top and has_term(dense_top.get("text", ""), expected))
        hit_bm25 = bool(is_rel and sparse_top and has_term(sparse_top.get("text", ""), expected))

        if hit_hybrid:
            hybrid_hits += 1
        if hit_dense:
            dense_hits += 1
        if hit_bm25:
            bm25_hits += 1

        # Guardrail accuracy
        guardrail_passed = (is_rel and is_accepted) or (not is_rel and not is_accepted)
        if guardrail_passed:
            guardrail_correct += 1
        if is_rel and is_accepted:
            true_positive += 1
        elif is_rel:
            false_negative += 1
        elif is_accepted:
            false_positive += 1
        else:
            true_negative += 1

        guardrail_status = "PASSED" if is_accepted else "REJECTED"
        q_type = "Relevant" if is_rel else "Noise"

        print(f"{b['id']:<10} | {q_type:<10} | Dense {dense_id[:8]:<8} | BM25 {sparse_id[:8]:<8} | RRF {hybrid_id[:8]:<8} | {guardrail_status:<10} | {hybrid_ms}ms")

        results_log.append({
            "query_id": b["id"],
            "query": q,
            "is_relevant": is_rel,
            "dense_latency_ms": dense_ms,
            "sparse_latency_ms": sparse_ms,
            "hybrid_latency_ms": hybrid_ms,
            "latency_ms": hybrid_ms,
            "dense_top_chunk_id": dense_id,
            "sparse_top_chunk_id": sparse_id,
            "hybrid_top_chunk_id": hybrid_id,
            "dense_keyword_hit": bool(hit_dense),
            "sparse_keyword_hit": bool(hit_bm25),
            "hybrid_keyword_hit": bool(hit_hybrid),
            "guardrail_status": guardrail_status,
            "guardrail_correct": guardrail_passed,
            "confidence": conf
        })

    # Summary Metrics
    dense_precision = round((dense_hits / total_relevant) * 100, 1) if total_relevant else 0.0
    bm25_precision = round((bm25_hits / total_relevant) * 100, 1) if total_relevant else 0.0
    hybrid_precision = round((hybrid_hits / total_relevant) * 100, 1) if total_relevant else 0.0
    guardrail_accuracy = round((guardrail_correct / len(BENCHMARK_SUITE)) * 100, 1)
    avg_latency = round(float(np.mean(hybrid_latencies)), 2)
    guardrail_precision = round(true_positive / max(1, true_positive + false_positive) * 100, 1)
    guardrail_recall = round(true_positive / max(1, true_positive + false_negative) * 100, 1)
    guardrail_f1 = round(2 * guardrail_precision * guardrail_recall / max(1, guardrail_precision + guardrail_recall), 1)

    print("-" * 85)
    print(f"\n[4/4] Empirical Metrics Summary:")
    print(f"      • Dense keyword hit@1  : {dense_precision}%")
    print(f"      • BM25 keyword hit@1   : {bm25_precision}%")
    print(f"      • Hybrid keyword hit@1 : {hybrid_precision}%")
    print(f"      • Guardrail Accuracy   : {guardrail_accuracy}% ({guardrail_correct}/{len(BENCHMARK_SUITE)} correct decisions)")
    print(f"      • Mean Query Latency   : {avg_latency} ms")

    benchmark_data = {
        "schema_version": 2,
        "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
        "corpus_file": sample_file_path,
        "total_chunks": len(chunks),
        "total_queries": len(BENCHMARK_SUITE),
        "metric_definition": "A retriever keyword hit@1 means any declared expected term appears in its top passage. Guardrail scores use the hand-labeled relevant/noise queries. This small benchmark is diagnostic, not a general quality estimate.",
        "metrics": {
            "dense_keyword_hit_at_1": dense_precision,
            "sparse_keyword_hit_at_1": bm25_precision,
            "hybrid_keyword_hit_at_1": hybrid_precision,
            "guardrail_accuracy": guardrail_accuracy,
            "guardrail_precision": guardrail_precision,
            "guardrail_recall": guardrail_recall,
            "guardrail_f1": guardrail_f1,
            "dense_mean_latency_ms": round(float(np.mean(dense_latencies)), 2),
            "sparse_mean_latency_ms": round(float(np.mean(bm25_latencies)), 2),
            "hybrid_mean_latency_ms": avg_latency,
            "hybrid_min_latency_ms": round(float(np.min(hybrid_latencies)), 2),
            "hybrid_p50_latency_ms": round(float(np.percentile(hybrid_latencies, 50)), 2),
            "hybrid_p95_latency_ms": round(float(np.percentile(hybrid_latencies, 95)), 2),
            "mean_latency_ms": avg_latency,
            "guardrail_confusion": {"true_positive": true_positive, "false_positive": false_positive, "true_negative": true_negative, "false_negative": false_negative}
        },
        "query_details": results_log
    }

    with open(BENCHMARK_OUTPUT_FILE, "w", encoding="utf-8") as f:
        json.dump(benchmark_data, f, indent=2)

    print(f"\n[+] Real empirical benchmark results saved to: {BENCHMARK_OUTPUT_FILE}")
    print("=" * 75 + "\n")
    return benchmark_data


if __name__ == "__main__":
    target_file = sys.argv[1] if len(sys.argv) > 1 else "./data/samples/sample_paper.pdf"
    run_benchmark(target_file)
