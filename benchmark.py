"""
ScholarLens AI - Academic Benchmark & Ablation Study Suite

Measures, on a labelled query set:
1. Retrieval ablation: Dense only vs. BM25 only vs. Hybrid RRF
   (Precision@1, Hit@3, Precision@3, MRR, Context Recall@k, latency)
2. Guardrail: how well the relevance gate rejects out-of-scope queries
   while letting in-scope queries through
3. (optional, --generate) Answer quality of a no-guardrail dense baseline vs.
   ScholarLens (hybrid + guardrail), scored with src/ragas_evaluator.py

Results are written to reports/benchmark_results.json, which generate_charts.py
turns into the thesis figures. Every number in those figures comes from this run.

Usage:
    python benchmark.py                                  # sample paper + sample queries
    python benchmark.py --docs papers/ --queries my_queries.json
    python benchmark.py --generate local --model Qwen/Qwen2.5-1.5B-Instruct
    python benchmark.py --generate cloud                 # needs GEMINI_API_KEY env var

Query file format (see data/samples/sample_queries.json):
    {"in_scope": [{"query": "...",
                   "evidence": ["phrase found in a relevant chunk", ...],
                   "facts": [["fact 1", "alternative wording"], ["fact 2"]]}],   # optional
     "out_of_scope": ["question the corpus cannot answer", ...]}

    evidence - a retrieved chunk counts as relevant if it contains ANY of these phrases
               (used for Precision@1, Hit@3, Precision@3, MRR).
    facts    - everything a complete answer needs; each fact is a list of alternative
               phrasings. Context Recall@k = share of facts present in the top-k chunks
               handed to the generator. Defaults to one fact: any evidence phrase.

Precision@1 equals Hit@1 here: with binary relevance, the top-1 result is either relevant or not.
"""

import argparse
import hashlib
import json
import os
import sys
import time
from datetime import datetime
from typing import Any, Dict, List

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from src.ingestion import MultiDocumentProcessor
from src.hybrid_store import HybridSearchEngine, SEARCH_MODES
from src.rag_pipeline import RELEVANCE_THRESHOLDS, assess_relevance

RESULTS_PATH = "./reports/benchmark_results.json"
DEFAULT_DOCS = ["./data/samples/sample_paper.pdf"]
DEFAULT_QUERIES = "./data/samples/sample_queries.json"
SUPPORTED_EXTS = {".pdf", ".docx", ".txt", ".md", ".csv"}
EVAL_DEPTH = 10  # ranks considered for MRR


def _norm(text: str) -> str:
    return " ".join(text.lower().split())


def is_relevant(chunk: Dict[str, Any], evidence: List[str]) -> bool:
    text = _norm(chunk["text"])
    return any(_norm(e) in text for e in evidence)


def query_facts(q: Dict[str, Any]) -> List[List[str]]:
    """Facts a complete answer needs, each as a list of alternative phrasings."""
    facts = q.get("facts")
    if not facts:
        return [list(q["evidence"])]
    return [[f] if isinstance(f, str) else list(f) for f in facts]


def context_recall(chunks: List[Dict[str, Any]], facts: List[List[str]]) -> float:
    """Share of required facts that appear in at least one of the given chunks."""
    return sum(any(is_relevant(c, alts) for c in chunks) for alts in facts) / len(facts)


def collect_docs(paths: List[str]) -> List[str]:
    files = []
    for p in paths:
        if os.path.isdir(p):
            for name in sorted(os.listdir(p)):
                if os.path.splitext(name)[1].lower() in SUPPORTED_EXTS:
                    files.append(os.path.join(p, name))
        elif os.path.isfile(p):
            files.append(p)
        else:
            raise FileNotFoundError(f"Document path not found: {p}")
    if not files:
        raise FileNotFoundError(f"No supported documents found in: {paths}")
    return files


def load_queries(path: str) -> Dict[str, Any]:
    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)
    in_scope = data.get("in_scope", [])
    out_scope = data.get("out_of_scope", [])
    if not in_scope:
        raise ValueError(f"{path} has no 'in_scope' queries.")
    for q in in_scope:
        if not q.get("query") or not q.get("evidence"):
            raise ValueError(f"Each in_scope entry needs 'query' and 'evidence': {q}")
        if "facts" in q and not isinstance(q["facts"], list):
            raise ValueError(f"'facts' must be a list of phrases or phrase lists: {q}")
    return {"in_scope": in_scope, "out_of_scope": out_scope}


def corpus_signature(doc_paths: List[str], queries_path: str) -> str:
    h = hashlib.sha1()
    for p in sorted(doc_paths):
        h.update(os.path.basename(p).encode())
        h.update(str(os.path.getsize(p)).encode())
    with open(queries_path, "rb") as f:
        h.update(f.read())
    return h.hexdigest()


def check_evidence_coverage(chunks: List[Dict[str, Any]], in_scope: List[Dict[str, Any]]) -> List[str]:
    """Queries whose evidence or facts appear in no chunk can never be fully scored."""
    return [q["query"] for q in in_scope
            if not any(is_relevant(c, q["evidence"]) for c in chunks)
            or context_recall(chunks, query_facts(q)) < 1.0]


def run_retrieval_ablation(
    engine: HybridSearchEngine, in_scope: List[Dict[str, Any]], top_k: int
) -> Dict[str, Any]:
    results = {}
    for mode in SEARCH_MODES:
        engine.hybrid_search(in_scope[0]["query"], top_k=EVAL_DEPTH, mode=mode)  # warm-up, not timed
        p1, hit3, prec3, rr, recall, lat = [], [], [], [], [], []
        for q in in_scope:
            t0 = time.perf_counter()
            ranked = engine.hybrid_search(q["query"], top_k=EVAL_DEPTH, mode=mode)
            lat.append((time.perf_counter() - t0) * 1000)

            flags = [is_relevant(c, q["evidence"]) for c in ranked]
            first = next((i for i, f in enumerate(flags) if f), None)
            p1.append(first == 0)
            hit3.append(first is not None and first < 3)
            prec3.append(sum(flags[:3]) / 3)
            rr.append(1.0 / (first + 1) if first is not None else 0.0)
            recall.append(context_recall(ranked[:top_k], query_facts(q)))

        results[mode] = {
            "precision@1": round(100 * float(np.mean(p1)), 1),
            "hit@3": round(100 * float(np.mean(hit3)), 1),
            "precision@3": round(100 * float(np.mean(prec3)), 1),
            "mrr": round(100 * float(np.mean(rr)), 1),
            "context_recall": round(100 * float(np.mean(recall)), 1),
            "latency_ms": round(float(np.mean(lat)), 1),
        }
    return results


def run_guardrail_eval(
    engine: HybridSearchEngine, queries: Dict[str, Any], top_k: int, threshold: float
) -> Dict[str, Any]:
    per_query = []
    for q in queries["in_scope"]:
        gate = assess_relevance(engine.hybrid_search(q["query"], top_k=top_k), threshold)
        per_query.append({"query": q["query"], "in_scope": True, "best_score": gate["best_score"],
                          "lexical_overlap": gate["lexical_overlap"], "passed": gate["passed"],
                          "reason": gate["reason"]})
    for text in queries["out_of_scope"]:
        gate = assess_relevance(engine.hybrid_search(text, top_k=top_k), threshold)
        per_query.append({"query": text, "in_scope": False, "best_score": gate["best_score"],
                          "lexical_overlap": gate["lexical_overlap"], "passed": gate["passed"],
                          "reason": gate["reason"]})

    in_rows = [r for r in per_query if r["in_scope"]]
    out_rows = [r for r in per_query if not r["in_scope"]]
    return {
        "threshold": threshold,
        "signal": engine.dense_backend,
        "in_scope_total": len(in_rows),
        "in_scope_accepted": sum(r["passed"] for r in in_rows),
        "out_of_scope_total": len(out_rows),
        "out_of_scope_rejected": sum(not r["passed"] for r in out_rows),
        "min_in_scope_score": min((r["best_score"] for r in in_rows), default=None),
        "max_out_of_scope_score": max((r["best_score"] for r in out_rows), default=None),
        "per_query": per_query,
    }


def run_generation_eval(
    engine: HybridSearchEngine, queries: Dict[str, Any], args, threshold: float
) -> Dict[str, Any]:
    from src.rag_pipeline import ScholarLensPipeline
    from src.ragas_evaluator import AcademicRagasEvaluator

    pipeline = ScholarLensPipeline(
        mode=args.generate,
        local_model_name=args.model,
        gemini_api_key=os.environ.get("GEMINI_API_KEY"),
        relevance_threshold=threshold,
    )
    if args.generate == "cloud":
        label = "Gemini 1.5 Flash (cloud)"
    elif pipeline.generator is not None:
        label = args.model
    else:
        label = "Extractive (no LLM)"
        if args.generate == "local":
            print("[!] Local model could not be loaded - falling back to extractive answers.")
        print("[!] Extractive answers quote the retrieved text verbatim, so faithfulness is "
              "trivially high. Use --generate local or cloud for a meaningful Figure 2.")

    evaluator = AcademicRagasEvaluator()
    configs = {
        "baseline": {"mode": "dense", "guardrail": False},
        "scholarlens": {"mode": "hybrid", "guardrail": True},
    }
    out = {}
    for name, cfg in configs.items():
        scores, lat, rejected = [], [], 0
        for q in queries["in_scope"]:
            t0 = time.perf_counter()
            chunks = engine.hybrid_search(q["query"], top_k=args.top_k, mode=cfg["mode"])
            answer, used, was_rejected = pipeline.generate_grounded_answer(
                q["query"], chunks, use_guardrail=cfg["guardrail"]
            )
            lat.append(time.perf_counter() - t0)
            if was_rejected:
                rejected += 1  # a refused in-scope question is reported, not scored
                continue
            scores.append(evaluator.evaluate_turn(q["query"], answer, used))

        def avg(key):
            return round(float(np.mean([s[key] for s in scores])), 1) if scores else None

        out[name] = {
            "faithfulness": avg("faithfulness"),
            "answer_relevance": avg("answer_relevance"),
            "context_precision": avg("context_precision"),
            "answered": len(scores),
            "refused_in_scope": rejected,
            "latency_s": round(float(np.mean(lat)), 2),
        }

    device = "cloud API" if args.generate == "cloud" else pipeline.device_desc
    print(f"[*] Generator: {label} on {device}")
    return {"label": label, "device": device,
            "generated_at": datetime.now().isoformat(timespec="seconds"), **out}


def print_report(results: Dict[str, Any]) -> None:
    print("\n" + "=" * 78)
    print("RETRIEVAL ABLATION  ({} in-scope queries)".format(results["queries"]["in_scope"]))
    print("-" * 78)
    recall_col = f"CtxRec@{results['retrieval_k']}"
    print(f"{'Mode':<10}{'Prec@1':>9}{'Hit@3':>9}{'Prec@3':>9}{'MRR':>9}{recall_col:>11}{'Latency':>12}")
    for mode, m in results["retrieval"].items():
        print(f"{mode:<10}{m['precision@1']:>8.1f}%{m['hit@3']:>8.1f}%{m['precision@3']:>8.1f}%"
              f"{m['mrr']:>8.1f}%{m['context_recall']:>10.1f}%{m['latency_ms']:>9.1f} ms")

    g = results["guardrail"]
    print("\nGUARDRAIL  (cosine threshold {:.2f} on best {} similarity, plus exact-term rule)".format(
        g["threshold"], g["signal"]))
    print("-" * 78)
    print(f"Out-of-scope rejected : {g['out_of_scope_rejected']}/{g['out_of_scope_total']}")
    print(f"In-scope accepted     : {g['in_scope_accepted']}/{g['in_scope_total']}")
    lexical_passes = [r["query"] for r in g["per_query"] if r.get("reason") == "exact-term match"]
    if lexical_passes:
        print(f"Passed via exact-term rule: {lexical_passes}")
    if g["min_in_scope_score"] is not None and g["max_out_of_scope_score"] is not None:
        print(f"Lowest in-scope score : {g['min_in_scope_score']:.3f}")
        print(f"Highest off-topic     : {g['max_out_of_scope_score']:.3f}")
        if g["max_out_of_scope_score"] < g["min_in_scope_score"]:
            print("  -> cosine alone separates the query sets: any threshold between these two works.")
        else:
            print("  -> cosine alone does not separate the query sets.")
        if (g["in_scope_accepted"] == g["in_scope_total"]
                and g["out_of_scope_rejected"] == g["out_of_scope_total"]):
            print("  -> the combined gate (cosine + exact-term rule) classified every query correctly.")

    for label, run in results.get("generation_runs", {}).items():
        print(f"\nANSWER QUALITY  ({label})")
        print("-" * 78)
        print(f"{'Config':<14}{'Faithful':>10}{'Relevance':>11}{'CtxPrec':>10}{'Answered':>10}{'Latency':>10}")
        for name in ("baseline", "scholarlens"):
            r = run[name]
            fmt = lambda v: f"{v:>9.1f}%" if v is not None else f"{'n/a':>10}"
            print(f"{name:<14}{fmt(r['faithfulness'])}{fmt(r['answer_relevance']):>11}"
                  f"{fmt(r['context_precision'])}{r['answered']:>10}{r['latency_s']:>9.2f}s")
    print("=" * 78)


def main():
    parser = argparse.ArgumentParser(description="ScholarLens AI benchmark & ablation study")
    parser.add_argument("--docs", nargs="+", default=DEFAULT_DOCS,
                        help="Document files and/or folders to index")
    parser.add_argument("--queries", default=DEFAULT_QUERIES, help="Labelled query JSON file")
    parser.add_argument("--generate", choices=["none", "local", "cloud", "extractive"], default="none",
                        help="Also generate answers and score them (slow with a local LLM)")
    parser.add_argument("--model", default="Qwen/Qwen2.5-1.5B-Instruct",
                        help="Local Hugging Face model for --generate local")
    parser.add_argument("--threshold", type=float, default=None,
                        help="Guardrail similarity threshold (default: backend default)")
    parser.add_argument("--top-k", type=int, default=4, help="Chunks passed to the generator")
    args = parser.parse_args()

    print("=" * 78)
    print("SCHOLARLENS AI - BENCHMARK & ABLATION STUDY")
    print("=" * 78)

    doc_paths = collect_docs(args.docs)
    queries = load_queries(args.queries)

    print(f"\n[1/4] Ingesting {len(doc_paths)} document(s)...")
    processor = MultiDocumentProcessor(chunk_size=700, chunk_overlap=150)
    chunks, registry = processor.process_multiple_files(doc_paths)
    print(f"      {sum(d['pages'] for d in registry.values())} pages -> {len(chunks)} chunks")

    uncovered = check_evidence_coverage(chunks, queries["in_scope"])
    for q in uncovered:
        print(f"[!] No chunk contains the evidence for: {q!r} (it will always count as a miss)")

    print("\n[2/4] Building hybrid index...")
    engine = HybridSearchEngine(persist_dir="./data/benchmark_chroma")
    engine.index_corpus(chunks)
    threshold = args.threshold if args.threshold is not None else RELEVANCE_THRESHOLDS[engine.dense_backend]
    print(f"      Dense backend: {engine.dense_backend} ({engine.model_name})")

    print("\n[3/4] Retrieval ablation and guardrail evaluation...")
    signature = corpus_signature(doc_paths, args.queries)
    results = {
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "corpus": sorted(registry.keys()),
        "corpus_signature": signature,
        "n_chunks": len(chunks),
        "embedding_model": engine.model_name if engine.dense_backend == "embedding" else "TF-IDF",
        "queries": {"file": args.queries, "in_scope": len(queries["in_scope"]),
                    "out_of_scope": len(queries["out_of_scope"])},
        "retrieval_k": args.top_k,
        "retrieval": run_retrieval_ablation(engine, queries["in_scope"], args.top_k),
        "guardrail": run_guardrail_eval(engine, queries, args.top_k, threshold),
        "generation_runs": {},
    }

    # Keep earlier generation runs (other models) if they used the same corpus and queries.
    if os.path.exists(RESULTS_PATH):
        try:
            with open(RESULTS_PATH, "r", encoding="utf-8") as f:
                previous = json.load(f)
            if previous.get("corpus_signature") == signature:
                results["generation_runs"] = previous.get("generation_runs", {})
            elif previous.get("generation_runs"):
                print("[*] Corpus or queries changed - earlier generation runs were discarded.")
        except (json.JSONDecodeError, OSError):
            print(f"[*] Could not read previous {RESULTS_PATH}; starting fresh.")

    if args.generate != "none":
        print(f"\n[4/4] Generating and scoring answers ({args.generate})...")
        run = run_generation_eval(engine, queries, args, threshold)
        results["generation_runs"][run["label"]] = run
    else:
        print("\n[4/4] Answer generation skipped (use --generate local|cloud to include it).")

    os.makedirs(os.path.dirname(RESULTS_PATH), exist_ok=True)
    with open(RESULTS_PATH, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)

    print_report(results)
    print(f"\n[+] Results saved to {RESULTS_PATH}. Run `python generate_charts.py` to plot them.\n")


if __name__ == "__main__":
    main()
