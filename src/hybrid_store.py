import os
import re
from typing import List, Dict, Any, Optional
import numpy as np

try:
    import chromadb
    from chromadb.utils import embedding_functions
    HAS_CHROMADB = True
except ImportError:
    HAS_CHROMADB = False

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from rank_bm25 import BM25Okapi

STOPWORDS = {
    "what", "when", "where", "which", "who", "whom", "whose", "why", "how",
    "the", "a", "an", "and", "or", "but", "in", "on", "at", "to", "for", "of",
    "with", "by", "is", "are", "was", "were", "be", "been", "being", "have",
    "has", "had", "do", "does", "did", "can", "could", "should", "would",
    "this", "that", "these", "those", "it", "its", "as", "from", "into",
    "about", "over", "after", "before", "between", "under", "above"
}


class HybridSearchEngine:
    """
    Multi-Document Hybrid Search Engine with Absolute Relevance Metric Tracking.
    Combines Dense Vector Retrieval with Sparse Lexical Retrieval (BM25 Okapi)
    using Reciprocal Rank Fusion (RRF).
    
    Filters stopword pollution in sparse retrieval and calculates substantive
    content-term overlap so the hallucination guardrail can make deterministic,
    grounded rejection decisions.
    """

    def __init__(
        self,
        persist_dir: str = "./data/chroma_db",
        model_name: Optional[str] = None
    ):
        self.persist_dir = persist_dir
        os.makedirs(self.persist_dir, exist_ok=True)

        self.custom_trained_path = "./models/custom_scholarlens_embedder"
        custom_model_ready = os.path.isfile(os.path.join(self.custom_trained_path, "modules.json"))
        if model_name:
            self.model_name = model_name
        elif custom_model_ready:
            self.model_name = self.custom_trained_path
            print(f"[+] Loaded CUSTOM TRAINED student embedding weights from: {self.custom_trained_path}")
        else:
            self.model_name = "all-MiniLM-L6-v2"

        self.client = None
        self.collection = None
        self.tfidf_vectorizer = None
        self.tfidf_matrix = None

        if HAS_CHROMADB:
            try:
                self.client = chromadb.PersistentClient(path=self.persist_dir)
                self.emb_fn = embedding_functions.SentenceTransformerEmbeddingFunction(
                    model_name=self.model_name
                )
                self.collection = self.client.get_or_create_collection(
                    name="scholarlens_corpus",
                    embedding_function=self.emb_fn,
                    metadata={"hnsw:space": "cosine"}
                )
            except Exception as e:
                print(f"[*] ChromaDB initialized in fallback mode: {e}")
                self.client = None
                self.collection = None

        self.bm25: Optional[BM25Okapi] = None
        self.indexed_chunks: List[Dict[str, Any]] = []
        self.chunk_id_map: Dict[str, Dict[str, Any]] = {}
        self.indexed_docs: List[str] = []

    def reset(self):
        if self.client and self.collection:
            try:
                self.client.delete_collection("scholarlens_corpus")
            except Exception:
                pass
            self.collection = self.client.get_or_create_collection(
                name="scholarlens_corpus",
                embedding_function=self.emb_fn,
                metadata={"hnsw:space": "cosine"}
            )
        self.bm25 = None
        self.tfidf_vectorizer = None
        self.tfidf_matrix = None
        self.indexed_chunks.clear()
        self.chunk_id_map.clear()
        self.indexed_docs.clear()

    def index_corpus(self, chunks: List[Dict[str, Any]]):
        self.reset()
        if not chunks:
            return
        self.indexed_chunks = chunks
        self.chunk_id_map = {c["chunk_id"]: c for c in chunks}
        self.indexed_docs = sorted(list(set(c["doc_name"] for c in chunks)))

        # 1. Dense Indexing (ChromaDB or TF-IDF Vector Space)
        if self.collection:
            ids = [c["chunk_id"] for c in chunks]
            documents = [c["text"] for c in chunks]
            metadatas = [
                {
                    "doc_name": str(c["doc_name"]),
                    "page": int(c["page"]),
                    "global_id": int(c["global_id"])
                }
                for c in chunks
            ]
            batch_size = 64
            for i in range(0, len(ids), batch_size):
                self.collection.add(
                    ids=ids[i:i + batch_size],
                    documents=documents[i:i + batch_size],
                    metadatas=metadatas[i:i + batch_size]
                )
        else:
            corpus_texts = [c["text"] for c in chunks]
            self.tfidf_vectorizer = TfidfVectorizer(ngram_range=(1, 2), max_features=10000)
            self.tfidf_matrix = self.tfidf_vectorizer.fit_transform(corpus_texts)

        # 2. Sparse Indexing (BM25 Okapi with Content-Term Tokenization)
        tokenized_corpus = [self._tokenize(c["text"], remove_stopwords=True) for c in chunks]
        self.bm25 = BM25Okapi(tokenized_corpus)

    def _tokenize(self, text: str, remove_stopwords: bool = False) -> List[str]:
        words = re.findall(r"\b[a-zA-Z0-9_\-]{2,}\b", text.lower())
        if remove_stopwords:
            return [w for w in words if w not in STOPWORDS]
        return words

    def hybrid_search(
        self,
        query: str,
        top_k: int = 4,
        doc_filter: Optional[str] = None,
        rrf_k: int = 60,
        candidate_pool: int = 15
    ) -> List[Dict[str, Any]]:
        if not self.indexed_chunks or self.bm25 is None or top_k <= 0 or candidate_pool <= 0:
            return []
        if rrf_k < 0:
            raise ValueError("rrf_k must be non-negative")
        content_query_tokens = self._tokenize(query, remove_stopwords=True)
        content_terms_set = set(content_query_tokens)
        dense_hits = self.dense_search(query, top_k=candidate_pool, doc_filter=doc_filter)
        sparse_hits = self.sparse_search(query, top_k=candidate_pool, doc_filter=doc_filter)
        if not dense_hits and not sparse_hits:
            return []

        # Reciprocal Rank Fusion over independently ranked channels.
        rrf_scores: Dict[str, float] = {}
        dense_ranks: Dict[str, int] = {}
        sparse_ranks: Dict[str, int] = {}
        dense_sim_map: Dict[str, float] = {}
        bm25_score_map: Dict[str, float] = {}

        for rank, hit in enumerate(dense_hits):
            cid = hit["chunk_id"]
            dense_ranks[cid] = rank + 1
            dense_sim_map[cid] = hit["dense_similarity"]
            rrf_scores[cid] = rrf_scores.get(cid, 0.0) + (1.0 / (rrf_k + rank + 1))

        for rank, hit in enumerate(sparse_hits):
            cid = hit["chunk_id"]
            sparse_ranks[cid] = rank + 1
            bm25_score_map[cid] = hit["bm25_score"]
            rrf_scores[cid] = rrf_scores.get(cid, 0.0) + (1.0 / (rrf_k + rank + 1))

        # Sort candidate pool by RRF score
        sorted_cids = sorted(rrf_scores.keys(), key=lambda cid: rrf_scores[cid], reverse=True)[:top_k]

        results = []
        for cid in sorted_cids:
            chunk = self.chunk_id_map[cid].copy()
            chunk_content_tokens = set(self._tokenize(chunk["text"], remove_stopwords=True))
            matched_terms = content_terms_set.intersection(chunk_content_tokens)
            overlap_ratio = len(matched_terms) / len(content_terms_set) if content_terms_set else 0.0

            chunk["rrf_score"] = float(rrf_scores[cid])
            chunk["dense_rank"] = dense_ranks.get(cid, -1)
            chunk["sparse_rank"] = sparse_ranks.get(cid, -1)
            chunk["dense_similarity"] = round(dense_sim_map.get(cid, 0.0), 4)
            chunk["bm25_score"] = round(bm25_score_map.get(cid, 0.0), 4)
            chunk["query_overlap_ratio"] = round(overlap_ratio, 4)
            chunk["matched_terms"] = sorted(list(matched_terms))
            results.append(chunk)

        return results

    def document_coverage_search(
        self,
        doc_filter: Optional[str] = None,
        max_chunks: int = 30,
    ) -> tuple[List[Dict[str, Any]], Dict[str, Any]]:
        """Return full document context when small, otherwise evenly sampled coverage.

        This is intended for broad overview questions. Targeted questions should
        continue to use hybrid_search so their context stays focused.
        """
        if max_chunks <= 0:
            raise ValueError("max_chunks must be positive")
        grouped: Dict[str, List[Dict[str, Any]]] = {}
        for chunk in self.indexed_chunks:
            if doc_filter is None or chunk.get("doc_name") == doc_filter:
                grouped.setdefault(str(chunk.get("doc_name", "")), []).append(chunk)
        for chunks in grouped.values():
            chunks.sort(key=lambda item: (item.get("global_id", 0), item.get("page", 0)))

        total = sum(len(chunks) for chunks in grouped.values())
        coverage_base = {
            "total_chunks": total,
            "documents_total": len(grouped),
        }
        if total <= max_chunks:
            selected = [chunk.copy() for chunks in grouped.values() for chunk in chunks]
            selected.sort(key=lambda item: (item.get("global_id", 0), item.get("doc_name", "")))
            return selected, {
                **coverage_base,
                "selected_chunks": total,
                "documents_covered": len(grouped),
                "full_coverage": True,
            }

        names = sorted(grouped)
        quotas = {name: 1 for name in names[:max_chunks]}
        while sum(quotas.values()) < max_chunks:
            eligible = [name for name in names if quotas.get(name, 0) < len(grouped[name])]
            if not eligible:
                break
            name = max(eligible, key=lambda key: len(grouped[key]) / (quotas.get(key, 0) + 1))
            quotas[name] = quotas.get(name, 0) + 1

        selected = []
        for name, chunks in grouped.items():
            quota = quotas.get(name, 0)
            if not quota:
                continue
            indices = [min(len(chunks) - 1, int((i + 0.5) * len(chunks) / quota)) for i in range(quota)]
            selected.extend(chunks[index].copy() for index in indices)
        selected.sort(key=lambda item: (item.get("global_id", 0), item.get("doc_name", "")))
        return selected, {
            **coverage_base,
            "selected_chunks": len(selected),
            "documents_covered": len({item.get("doc_name") for item in selected}),
            "full_coverage": False,
        }

    def dense_search(
        self,
        query: str,
        top_k: int = 4,
        doc_filter: Optional[str] = None
    ) -> List[Dict[str, Any]]:
        """Return the dense channel's own ranked results with absolute similarity."""
        valid_indices = [
            idx for idx, chunk in enumerate(self.indexed_chunks)
            if doc_filter is None or chunk["doc_name"] == doc_filter
        ]
        if not valid_indices or top_k <= 0:
            return []
        limit = min(top_k, len(valid_indices))
        if self.collection:
            where_filter = {"doc_name": doc_filter} if doc_filter else None
            response = self.collection.query(
                query_texts=[query], n_results=limit, where=where_filter,
                include=["distances"]
            )
            ids = response.get("ids", [[]])[0]
            distances = response.get("distances", [[]])[0]
            scored_ids = [(cid, max(0.0, min(1.0, 1.0 - float(distance))))
                          for cid, distance in zip(ids, distances)]
        elif self.tfidf_vectorizer is not None and self.tfidf_matrix is not None:
            query_vector = self.tfidf_vectorizer.transform([query])
            similarities = cosine_similarity(query_vector, self.tfidf_matrix)[0]
            ranked_indices = sorted(valid_indices, key=lambda idx: float(similarities[idx]), reverse=True)[:limit]
            scored_ids = [
                (self.indexed_chunks[idx]["chunk_id"], float(similarities[idx]))
                for idx in ranked_indices
            ]
        else:
            return []

        results = []
        for rank, (chunk_id, similarity) in enumerate(scored_ids, start=1):
            if chunk_id not in self.chunk_id_map:
                continue
            hit = self.chunk_id_map[chunk_id].copy()
            hit["dense_rank"] = rank
            hit["dense_similarity"] = round(similarity, 4)
            results.append(hit)
        return results

    def sparse_search(
        self,
        query: str,
        top_k: int = 4,
        doc_filter: Optional[str] = None
    ) -> List[Dict[str, Any]]:
        """Return the BM25 channel's own ranked results."""
        if self.bm25 is None or top_k <= 0:
            return []
        valid_indices = [
            idx for idx, chunk in enumerate(self.indexed_chunks)
            if doc_filter is None or chunk["doc_name"] == doc_filter
        ]
        if not valid_indices:
            return []
        tokens = self._tokenize(query, remove_stopwords=True)
        scores = self.bm25.get_scores(tokens) if tokens else np.zeros(len(self.indexed_chunks))
        ranked_indices = sorted(valid_indices, key=lambda idx: float(scores[idx]), reverse=True)[:min(top_k, len(valid_indices))]
        results = []
        for rank, idx in enumerate(ranked_indices, start=1):
            hit = self.indexed_chunks[idx].copy()
            hit["sparse_rank"] = rank
            hit["bm25_score"] = round(float(scores[idx]), 4)
            results.append(hit)
        return results
