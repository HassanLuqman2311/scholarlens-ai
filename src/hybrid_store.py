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

from sklearn.feature_extraction.text import TfidfVectorizer, ENGLISH_STOP_WORDS
from sklearn.metrics.pairwise import cosine_similarity
from rank_bm25 import BM25Okapi


SEARCH_MODES = ("hybrid", "dense", "sparse")

# A token is a run of word characters (letters, digits, underscore - Unicode-aware, so
# Greek symbols count) optionally joined by - . @ : keeps 'rank_m', 'recall@3',
# 'all-minilm-l6-v2' and '0.015' whole.
_TOKEN_RE = re.compile(r"\w+(?:[-.@]\w+)*")
_TOKEN_PART_RE = re.compile(r"[-.@_]")


def tokenize(text: str) -> List[str]:
    """
    Lexical tokenizer for BM25 and the guardrail's overlap check.
    Compound identifiers are kept whole AND split into their parts, so both
    'rank_m' and 'rank' match. One-letter tokens are kept (formula variables
    such as k, d, m); English stop words are dropped so 'what / is / the'
    never counts as evidence.
    """
    tokens: List[str] = []
    for tok in _TOKEN_RE.findall(text.lower()):
        tokens.append(tok)
        parts = [p for p in _TOKEN_PART_RE.split(tok) if p]
        if len(parts) > 1:
            tokens.extend(parts)
    return [t for t in tokens if t not in ENGLISH_STOP_WORDS]


class HybridSearchEngine:
    """
    Multi-Document Hybrid Search Engine.
    Primary: ChromaDB (Dense all-MiniLM-L6-v2) + BM25 Okapi with Reciprocal Rank Fusion.
    Fallback: TF-IDF Vector Space + BM25 Okapi with Reciprocal Rank Fusion (runs anywhere with zero dependencies).

    Every result carries, besides its RRF score (which only encodes rank positions),
    an absolute query-chunk relevance signal:
      - dense_score: cosine similarity between query and chunk (embedding or TF-IDF space)
      - bm25_score:  raw BM25 score of the chunk for the query
    The self-reflective guardrail uses these, because an RRF score says nothing about
    whether the best match is actually relevant.
    """

    def __init__(
        self,
        persist_dir: str = "./data/chroma_db",
        model_name: Optional[str] = None
    ):
        self.persist_dir = persist_dir
        os.makedirs(self.persist_dir, exist_ok=True)

        self.custom_trained_path = "./models/custom_scholarlens_embedder"
        if model_name:
            self.model_name = model_name
        elif os.path.exists(self.custom_trained_path) and os.listdir(self.custom_trained_path):
            self.model_name = self.custom_trained_path
            print(f"[+] Loaded CUSTOM TRAINED student embedding weights from: {self.custom_trained_path}")
        else:
            self.model_name = "all-MiniLM-L6-v2"

        self.client = None
        self.collection = None
        self.emb_fn = None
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
        self.chunk_index_map: Dict[str, int] = {}
        self.chunk_token_sets: List[set] = []
        self.indexed_docs: List[str] = []

    @property
    def dense_backend(self) -> str:
        """'embedding' when ChromaDB + sentence-transformers is active, else 'tfidf'."""
        return "embedding" if self.collection is not None else "tfidf"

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
        self.indexed_chunks = []
        self.chunk_id_map = {}
        self.chunk_index_map = {}
        self.chunk_token_sets = []
        self.indexed_docs = []

    def index_corpus(self, chunks: List[Dict[str, Any]]):
        if not chunks:
            return

        self.reset()
        self.indexed_chunks = chunks
        self.chunk_id_map = {c["chunk_id"]: c for c in chunks}
        self.chunk_index_map = {c["chunk_id"]: i for i, c in enumerate(chunks)}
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
            self.tfidf_vectorizer = TfidfVectorizer(
                ngram_range=(1, 2), max_features=10000, stop_words="english"
            )
            self.tfidf_matrix = self.tfidf_vectorizer.fit_transform(corpus_texts)

        # 2. Sparse Indexing (BM25 Okapi)
        tokenized_corpus = [tokenize(c["text"]) for c in chunks]
        self.bm25 = BM25Okapi(tokenized_corpus)
        self.chunk_token_sets = [set(toks) for toks in tokenized_corpus]

    def _dense_search(
        self, query: str, pool: int, doc_filter: Optional[str]
    ) -> Dict[str, Any]:
        """Returns ranked dense ids, their cosine similarities, and the query embedding (if any)."""
        if self.collection:
            query_emb = np.asarray(self.emb_fn([query])[0], dtype=float)
            where_filter = {"doc_name": doc_filter} if doc_filter else None
            resp = self.collection.query(
                query_embeddings=[query_emb.tolist()],
                n_results=pool,
                where=where_filter,
                include=["distances"]
            )
            ids = resp["ids"][0] if resp["ids"] else []
            dists = resp["distances"][0] if resp.get("distances") else [None] * len(ids)
            # Collection uses cosine space: distance = 1 - cosine similarity
            sims = {cid: (1.0 - float(d)) if d is not None else None for cid, d in zip(ids, dists)}
            return {"ids": ids, "sims": sims, "query_emb": query_emb}

        if self.tfidf_vectorizer is not None and self.tfidf_matrix is not None:
            q_vec = self.tfidf_vectorizer.transform([query])
            all_sims = cosine_similarity(q_vec, self.tfidf_matrix)[0]
            order = np.argsort(all_sims)[::-1]
            if doc_filter:
                order = [i for i in order if self.indexed_chunks[i]["doc_name"] == doc_filter]
            top = list(order)[:pool]
            ids = [self.indexed_chunks[i]["chunk_id"] for i in top]
            sims = {self.indexed_chunks[i]["chunk_id"]: float(all_sims[i]) for i in range(len(all_sims))}
            return {"ids": ids, "sims": sims, "query_emb": None}

        return {"ids": [], "sims": {}, "query_emb": None}

    def _fill_missing_dense_scores(self, cids: List[str], sims: Dict[str, Any], query_emb) -> None:
        """Computes cosine similarity for chunks that reached the results via BM25 only."""
        missing = [cid for cid in cids if sims.get(cid) is None]
        if not missing or query_emb is None or not self.collection:
            return
        got = self.collection.get(ids=missing, include=["embeddings"])
        q_norm = np.linalg.norm(query_emb) or 1.0
        for cid, emb in zip(got["ids"], got["embeddings"]):
            emb = np.asarray(emb, dtype=float)
            sims[cid] = float(np.dot(query_emb, emb) / (q_norm * (np.linalg.norm(emb) or 1.0)))

    def hybrid_search(
        self,
        query: str,
        top_k: int = 4,
        doc_filter: Optional[str] = None,
        rrf_k: int = 60,
        candidate_pool: int = 15,
        mode: str = "hybrid"
    ) -> List[Dict[str, Any]]:
        """
        mode: 'hybrid' (RRF of dense + BM25), 'dense' (dense ranking only) or
        'sparse' (BM25 ranking only). The single-retriever modes exist for the
        ablation study in benchmark.py.
        """
        if mode not in SEARCH_MODES:
            raise ValueError(f"mode must be one of {SEARCH_MODES}, got {mode!r}")
        if not self.indexed_chunks or self.bm25 is None:
            return []

        query_pool = min(candidate_pool, len(self.indexed_chunks))
        use_dense = mode in ("hybrid", "dense")
        use_sparse = mode in ("hybrid", "sparse")

        # 1. Dense Search
        dense = self._dense_search(query, query_pool, doc_filter) if use_dense else \
            {"ids": [], "sims": {}, "query_emb": None}
        dense_ids = dense["ids"]
        dense_sims: Dict[str, Any] = dict(dense["sims"])

        # 2. Sparse BM25 Search
        query_tokens = tokenize(query)
        query_terms = set(query_tokens)
        bm25_scores = self.bm25.get_scores(query_tokens)
        valid_indices = range(len(self.indexed_chunks))
        if doc_filter:
            valid_indices = [
                idx for idx, c in enumerate(self.indexed_chunks)
                if c["doc_name"] == doc_filter
            ]
        if not valid_indices:
            return []

        bm25_top_candidates = []
        if use_sparse:
            filtered_scores = [(idx, bm25_scores[idx]) for idx in valid_indices]
            filtered_scores.sort(key=lambda x: x[1], reverse=True)
            bm25_top_candidates = filtered_scores[:query_pool]

        # 3. Reciprocal Rank Fusion (a single list keeps its own order)
        rrf_scores: Dict[str, float] = {}
        dense_ranks: Dict[str, int] = {}
        sparse_ranks: Dict[str, int] = {}

        for rank, cid in enumerate(dense_ids):
            dense_ranks[cid] = rank + 1
            rrf_scores[cid] = rrf_scores.get(cid, 0.0) + (1.0 / (rrf_k + rank + 1))

        for rank, (idx, score) in enumerate(bm25_top_candidates):
            cid = self.indexed_chunks[idx]["chunk_id"]
            sparse_ranks[cid] = rank + 1
            rrf_scores[cid] = rrf_scores.get(cid, 0.0) + (1.0 / (rrf_k + rank + 1))

        sorted_cids = sorted(rrf_scores.keys(), key=lambda cid: rrf_scores[cid], reverse=True)[:top_k]

        if mode != "sparse":
            self._fill_missing_dense_scores(sorted_cids, dense_sims, dense["query_emb"])

        results = []
        for cid in sorted_cids:
            chunk = self.chunk_id_map[cid].copy()
            chunk["rrf_score"] = float(rrf_scores[cid])
            chunk["dense_rank"] = dense_ranks.get(cid, -1)
            chunk["sparse_rank"] = sparse_ranks.get(cid, -1)
            chunk["dense_score"] = dense_sims.get(cid)
            idx = self.chunk_index_map[cid]
            chunk["bm25_score"] = float(bm25_scores[idx])
            # How many / what share of the query's content terms appear verbatim in this chunk.
            matches = len(query_terms & self.chunk_token_sets[idx])
            chunk["lexical_matches"] = matches
            chunk["lexical_overlap"] = matches / len(query_terms) if query_terms else 0.0
            chunk["score_backend"] = self.dense_backend if mode != "sparse" else "bm25"
            results.append(chunk)

        return results
