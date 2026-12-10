import re
from typing import List, Dict, Any
import numpy as np
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.feature_extraction.text import TfidfVectorizer

try:
    from sentence_transformers import SentenceTransformer
    HAS_SENTENCE_TRANSFORMERS = True
except ImportError:
    HAS_SENTENCE_TRANSFORMERS = False


class AcademicRagasEvaluator:
    """
    Embedding-similarity approximations of RAGAS-style answer metrics (not the RAGAS library):
    1. Faithfulness (Groundedness / Hallucination resistance)
    2. Answer Relevance (Semantic alignment with user question)
    3. Context Precision (Signal-to-noise ratio in retrieved ranks)
    Context Recall needs reference facts for each question, so it is computed in
    benchmark.py (context_recall) from the labelled query file, not here.
    """

    def __init__(self, model_name: str = "all-MiniLM-L6-v2"):
        if HAS_SENTENCE_TRANSFORMERS:
            try:
                self.encoder = SentenceTransformer(model_name)
            except Exception:
                self.encoder = None
        else:
            self.encoder = None

    def split_claims(self, text: str) -> List[str]:
        clean = re.sub(r"\[(?:Doc:.*?,?\s*)?(?:Page|page|p\.)\s*\d+.*?\]", "", text)
        sentences = re.split(r"(?<=[.!?])\s+", clean)
        return [s.strip() for s in sentences if len(s.strip()) > 12]

    def compute_faithfulness(self, answer: str, context_chunks: List[Dict[str, Any]]) -> float:
        claims = self.split_claims(answer)
        if not claims or not context_chunks:
            return 100.0 if "Guardrail" in answer else 50.0

        context_texts = [c["text"] for c in context_chunks]

        if self.encoder is not None:
            claim_embs = self.encoder.encode(claims)
            context_embs = self.encoder.encode(context_texts)
            sim_matrix = cosine_similarity(claim_embs, context_embs)
            threshold = 0.48
        else:
            vec = TfidfVectorizer().fit(claims + context_texts)
            claim_embs = vec.transform(claims)
            context_embs = vec.transform(context_texts)
            sim_matrix = cosine_similarity(claim_embs, context_embs)
            threshold = 0.20

        supported = 0
        for i in range(len(claims)):
            max_sim = float(np.max(sim_matrix[i]))
            if max_sim >= threshold:
                supported += 1

        return round((supported / len(claims)) * 100, 2)

    def compute_answer_relevance(self, query: str, answer: str) -> float:
        if not answer.strip() or "Guardrail" in answer:
            return 85.0

        if self.encoder is not None:
            q_emb = self.encoder.encode([query])
            a_emb = self.encoder.encode([answer])
            sim = float(cosine_similarity(q_emb, a_emb)[0][0])
            normalized = round(max(0.0, min(1.0, (sim - 0.1) / 0.75)) * 100, 2)
        else:
            vec = TfidfVectorizer().fit([query, answer])
            q_emb = vec.transform([query])
            a_emb = vec.transform([answer])
            sim = float(cosine_similarity(q_emb, a_emb)[0][0])
            normalized = round(max(0.0, min(1.0, sim * 1.5)) * 100, 2)

        return normalized

    def compute_context_precision(self, retrieved_chunks: List[Dict[str, Any]], query: str) -> float:
        if not retrieved_chunks:
            return 0.0

        context_texts = [c["text"] for c in retrieved_chunks]

        if self.encoder is not None:
            q_emb = self.encoder.encode([query])
            c_embs = self.encoder.encode(context_texts)
            sims = cosine_similarity(q_emb, c_embs)[0]
            rel_thresh = 0.40
        else:
            vec = TfidfVectorizer().fit([query] + context_texts)
            q_emb = vec.transform([query])
            c_embs = vec.transform(context_texts)
            sims = cosine_similarity(q_emb, c_embs)[0]
            rel_thresh = 0.15

        relevant_flags = [1 if s >= rel_thresh else 0 for s in sims]
        if not any(relevant_flags):
            return 50.0

        cumulative_precisions = []
        rel_count = 0
        for k, rel in enumerate(relevant_flags, start=1):
            if rel == 1:
                rel_count += 1
                cumulative_precisions.append(rel_count / k)

        precision_score = float(np.mean(cumulative_precisions)) if cumulative_precisions else 50.0
        return round(precision_score * 100, 2)

    def evaluate_turn(
        self,
        query: str,
        answer: str,
        retrieved_chunks: List[Dict[str, Any]]
    ) -> Dict[str, float]:
        faithfulness = self.compute_faithfulness(answer, retrieved_chunks)
        relevance = self.compute_answer_relevance(query, answer)
        precision = self.compute_context_precision(retrieved_chunks, query)
        composite_index = round(float(np.mean([faithfulness, relevance, precision])), 2)

        return {
            "faithfulness": faithfulness,
            "answer_relevance": relevance,
            "context_precision": precision,
            "composite_score": composite_index
        }
