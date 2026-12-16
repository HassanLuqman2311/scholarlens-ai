import re
from typing import List, Dict, Any, Optional
import numpy as np
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.feature_extraction.text import TfidfVectorizer

try:
    from sentence_transformers import SentenceTransformer
    HAS_SENTENCE_TRANSFORMERS = True
except ImportError:
    HAS_SENTENCE_TRANSFORMERS = False


class HeuristicRAGEvaluator:
    """
    Local heuristic diagnostics for conversational feedback.
    This is not the RAGAS framework and these scores do not establish entailment,
    truth, or citation correctness:
    1. Similarity support: Fraction of answer sentences above a context-similarity threshold.
    2. Query similarity: Similarity between the query and response.
    3. Context ranking: Rank-weighted query-to-context similarity.
    4. Token coverage: Query content-token coverage in retrieved text.
    
    Uses SentenceTransformers when available, with automatic TF-IDF cosine similarity fallback.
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

    def _extract_content_tokens(self, text: str) -> set:
        stopwords = {
            "what", "when", "where", "which", "who", "whom", "whose", "why", "how",
            "the", "a", "an", "and", "or", "but", "in", "on", "at", "to", "for", "of",
            "with", "by", "is", "are", "was", "were", "be", "been", "being", "have",
            "has", "had", "do", "does", "did", "can", "could", "should", "would",
            "this", "that", "these", "those", "it", "its", "as", "from"
        }
        words = re.findall(r"\b[a-zA-Z0-9_\-]{3,}\b", text.lower())
        return {w for w in words if w not in stopwords}

    def compute_faithfulness(self, answer: str, context_chunks: List[Dict[str, Any]]) -> float:
        """Computes fraction of answer claims that have verified support in the context."""
        if "Hallucination Guardrail Triggered" in answer:
            # A refusal has no answer claims to compare with evidence.
            return 0.0

        claims = self.split_claims(answer)
        if not claims:
            return 0.0
        if not context_chunks:
            return 0.0

        context_texts = [c["text"] for c in context_chunks]

        if self.encoder is not None:
            claim_embs = self.encoder.encode(claims)
            context_embs = self.encoder.encode(context_texts)
            sim_matrix = cosine_similarity(claim_embs, context_embs)
            threshold = 0.45
        else:
            try:
                vec = TfidfVectorizer().fit(claims + context_texts)
                claim_embs = vec.transform(claims)
                context_embs = vec.transform(context_texts)
                sim_matrix = cosine_similarity(claim_embs, context_embs)
            except ValueError:
                return 0.0
            threshold = 0.18

        supported = 0
        for i in range(len(claims)):
            max_sim = float(np.max(sim_matrix[i]))
            if max_sim >= threshold:
                supported += 1

        return round((supported / len(claims)) * 100, 2)

    def compute_answer_relevance(self, query: str, answer: str) -> float:
        """Computes semantic alignment between query and generated response."""
        if not answer.strip():
            return 0.0
        if "Hallucination Guardrail Triggered" in answer:
            # A refusal is not a generated answer whose relevance can be scored.
            return 0.0

        if self.encoder is not None:
            q_emb = self.encoder.encode([query])
            a_emb = self.encoder.encode([answer])
            sim = float(cosine_similarity(q_emb, a_emb)[0][0])
            normalized = round(max(0.0, min(1.0, (sim - 0.1) / 0.70)) * 100, 2)
        else:
            try:
                vec = TfidfVectorizer().fit([query, answer])
                q_emb = vec.transform([query])
                a_emb = vec.transform([answer])
                sim = float(cosine_similarity(q_emb, a_emb)[0][0])
            except ValueError:
                return 0.0
            normalized = round(max(0.0, min(1.0, sim * 1.6)) * 100, 2)

        return normalized

    def compute_context_precision(self, retrieved_chunks: List[Dict[str, Any]], query: str) -> float:
        """Computes rank-weighted precision: whether relevant chunks are placed at the top."""
        if not retrieved_chunks:
            return 0.0

        context_texts = [c["text"] for c in retrieved_chunks]

        if self.encoder is not None:
            q_emb = self.encoder.encode([query])
            c_embs = self.encoder.encode(context_texts)
            sims = cosine_similarity(q_emb, c_embs)[0]
            rel_thresh = 0.35
        else:
            try:
                vec = TfidfVectorizer().fit([query] + context_texts)
                q_emb = vec.transform([query])
                c_embs = vec.transform(context_texts)
                sims = cosine_similarity(q_emb, c_embs)[0]
            except ValueError:
                return 0.0
            rel_thresh = 0.15

        relevant_flags = [1 if s >= rel_thresh else 0 for s in sims]
        if not any(relevant_flags):
            return 0.0

        cumulative_precisions = []
        rel_count = 0
        for k, rel in enumerate(relevant_flags, start=1):
            if rel == 1:
                rel_count += 1
                cumulative_precisions.append(rel_count / k)

        precision_score = float(np.mean(cumulative_precisions)) if cumulative_precisions else 0.0
        return round(precision_score * 100, 2)

    def compute_context_recall(
        self,
        query: str,
        retrieved_chunks: List[Dict[str, Any]],
        ground_truth: Optional[str] = None
    ) -> float:
        """
        Computes Context Recall:
        - If ground_truth text is supplied: calculates what fraction of reference propositions are retrieved.
        - Unsupervised live mode: computes coverage of substantive query entities and concepts across retrieved context.
        """
        if not retrieved_chunks:
            return 0.0

        if ground_truth:
            reference_claims = self.split_claims(ground_truth)
            if not reference_claims:
                return 0.0

            context_texts = [c["text"] for c in retrieved_chunks]
            if self.encoder is not None:
                ref_embs = self.encoder.encode(reference_claims)
                c_embs = self.encoder.encode(context_texts)
                sim_matrix = cosine_similarity(ref_embs, c_embs)
                covered = sum(1 for i in range(len(reference_claims)) if float(np.max(sim_matrix[i])) >= 0.40)
            else:
                try:
                    vec = TfidfVectorizer().fit(reference_claims + context_texts)
                    ref_embs = vec.transform(reference_claims)
                    c_embs = vec.transform(context_texts)
                    sim_matrix = cosine_similarity(ref_embs, c_embs)
                except ValueError:
                    return 0.0
                covered = sum(1 for i in range(len(reference_claims)) if float(np.max(sim_matrix[i])) >= 0.15)

            return round((covered / len(reference_claims)) * 100, 2)

        # Unsupervised entity/concept coverage
        query_terms = self._extract_content_tokens(query)
        if not query_terms:
            return 0.0

        context_terms = self._extract_content_tokens(" ".join(c["text"] for c in retrieved_chunks))
        matched_terms = query_terms.intersection(context_terms)
        recall = (len(matched_terms) / len(query_terms)) * 100.0
        return round(recall, 2)

    def evaluate_turn(
        self,
        query: str,
        answer: str,
        retrieved_chunks: List[Dict[str, Any]],
        ground_truth: Optional[str] = None
    ) -> Dict[str, float]:
        faithfulness = self.compute_faithfulness(answer, retrieved_chunks)
        relevance = self.compute_answer_relevance(query, answer)
        precision = self.compute_context_precision(retrieved_chunks, query)
        recall = self.compute_context_recall(query, retrieved_chunks, ground_truth=ground_truth)
        
        composite_index = round(float(np.mean([faithfulness, relevance, precision, recall])), 2)

        return {
            "faithfulness": faithfulness,
            "answer_relevance": relevance,
            "context_precision": precision,
            "context_recall": recall,
            "composite_score": composite_index
        }


# Backward compatibility for older integrations. New code should use HeuristicRAGEvaluator.
AcademicRagasEvaluator = HeuristicRAGEvaluator
