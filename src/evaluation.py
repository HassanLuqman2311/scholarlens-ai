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


class HallucinationAuditor:
    """
    Estimates sentence-to-context similarity against retrieved chunks.
    This is not entailment, factuality, or citation verification. Uses
    SentenceTransformers when available, with TF-IDF similarity as fallback.
    """

    def __init__(self, model_name: str = "all-MiniLM-L6-v2"):
        if HAS_SENTENCE_TRANSFORMERS:
            try:
                self.model = SentenceTransformer(model_name)
            except Exception:
                self.model = None
        else:
            self.model = None

    def extract_citations(self, text: str) -> List[str]:
        citations = []
        for match in re.finditer(r"\[Doc:\s*([^\]]+)\]", text, flags=re.IGNORECASE):
            for citation in match.group(1).split(";"):
                citation = re.sub(r"^\s*Doc:\s*", "", citation, flags=re.IGNORECASE)
                parts = citation.strip().split(",", 1)
                if len(parts) == 2 and parts[0].strip() and parts[1].strip():
                    citations.append(f"{parts[0].strip()}, {parts[1].strip()}")
        return sorted(set(citations))

    @staticmethod
    def validate_citations(citations: List[str], context_chunks: List[Dict[str, Any]]) -> Dict[str, Any]:
        """Check that each citation maps to a retrieved source chunk exactly."""
        def normalize(value: str) -> str:
            return " ".join(str(value).casefold().split())

        available = set()
        for chunk in context_chunks:
            doc = chunk.get("doc_name", "")
            location = chunk.get("source_location", f"Page {chunk.get('page', '?')}")
            available.add(normalize(f"{doc}, {location}"))
        valid = [citation for citation in citations if normalize(citation) in available]
        invalid = [citation for citation in citations if normalize(citation) not in available]
        return {
            "citation_count": len(citations),
            "valid_count": len(valid),
            "invalid_citations": invalid,
            "status": "no citations" if not citations else ("valid" if not invalid else "invalid"),
        }

    @staticmethod
    def citation_coverage(answer: str) -> Dict[str, Any]:
        """Estimate how many answer sentences include an inline source citation."""
        text = re.sub(r"(?<=[.!?])\s+(?=\[Doc:)", " ", answer, flags=re.IGNORECASE)
        parts = re.split(r"(?<=[.!?])\s+|\n+", text)
        claims = [
            part.strip()
            for part in parts
            if len(re.sub(r"\[Doc:\s*[^\]]+\]", "", part, flags=re.IGNORECASE).strip()) > 15
        ]
        cited = [part for part in claims if re.search(r"\[Doc:", part, flags=re.IGNORECASE)]
        uncited = [
            re.sub(r"\[Doc:\s*[^\]]+\]", "", part, flags=re.IGNORECASE).strip()
            for part in claims if not re.search(r"\[Doc:", part, flags=re.IGNORECASE)
        ]
        return {
            "claim_sentence_count": len(claims),
            "cited_claim_sentence_count": len(cited),
            "coverage_percent": round(100 * len(cited) / len(claims), 1) if claims else None,
            "uncited_sentences": uncited[:5],
        }

    def split_sentences(self, text: str) -> List[str]:
        clean = re.sub(r"\[Doc:\s*[^\]]+\]", "", text, flags=re.IGNORECASE)
        raw_sentences = re.split(r"(?<=[.!?])\s+", clean)
        return [s.strip() for s in raw_sentences if len(s.strip()) > 15]

    def audit(self, answer: str, context_chunks: List[Dict[str, Any]]) -> Dict[str, Any]:
        cited_locations = self.extract_citations(answer)
        citation_validation = self.validate_citations(cited_locations, context_chunks)
        citation_coverage = self.citation_coverage(answer)
        if "Hallucination Guardrail Triggered" in answer:
            return {
                "groundedness_score": None,
                "status": "Safe Guardrail Rejection",
                "status_color": "green",
                "supported_sentences": 0,
                "total_sentences": 0,
                "cited_locations": cited_locations,
                "citation_validation": citation_validation,
                "citation_coverage": citation_coverage,
                "sentence_details": []
            }

        if not context_chunks:
            return {
                "groundedness_score": 0.0,
                "status": "No Evidence Available",
                "status_color": "red",
                "supported_sentences": 0,
                "total_sentences": 0,
                "cited_locations": cited_locations,
                "citation_validation": citation_validation,
                "citation_coverage": citation_coverage,
                "sentence_details": []
            }

        sentences = self.split_sentences(answer)
        if not sentences:
            return {
                "groundedness_score": None,
                "status": "N/A",
                "status_color": "gray",
                "supported_sentences": 0,
                "total_sentences": 0,
                "cited_locations": cited_locations,
                "citation_validation": citation_validation,
                "citation_coverage": citation_coverage,
                "sentence_details": []
            }

        context_texts = [c["text"] for c in context_chunks]

        if self.model is not None:
            sentence_embeddings = self.model.encode(sentences)
            context_embeddings = self.model.encode(context_texts)
            sim_matrix = cosine_similarity(sentence_embeddings, context_embeddings)
            threshold = 0.48
        else:
            try:
                vectorizer = TfidfVectorizer().fit(sentences + context_texts)
                sentence_embeddings = vectorizer.transform(sentences)
                context_embeddings = vectorizer.transform(context_texts)
                sim_matrix = cosine_similarity(sentence_embeddings, context_embeddings)
            except ValueError:
                sim_matrix = np.zeros((len(sentences), len(context_texts)))
            threshold = 0.20

        sentence_details = []
        supported_count = 0

        for i, sent in enumerate(sentences):
            best_chunk_idx = int(np.argmax(sim_matrix[i]))
            best_similarity = float(sim_matrix[i][best_chunk_idx])
            best_chunk = context_chunks[best_chunk_idx]

            is_supported = best_similarity >= threshold
            if is_supported:
                supported_count += 1

            sentence_details.append({
                "sentence": sent,
                "best_match_location": best_chunk.get("source_location", f"Page {best_chunk.get('page', '?')}"),
                "cosine_similarity": round(best_similarity, 3),
                "is_supported": is_supported
            })

        support_ratio = supported_count / len(sentences)
        score = round(support_ratio * 100, 1)

        if score >= 80.0:
            status = "High Similarity Support Estimate"
            color = "green"
        elif score >= 50.0:
            status = "Moderately Grounded"
            color = "orange"
        else:
            status = "Low Similarity Support Estimate"
            color = "red"

        return {
            "groundedness_score": score,
            "status": status,
            "status_color": color,
            "supported_sentences": supported_count,
            "total_sentences": len(sentences),
            "cited_locations": cited_locations,
            "citation_validation": citation_validation,
            "citation_coverage": citation_coverage,
            "sentence_details": sentence_details
        }
