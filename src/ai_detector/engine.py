"""Combine classifier windows, style hits and writing statistics into one result."""

from dataclasses import dataclass, field
from typing import Callable, Dict, List

from src.ai_detector.patterns import StyleHit, find_style_hits
from src.ai_detector.scanner import compute_geometry
from src.ai_detector.segmentation import Sentence, build_windows, count_words, split_sentences

# Two levels, both measured with calibrate_ai_detector.py (see README). "Likely" is
# strict and misses much AI text; "possibly" catches far more but also flags some
# human writing. The model's scores bunch near 0 and 1.
AI_THRESHOLD = 0.999
POSSIBLE_THRESHOLD = 0.90
HUMAN_THRESHOLD = 0.50
MIN_WORDS = 80  # below this, no percentage for the document
MIN_WINDOW_WORDS = 40  # below this, a passage cannot be called likely AI or human

Scorer = Callable[[List[str]], List[float]]


@dataclass(frozen=True)
class ScoredSentence:
    start: int
    end: int
    paragraph: int
    words: int
    score: float
    label: str  # "ai", "possible", "uncertain" or "human"


@dataclass
class Analysis:
    text: str
    word_count: int
    sentences: List[ScoredSentence] = field(default_factory=list)
    style_hits: List[StyleHit] = field(default_factory=list)
    statistics: Dict[str, float] = field(default_factory=dict)
    ai_percent: float | None = None
    possible_percent: float | None = None
    uncertain_percent: float | None = None
    human_percent: float | None = None


def _label(score: float, window_words: int) -> str:
    if window_words < MIN_WINDOW_WORDS:
        return "uncertain"
    if score >= AI_THRESHOLD:
        return "ai"
    if score >= POSSIBLE_THRESHOLD:
        return "possible"
    if score < HUMAN_THRESHOLD:
        return "human"
    return "uncertain"


def analyze_text(text: str, scorer: Scorer) -> Analysis:
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    result = Analysis(
        text=text,
        word_count=count_words(text),
        style_hits=find_style_hits(text),
        statistics=compute_geometry(text),
    )
    if result.word_count < MIN_WORDS:
        return result

    sentences: List[Sentence] = split_sentences(text)
    windows = build_windows(sentences)
    scores = scorer([text[sentences[w.first].start:sentences[w.last].end] for w in windows])
    if len(scores) != len(windows):
        raise ValueError("Scorer must return one score per text")

    covering: List[List[float]] = [[] for _ in sentences]
    longest = [0] * len(sentences)
    for window, score in zip(windows, scores):
        words = sum(s.words for s in sentences[window.first:window.last + 1])
        for i in range(window.first, window.last + 1):
            covering[i].append(score)
            longest[i] = max(longest[i], words)

    for i, sentence in enumerate(sentences):
        score = sum(covering[i]) / len(covering[i])
        result.sentences.append(ScoredSentence(
            sentence.start, sentence.end, sentence.paragraph, sentence.words,
            score, _label(score, longest[i]),
        ))

    total = sum(s.words for s in result.sentences)
    share = {
        label: round(100 * sum(s.words for s in result.sentences if s.label == label) / total, 1)
        for label in ("ai", "possible", "uncertain", "human")
    }
    result.ai_percent = share["ai"]
    result.possible_percent = share["possible"]
    result.uncertain_percent = share["uncertain"]
    result.human_percent = share["human"]
    return result
