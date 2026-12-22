"""Find every occurrence of AI-style words and phrases, with character offsets."""

import json
import re
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import List

from src.ai_detector import scanner

CORE_PHRASES_PATH = Path(__file__).with_name("antislop_core.json")

# Ordinary constructions that would colour large parts of normal human prose.
SKIPPED_RHETORIC = {"false_range", "rule_of_three"}


@dataclass(frozen=True)
class StyleHit:
    start: int
    end: int
    reason: str


@lru_cache(maxsize=1)
def _rules():
    rules = [(scanner.CORE, "Word that AI text tends to overuse")]
    rules += [
        (regex, label)
        for key, label, regex in scanner.RHETORIC_PATTERNS
        if key not in SKIPPED_RHETORIC
    ]
    rules.append((scanner.CHATBOT_LEFTOVERS, "Leftover chatbot reply phrasing"))
    rules.append((scanner.CREATIVE_CLICHES, "Stock sensory expression"))

    entries = json.loads(CORE_PHRASES_PATH.read_text(encoding="utf-8"))
    phrases = sorted(
        {e[0].strip() for e in entries if len(e[0].split()) > 1 and e[0].strip()[0].isalpha()},
        key=len,
        reverse=True,
    )
    pattern = r"(?<!\w)(?:" + "|".join(map(re.escape, phrases)) + r")(?!\w)"
    rules.append((re.compile(pattern, re.IGNORECASE), "Stock phrase common in AI text"))
    return rules


def find_style_hits(text: str) -> List[StyleHit]:
    """Return non-overlapping hits in document order; the longest match wins."""
    # Same-length replacement keeps offsets valid for the original text.
    normalized = text.replace("’", "'").replace("‘", "'")
    found = [
        StyleHit(match.start(), match.end(), reason)
        for regex, reason in _rules()
        for match in regex.finditer(normalized)
        if "\n\n" not in match.group()
    ]
    found.sort(key=lambda h: (h.start, -(h.end - h.start)))
    hits: List[StyleHit] = []
    for hit in found:
        if not hits or hit.start >= hits[-1].end:
            hits.append(hit)
    return hits
