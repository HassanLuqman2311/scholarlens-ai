"""Split text into sentences with offsets, and build overlapping scoring windows."""

import re
from dataclasses import dataclass
from typing import List

WORD_RE = re.compile(r"[^\W_]+(?:['’-][^\W_]+)*")
_PARAGRAPH_BREAK = re.compile(r"\n[ \t]*\n|\f")
_SENTENCE_END = re.compile(r"[.!?]+[\"'”’)\]]*(?=\s|$)")


@dataclass(frozen=True)
class Sentence:
    start: int
    end: int
    paragraph: int
    words: int


@dataclass(frozen=True)
class Window:
    first: int  # index of first sentence
    last: int  # index of last sentence, inclusive


def count_words(text: str) -> int:
    return len(WORD_RE.findall(text))


def split_sentences(text: str) -> List[Sentence]:
    sentences: List[Sentence] = []
    paragraph = 0
    block_start = 0
    breaks = [(m.start(), m.end()) for m in _PARAGRAPH_BREAK.finditer(text)]
    for block_end, next_start in breaks + [(len(text), len(text))]:
        block = text[block_start:block_end]
        cuts = [m.end() for m in _SENTENCE_END.finditer(block)] + [len(block)]
        previous, added = 0, False
        for cut in cuts:
            piece = block[previous:cut]
            stripped = piece.strip()
            words = count_words(stripped)
            if words:
                start = block_start + previous + (len(piece) - len(piece.lstrip()))
                sentences.append(Sentence(start, start + len(stripped), paragraph, words))
                added = True
            previous = cut
        paragraph += added
        block_start = next_start
    return sentences


def build_windows(sentences: List[Sentence], target_words: int = 90) -> List[Window]:
    """One window per starting sentence, never crossing a paragraph boundary."""
    windows: List[Window] = []
    for first, sentence in enumerate(sentences):
        last, words = first, sentence.words
        while (
            words < target_words
            and last + 1 < len(sentences)
            and sentences[last + 1].paragraph == sentence.paragraph
        ):
            last += 1
            words += sentences[last].words
        # A shorter tail is already covered by the previous window.
        if windows and windows[-1].last >= last and sentences[windows[-1].first].paragraph == sentence.paragraph:
            continue
        windows.append(Window(first, last))
    return windows
