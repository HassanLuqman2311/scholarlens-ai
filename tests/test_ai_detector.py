"""AI writing check tests. A fake scorer is used, so no model is downloaded."""

import pytest

from src.ai_detector.engine import analyze_text
from src.ai_detector.patterns import find_style_hits
from src.ai_detector.report import highlighted_html
from src.ai_detector.segmentation import build_windows, split_sentences

PLAIN = " ".join(f"We measured sample {i} on the old bench and wrote the number down." for i in range(10))
MARKED = " ".join(f"ZEBRA reading {i} was copied into the notebook after lunch that day." for i in range(10))


def fake_scorer(texts):
    return [0.9999 if "ZEBRA" in t else 0.05 for t in texts]


def test_percentages_follow_the_flagged_paragraph():
    result = analyze_text(PLAIN + "\n\n" + MARKED, fake_scorer)
    assert {s.label for s in result.sentences if s.paragraph == 0} == {"human"}
    assert {s.label for s in result.sentences if s.paragraph == 1} == {"ai"}
    total = result.ai_percent + result.possible_percent + result.uncertain_percent + result.human_percent
    assert total == pytest.approx(100, abs=0.2)
    assert 40 < result.ai_percent < 60


def test_high_but_not_near_certain_score_is_only_possibly_ai():
    result = analyze_text(PLAIN, lambda texts: [0.99] * len(texts))
    assert result.ai_percent == 0
    assert result.possible_percent == 100


def test_short_text_gets_no_percentage():
    result = analyze_text("We delve into it.", fake_scorer)
    assert result.ai_percent is None
    assert result.style_hits


def test_short_passage_is_never_called_ai():
    result = analyze_text(PLAIN + "\n\nZEBRA ran home.", fake_scorer)
    assert result.sentences[-1].label == "uncertain"


def test_every_occurrence_is_found_with_exact_offsets():
    text = "We delve here. Later we delve again, and it’s important to note this."
    found = [text[h.start:h.end] for h in find_style_hits(text)]
    assert found.count("delve") == 2
    assert "it’s important to note" in found


def test_sentence_offsets_and_windows_stay_inside_paragraphs():
    text = "One two three. Four five!\n\nSix seven? Eight"
    sentences = split_sentences(text)
    assert [text[s.start:s.end] for s in sentences] == ["One two three.", "Four five!", "Six seven?", "Eight"]
    for w in build_windows(sentences):
        assert sentences[w.first].paragraph == sentences[w.last].paragraph


def test_document_text_is_escaped():
    result = analyze_text("<script>alert(1)</script> " + PLAIN, fake_scorer)
    assert "<script>" not in highlighted_html(result)


def test_scorer_length_mismatch_is_an_error():
    with pytest.raises(ValueError):
        analyze_text(PLAIN, lambda texts: [])
