"""Render highlighted text as HTML. All document text is escaped."""

import html
from itertools import groupby

from src.ai_detector.engine import Analysis

# Each rating differs by line style as well as colour.
MARKS = {
    "ai": "background:#f7d9d5;border-bottom:2px solid #a93226",
    "possible": "background:#fbe4cc;border-bottom:3px double #a34a00",
    "uncertain": "background:#faecc4;border-bottom:2px dashed #8a6100",
    "human": "",
}
BAR = {"ai": "#a93226", "possible": "#d9731a", "uncertain": "#d4a017", "human": "#c9ccc4"}
NAMES = {"ai": "Likely AI", "possible": "Possibly AI", "uncertain": "Uncertain", "human": "Likely human"}
_UNDERLINE = "text-decoration:underline dotted #5b3f99 2px;text-underline-offset:4px;cursor:help"
DISCLAIMER = (
    "This is an estimate from a statistical model, not proof of who wrote the text. "
    "It can flag human writing, especially formal or non-native English, and can miss "
    "AI text. Do not penalise anyone on this result alone."
)


def _with_style_marks(analysis: Analysis, start: int, end: int) -> str:
    """Escape text[start:end], underlining the style hits that fall inside it."""
    parts, cursor = [], start
    for hit in analysis.style_hits:
        a, b = max(hit.start, start), min(hit.end, end)
        if a >= b:
            continue
        parts.append(html.escape(analysis.text[cursor:a]))
        parts.append(
            f'<span style="{_UNDERLINE}" title="{html.escape(hit.reason)}">'
            f"{html.escape(analysis.text[a:b])}</span>"
        )
        cursor = b
    parts.append(html.escape(analysis.text[cursor:end]))
    return "".join(parts)


def proportion_bar_html(analysis: Analysis) -> str:
    """One stacked bar plus the three figures it shows."""
    shares = {"ai": analysis.ai_percent, "possible": analysis.possible_percent,
              "uncertain": analysis.uncertain_percent, "human": analysis.human_percent}
    figures = "".join(
        f'<div style="border-top:4px solid {BAR[key]};padding-top:4px;flex:1;min-width:80px">'
        f'<div style="font-size:1.6rem;font-weight:600">{value}%</div>'
        f'<div style="font-size:.85rem;color:#5c636b">{NAMES[key]}</div></div>'
        for key, value in shares.items()
    )
    segments = "".join(
        f'<span style="width:{value}%;background:{BAR[key]}"></span>' for key, value in shares.items()
    )
    label = ", ".join(f"{NAMES[k]} {v}%" for k, v in shares.items())
    return (
        f'<div style="display:flex;gap:16px;margin-bottom:10px">{figures}</div>'
        f'<div role="img" aria-label="{label}" style="display:flex;height:10px;'
        f'border-radius:5px;overflow:hidden;background:#e6e6e0">{segments}</div>'
    )


def legend_html(rated: bool = True) -> str:
    ratings = (
        f'<span style="{MARKS["ai"]}">Likely AI</span>'
        f'<span style="{MARKS["possible"]}">Possibly AI</span>'
        f'<span style="{MARKS["uncertain"]}">Uncertain</span>'
    ) if rated else ""
    return (
        '<div style="display:flex;gap:18px;flex-wrap:wrap;font-size:.85rem">'
        f'{ratings}<span style="{_UNDERLINE}">AI-style wording (hover for why)</span></div>'
    )


def highlighted_html(analysis: Analysis) -> str:
    text = analysis.text
    if not analysis.sentences:
        return f'<div style="white-space:pre-wrap">{_with_style_marks(analysis, 0, len(text))}</div>'

    blocks = []
    for _, group in groupby(analysis.sentences, key=lambda s: s.paragraph):
        sentences = list(group)
        words = sum(s.words for s in sentences)
        ai_words = sum(s.words for s in sentences if s.label == "ai")
        border = BAR["ai"] if ai_words * 2 > words else "transparent"
        parts, cursor = [], sentences[0].start
        for s in sentences:
            parts.append(_with_style_marks(analysis, cursor, s.start))
            parts.append(
                f'<span style="{MARKS[s.label]}" title="{NAMES[s.label]}, model score {s.score:.4f}">'
                f"{_with_style_marks(analysis, s.start, s.end)}</span>"
            )
            cursor = s.end
        blocks.append(
            f'<p style="white-space:pre-wrap;border-left:4px solid {border};'
            f'padding-left:10px;line-height:1.7">{"".join(parts)}</p>'
        )
    return "".join(blocks)


def html_report(analysis: Analysis, source_name: str) -> str:
    if analysis.ai_percent is None:
        summary = "Too short to estimate a percentage."
    else:
        summary = (
            f"Likely AI: {analysis.ai_percent}% | Possibly AI: {analysis.possible_percent}% "
            f"| Uncertain: {analysis.uncertain_percent}% "
            f"| Likely human: {analysis.human_percent}% (share of words)"
        )
    return (
        '<!DOCTYPE html><meta charset="utf-8"><title>AI writing check</title>'
        '<body style="font-family:sans-serif;max-width:800px;margin:40px auto">'
        f"<h1>AI writing check</h1><p><b>{html.escape(source_name)}</b>: {analysis.word_count} words</p>"
        f"<p>{summary}</p><p><i>{DISCLAIMER}</i></p>"
        f"{legend_html(analysis.ai_percent is not None)}"
        f"{highlighted_html(analysis)}</body>"
    )
