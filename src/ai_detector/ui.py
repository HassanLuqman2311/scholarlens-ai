"""Streamlit tab for the AI writing check."""

import streamlit as st

from src.ai_detector.engine import MIN_WORDS, Analysis, analyze_text
from src.ai_detector.extraction import SUPPORTED_TYPES, extract_text
from src.ai_detector.report import (
    DISCLAIMER, highlighted_html, html_report, legend_html, proportion_bar_html,
)

MAX_CHARS = 100_000


@st.cache_resource(show_spinner=False)
def _load_classifier():
    from src.ai_detector.classifier import AIClassifier

    return AIClassifier()


def _check(upload, pasted: str) -> None:
    st.session_state.pop("ai_check_result", None)
    try:
        text = extract_text(upload.name, upload.getvalue()) if upload else pasted
        if not text.strip():
            st.warning("No readable text. Paste some text or add a file with a text layer.")
            return
        if len(text) > MAX_CHARS:
            st.warning(f"Only the first {MAX_CHARS:,} characters are checked.")
            text = text[:MAX_CHARS]
        with st.spinner("Checking. The first run downloads a 1.7 GB model."):
            # Load the model only if the text is long enough to be scored.
            analysis = analyze_text(text, lambda texts: _load_classifier().score(texts))
    except Exception as exc:
        st.error(f"Could not check this text: {type(exc).__name__}: {exc}")
        return
    st.session_state["ai_check_result"] = (analysis, upload.name if upload else "Pasted text")


def _results(analysis: Analysis, source: str) -> None:
    if analysis.ai_percent is None:
        st.info(f"{analysis.word_count} words. At least {MIN_WORDS} are needed for a percentage, "
                "so only AI-style wording is marked.")
    else:
        st.html(proportion_bar_html(analysis))
        st.caption("Share of words in passages with each rating. "
                   "It is not the probability that AI wrote the document. Likely AI is strict "
                   "and misses much AI text. Possibly AI catches more, but in testing it also "
                   "flagged some human writing, so treat it as a reason to look closer.")

    st.html(legend_html(analysis.ai_percent is not None))
    with st.container(height=460, border=True):
        # st.html skips Markdown parsing, so document text stays literal.
        st.html(highlighted_html(analysis))

    stats = analysis.statistics
    with st.expander("Writing statistics (not part of the percentage)"):
        first, second, third, fourth = st.columns(4)
        first.metric("Words", analysis.word_count)
        second.metric("Words per sentence", stats["mean_sentence_words"])
        third.metric("Length variation", stats["burstiness_cv"])
        fourth.metric("AI-style phrases", len(analysis.style_hits))

    st.download_button("Download report", html_report(analysis, source),
                       file_name="ai_writing_check.html", mime="text/html",
                       icon=":material/download:")


def render_ai_check_tab() -> None:
    st.subheader("AI writing check")
    st.caption(DISCLAIMER + " English only. Text is processed on this computer.")

    source_column, result_column = st.columns([2, 3], gap="large")
    with source_column:
        upload = st.file_uploader("Document", type=SUPPORTED_TYPES, key="ai_check_file")
        pasted = st.text_area("Or paste text", height=200, key="ai_check_text",
                              disabled=upload is not None,
                              placeholder=f"Paste at least {MIN_WORDS} words")
        run = st.button("Check text", type="primary", key="ai_check_run", width="stretch")

    with result_column:
        if run:
            _check(upload, pasted)
        if "ai_check_result" in st.session_state:
            _results(*st.session_state["ai_check_result"])
        elif not run:
            st.markdown("**No results yet**")
            st.caption("Add a document or paste text, then select Check text. Sentences are "
                       "marked by how the model rates them.")
