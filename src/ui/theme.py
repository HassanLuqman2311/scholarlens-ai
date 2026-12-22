"""The few styles Streamlit's theme cannot express. Colours live in .streamlit/config.toml."""

import streamlit as st

_CSS = """
<style>
  .block-container { max-width: 1180px; padding-top: 2.5rem; }
  .app-header { border-bottom: 1px solid #d9d9d2; padding-bottom: .75rem; margin-bottom: .5rem;
                display: flex; justify-content: space-between; align-items: baseline;
                flex-wrap: wrap; gap: .5rem; }
  .app-title { font-family: serif; font-size: 1.9rem; font-weight: 700; }
  .app-header span { color: #5c636b; font-size: .85rem; }
  .source-box { border-left: 3px solid #1f4e79; padding: .5rem .9rem; margin: .6rem 0; }
  .source-meta { display: flex; flex-wrap: wrap; gap: .75rem; font-size: .8rem; color: #5c636b;
                 margin-bottom: .35rem; }
  .source-content { font-size: .9rem; line-height: 1.55; }
  [data-testid="stChatMessage"] :is(h1, h2, h3) { font-size: 1.15rem; }
</style>
"""


def apply_theme() -> None:
    st.markdown(_CSS, unsafe_allow_html=True)
