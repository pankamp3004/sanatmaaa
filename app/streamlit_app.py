"""
Sanatma Chatbot — Streamlit UI

Run:
    streamlit run app/streamlit_app.py
"""

import sys
import os

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import streamlit as st
from config.settings import validate_runtime, DEFAULT_NAMESPACE
from retrieval.graph import ask_stream

# ── Page config ───────────────────────────────────────────────────────────

st.set_page_config(
    page_title="Sanatma — Indian Scriptures Guide",
    page_icon="🙏",
    layout="centered",
)

# ── Sidebar ───────────────────────────────────────────────────────────────

with st.sidebar:
    st.title("Sanatma")
    st.caption("Your guide to Indian scriptures")

    st.divider()

    language_option = st.radio(
        "Response Language",
        options=["English", "हिंदी"],
        index=0,
        horizontal=True,
        help="Choose the language for all responses.",
    )
    language_code = "en" if language_option == "English" else "hi"

    st.divider()

    with st.expander("Advanced settings", expanded=False):
        custom_key = st.text_input(
            "Cerebras API key (optional)",
            type="password",
            help="Paste your own key if the default quota is exhausted.",
        )
    cerebras_api_key = custom_key.strip() or None

    if st.button("Clear chat"):
        st.session_state.messages = []
        st.rerun()

# ── Validate env ──────────────────────────────────────────────────────────

try:
    validate_runtime()
except EnvironmentError as e:
    st.error(f"Configuration error: {e}")
    st.stop()


@st.cache_resource(show_spinner="Loading local embedding model (first load only)…")
def _warm_embedding_model():
    """Load SentenceTransformers once per process so the first chat is not slow."""
    from core.embeddings import get_embedding_model

    return get_embedding_model()


_warm_embedding_model()

# ── Session state ─────────────────────────────────────────────────────────

if "messages" not in st.session_state:
    st.session_state.messages = []

# ── Header ────────────────────────────────────────────────────────────────

st.title("Sanatma")
st.caption("Wisdom from Indian scriptures — ask anything")

# ── Render chat history ───────────────────────────────────────────────────

for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])

# ── Chat input ────────────────────────────────────────────────────────────

placeholder_text = (
    "शास्त्रों के बारे में पूछें…" if language_code == "hi" else "Ask about the scriptures…"
)

if prompt := st.chat_input(placeholder_text):
    # Capture history BEFORE appending the current message
    history_snapshot = list(st.session_state.messages)

    st.session_state.messages.append({"role": "user", "content": prompt})

    with st.chat_message("user"):
        st.markdown(prompt)

    with st.chat_message("assistant"):
        status_box  = st.empty()   # shows routing status while streaming
        placeholder = st.empty()   # streams the actual answer
        full_response = ""
        sources = []

        try:
            for event in ask_stream(
                query=prompt,
                namespace=DEFAULT_NAMESPACE,
                language=language_code,
                chat_history=history_snapshot,
                cerebras_api_key=cerebras_api_key,
            ):
                etype = event["type"]

                if etype == "intent":
                    intent = event["intent"]
                    if intent == "RETRIEVAL":
                        sq = event.get("search_query", prompt)
                        status_box.caption(f"🔍 Searching scriptures for: *{sq}*")
                    elif intent == "OUT_OF_SCOPE":
                        status_box.caption("⚠️ Question is outside the scope of Indian scriptures.")
                    # DIRECT (greetings) needs no status label

                elif etype == "token":
                    full_response += event["content"]
                    placeholder.markdown(full_response + "▌")

                elif etype == "sources":
                    sources = event["sources"]

            status_box.empty()          # clear routing caption once done
            placeholder.markdown(full_response)

            if sources:
                with st.expander("📖 Sources", expanded=False):
                    for s in sources:
                        ch = s.get("chapter", "?")
                        v = s.get("verse", "?")
                        score = s.get("score", 0)
                        st.markdown(
                            f"- **{s['chunk_id']}** (Ch {ch}, V {v}) — relevance: {score:.3f}"
                        )

        except Exception as e:
            status_box.empty()
            full_response = f"Sorry, an error occurred: {e}"
            placeholder.markdown(full_response)

    st.session_state.messages.append(
        {"role": "assistant", "content": full_response, "sources": sources}
    )
