"""
LangGraph RAG pipeline for the Sanatma chatbot.

Graph:  parse_query  →  retrieve  →  generate  (with streaming)

Chit-chat shortcut: greetings and casual messages skip Pinecone entirely and
are answered directly by the LLM.
"""

from typing import Optional

from typing_extensions import TypedDict
from langgraph.graph import StateGraph, END
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage
from langsmith import traceable

from config.settings import TOP_K, DEFAULT_NAMESPACE
from core.llm import get_llm
from core.prompts import (
    SYSTEM_PROMPT,
    CHITCHAT_SYSTEM_PROMPT,
    OUT_OF_SCOPE_RESPONSE,
    LANGUAGE_INSTRUCTIONS,
    RAG_USER_MESSAGE,
)
from core.router import classify_query
from utils.query_parser import parse_query as _parse_query, is_chitchat, detect_namespace
from retrieval.retriever import retrieve as pinecone_retrieve


# ── State ─────────────────────────────────────────────────────────────────

class RAGState(TypedDict, total=False):
    query: str
    chat_history: list
    # ── Router output ──────────────────────────────────────────────────────
    intent: str          # "RETRIEVAL" | "DIRECT"
    search_query: str    # reformulated query used for Pinecone (may differ from query)
    route_reason: str    # short explanation logged to LangSmith
    # ── Parser output ─────────────────────────────────────────────────────
    namespace: str
    chapter_filter: Optional[int]
    verse_filter: Optional[int]
    response_language: str
    want_sanskrit: bool
    # ── Retrieval output ───────────────────────────────────────────────────
    retrieved_docs: list[dict]
    context: str
    sources: list[dict]
    # ── Generation output ──────────────────────────────────────────────────
    answer: str


# ── Node functions ────────────────────────────────────────────────────────

def parse_query_node(state: RAGState) -> dict:
    parsed = _parse_query(state["query"])
    return {
        "chapter_filter": parsed.chapter,
        "verse_filter": parsed.verse,
        "response_language": parsed.language,
        "want_sanskrit": parsed.want_sanskrit,
    }


@traceable(name="build_rag_context", run_type="chain")
def retrieve_node(state: RAGState) -> dict:
    namespace = state.get("namespace", DEFAULT_NAMESPACE)
    chapter = state.get("chapter_filter")
    verse = state.get("verse_filter")

    top_k = TOP_K
    if chapter is not None and verse is not None:
        top_k = 3

    docs = pinecone_retrieve(
        query=state["query"],
        top_k=top_k,
        namespace=namespace,
        chapter=chapter,
        verse=verse,
    )

    context = _format_context(
        docs,
        state.get("want_sanskrit", False),
        language=state.get("response_language", "en"),
    )

    sources = [
        {
            "chunk_id": d["chunk_id"],
            "chapter": d.get("chapter"),
            "verse": d.get("verse"),
            "score": d["score"],
        }
        for d in docs
    ]

    return {
        "retrieved_docs": docs,
        "context": context,
        "sources": sources,
    }


def _format_context(docs: list[dict], want_sanskrit: bool, language: str = "en") -> str:
    """Build a readable context block from retrieved documents.

    Headers use the chunk_id (e.g. BG-2-47, MU-1-2) so the format works for
    any scripture namespace.

    When language="en" we omit Hindi fields from the context entirely so the
    LLM has no Hindi text to accidentally reproduce in its response.
    When language="hi" we omit English fields for the same reason.
    """
    include_hindi = (language == "hi")
    include_english = (language == "en")

    parts = []
    for d in docs:
        ch = d.get("chapter", "?")
        v = d.get("verse", "?")
        chunk_id = d.get("chunk_id", f"Ch.{ch} V.{v}")
        header = f"--- {chunk_id} (Ch. {ch}, V. {v}) | relevance: {d['score']:.3f} ---"

        lines = [header]

        # Sanskrit always included (user may request it; LLM needs it for citations)
        san = d.get("sanskrit", "")
        if san:
            lines.append(f"Sanskrit: {san}")

        if include_english:
            en = d.get("english", "")
            if en:
                lines.append(f"English: {en}")
            comm_en = d.get("commentary_en", "")
            if comm_en:
                preview = comm_en[:500] + "..." if len(comm_en) > 500 else comm_en
                lines.append(f"Commentary (EN): {preview}")

        if include_hindi:
            hi = d.get("hindi", "")
            if hi:
                lines.append(f"Hindi: {hi}")
            comm_hi = d.get("commentary_hi", "")
            if comm_hi:
                preview = comm_hi[:500] + "..." if len(comm_hi) > 500 else comm_hi
                lines.append(f"Commentary (HI): {preview}")

        parts.append("\n".join(lines))

    return "\n\n".join(parts)


def generate_node(state: RAGState) -> dict:
    llm = get_llm(streaming=False)
    lang = state.get("response_language", "en")
    lang_instruction = LANGUAGE_INSTRUCTIONS.get(lang, LANGUAGE_INSTRUCTIONS["en"])

    # Re-format context with language filter so Hindi/English fields are separated
    docs = state.get("retrieved_docs", [])
    context = (
        _format_context(docs, state.get("want_sanskrit", False), language=lang)
        if docs
        else state.get("context", "")
    )

    system_msg = SYSTEM_PROMPT.format(language_instruction=lang_instruction)
    human_msg = RAG_USER_MESSAGE.format(context=context, query=state["query"])
    messages = [
        SystemMessage(content=system_msg),
        HumanMessage(content=human_msg),
    ]

    response = llm.invoke(messages)
    return {"answer": response.content}


# ── Conversation history helper ───────────────────────────────────────────

_MAX_HISTORY_TURNS = 10  # keep last 10 exchanges (10 user + 10 assistant messages)


def _build_history_messages(
    chat_history: list[dict],
) -> list[HumanMessage | AIMessage]:
    """
    Convert the Streamlit session-state message list into LangChain message objects.

    Each entry in chat_history has the shape:
        {"role": "user" | "assistant", "content": "..."}

    We keep only the last _MAX_HISTORY_TURNS pairs so we don't blow the context
    window on long conversations.
    """
    if not chat_history:
        return []

    # Keep last N messages (pairs of user+assistant)
    recent = chat_history[-(2 * _MAX_HISTORY_TURNS):]
    history_msgs: list[HumanMessage | AIMessage] = []
    for msg in recent:
        role = msg.get("role", "")
        content = (msg.get("content") or "").strip()
        if not content:
            continue
        if role == "user":
            history_msgs.append(HumanMessage(content=content))
        elif role == "assistant":
            history_msgs.append(AIMessage(content=content))
    return history_msgs


# ── Build the graph ───────────────────────────────────────────────────────

def build_rag_graph():
    builder = StateGraph(RAGState)

    builder.add_node("parse_query", parse_query_node)
    builder.add_node("retrieve", retrieve_node)
    builder.add_node("generate", generate_node)

    builder.set_entry_point("parse_query")
    builder.add_edge("parse_query", "retrieve")
    builder.add_edge("retrieve", "generate")
    builder.add_edge("generate", END)

    return builder.compile()


_graph = None


def get_rag_graph():
    global _graph
    if _graph is None:
        _graph = build_rag_graph()
    return _graph


# ── Public API ────────────────────────────────────────────────────────────

def ask(query: str, namespace: str = DEFAULT_NAMESPACE) -> dict:
    """Run the full RAG pipeline (non-streaming). Returns the final state."""
    graph = get_rag_graph()
    result = graph.invoke({"query": query, "namespace": namespace})
    return result


@traceable(name="sanatma_rag_turn", run_type="chain")
def _sanatma_rag_turn(
    query: str,
    namespace: str,
    language: str,
    chat_history: list[dict] | None = None,
    cerebras_api_key: str | None = None,
):
    """
    One LangSmith parent run covering the full pipeline:

      Stage 1 — Fast heuristic pre-filter (no LLM call)
          Obvious greetings / gibberish are caught immediately.

      Stage 2 — LLM intent classifier (runs for everything else)
          The LLM decides DIRECT / OUT_OF_SCOPE / RETRIEVAL and rewrites
          the query for optimal semantic search.

      Stage 3a — DIRECT: LLM answers with conversation history, no Pinecone.
      Stage 3b — OUT_OF_SCOPE: static decline message, no LLM / Pinecone.
      Stage 3c — RETRIEVAL: Pinecone search + history-aware LLM generation.

    chat_history is a list of {"role": "user"|"assistant", "content": "..."} dicts
    from the Streamlit session, excluding the current user message.
    """
    llm_classifier = get_llm(streaming=False, api_key=cerebras_api_key)
    llm_streamer   = get_llm(streaming=True,  api_key=cerebras_api_key)

    # Convert stored messages → LangChain objects (capped to last N turns)
    history_msgs = _build_history_messages(chat_history or [])

    # ── Stage 1: fast heuristic (zero LLM cost for obvious cases) ─────────
    if is_chitchat(query):
        yield {"type": "intent", "intent": "DIRECT", "reason": "heuristic: greeting/gibberish"}
        messages = (
            [SystemMessage(content=CHITCHAT_SYSTEM_PROMPT)]
            + history_msgs
            + [HumanMessage(content=query)]
        )
        for chunk in llm_streamer.stream(messages):
            if chunk.content:
                yield {"type": "token", "content": chunk.content}
        yield {"type": "sources", "sources": []}
        return

    # ── Stage 2: LLM intent classification + query reformulation ──────────
    classification = classify_query(query, llm_classifier, chat_history=chat_history or [])
    intent       = classification["intent"]
    search_query = classification["search_query"]
    reason       = classification["reason"]

    yield {"type": "intent", "intent": intent, "reason": reason,
           "search_query": search_query}

    # ── Stage 3a: DIRECT — casual/greeting with history ───────────────────
    if intent == "DIRECT":
        messages = (
            [SystemMessage(content=CHITCHAT_SYSTEM_PROMPT)]
            + history_msgs
            + [HumanMessage(content=query)]
        )
        for chunk in llm_streamer.stream(messages):
            if chunk.content:
                yield {"type": "token", "content": chunk.content}
        yield {"type": "sources", "sources": []}
        return

    # ── Stage 3b: OUT_OF_SCOPE — static decline, no LLM / Pinecone ────────
    if intent == "OUT_OF_SCOPE":
        decline_msg = OUT_OF_SCOPE_RESPONSE.get(language, OUT_OF_SCOPE_RESPONSE["en"])
        yield {"type": "token", "content": decline_msg}
        yield {"type": "sources", "sources": []}
        return

    # ── Stage 3c: RETRIEVAL — history-aware RAG ────────────────────────────
    parsed = _parse_query(query)
    resolved_namespace = namespace or detect_namespace(query, default=DEFAULT_NAMESPACE)

    retrieve_state: RAGState = {
        "query": search_query,           # reformulated query improves retrieval
        "namespace": resolved_namespace,
        "chapter_filter": parsed.chapter,
        "verse_filter": parsed.verse,
        "response_language": language,
        "want_sanskrit": parsed.want_sanskrit,
    }
    retrieve_result = retrieve_node(retrieve_state)

    context = retrieve_result["context"]
    sources = retrieve_result["sources"]

    lang_instruction = LANGUAGE_INSTRUCTIONS.get(language, LANGUAGE_INSTRUCTIONS["en"])

    # Build messages: system → history → current query+context
    # History goes BEFORE the current RAG message so the model sees the
    # conversation flow naturally, then the new context + question.
    system_msg  = SYSTEM_PROMPT.format(language_instruction=lang_instruction)
    current_msg = RAG_USER_MESSAGE.format(context=context, query=query)
    messages = (
        [SystemMessage(content=system_msg)]
        + history_msgs
        + [HumanMessage(content=current_msg)]
    )

    stream_config = {
        "metadata": {
            "intent": intent,
            "original_query": query,
            "search_query": search_query,
            "route_reason": reason,
            "history_turns": len(history_msgs) // 2,
            "retrieval_sources": [s["chunk_id"] for s in sources],
            "retrieval_context_chars": len(context),
            "pinecone_namespace": resolved_namespace,
        }
    }

    for chunk in llm_streamer.stream(messages, config=stream_config):
        if chunk.content:
            yield {"type": "token", "content": chunk.content}

    yield {"type": "sources", "sources": sources}


def ask_stream(
    query: str,
    namespace: str = DEFAULT_NAMESPACE,
    language: str = "en",
    chat_history: list[dict] | None = None,
    cerebras_api_key: str | None = None,
):
    """
    Generator that yields token-by-token from the LLM.

    Args:
        query:            The user's question.
        namespace:        Pinecone namespace (auto-detected from query if not given).
        language:         UI-selected response language ("en" or "hi").
        chat_history:     Previous messages from st.session_state (all except current).
        cerebras_api_key: Optional user-supplied Cerebras key; falls back to .env.
    """
    yield from _sanatma_rag_turn(query, namespace, language, chat_history, cerebras_api_key)
