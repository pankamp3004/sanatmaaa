"""LLM singleton for Sanatma.

Two paths:
  • Default key (from .env): cached via lru_cache for cold-start savings.
  • Custom key (user-supplied at runtime): always a fresh instance, never cached.
"""

from functools import lru_cache

from langchain_cerebras import ChatCerebras

from config.settings import CEREBRAS_API_KEY, CEREBRAS_MODEL


@lru_cache(maxsize=2)
def _get_cached_llm(streaming: bool) -> ChatCerebras:
    """Return a cached ChatCerebras instance using the default API key."""
    return ChatCerebras(
        api_key=CEREBRAS_API_KEY,
        model=CEREBRAS_MODEL,
        temperature=0.3,
        max_tokens=1024,
        streaming=streaming,
    )


def get_llm(streaming: bool = True, api_key: str | None = None) -> ChatCerebras:
    """
    Return a ChatCerebras instance.

    Args:
        streaming: Enable token streaming.
        api_key:   Optional user-supplied key.  When provided a fresh (uncached)
                   instance is returned so the default cached instance is unaffected.
    """
    if api_key:
        return ChatCerebras(
            api_key=api_key,
            model=CEREBRAS_MODEL,
            temperature=0.3,
            max_tokens=1024,
            streaming=streaming,
        )
    return _get_cached_llm(streaming)
