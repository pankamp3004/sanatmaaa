"""
Pinecone retriever — embed the query and search with namespace + metadata filters.
Returns raw results with full metadata (all chunk fields).
"""

from pinecone import Pinecone
from langsmith import traceable

from config.settings import (
    PINECONE_API_KEY,
    PINECONE_INDEX_NAME,
    DEFAULT_NAMESPACE,
    TOP_K,
)
from core.embeddings import get_embedding_model

_index = None


def _get_index():
    global _index
    if _index is None:
        _index = Pinecone(api_key=PINECONE_API_KEY).Index(PINECONE_INDEX_NAME)
    return _index


@traceable(
    name="pinecone_vector_search",
    run_type="retriever",
    metadata={"retriever": "pinecone"},
)
def retrieve(
    query: str,
    top_k: int = TOP_K,
    namespace: str = DEFAULT_NAMESPACE,
    chapter: int | None = None,
    verse: int | None = None,
) -> list[dict]:
    """
    Embed the query and search Pinecone.

    Returns a list of dicts, each containing:
        chunk_id, score, and all metadata fields
        (sanskrit, english, hindi, commentary_hi, commentary_en, etc.)
    """
    embedder = get_embedding_model()
    q_vec = embedder.embed_query(query)

    pc_filter: dict = {}
    if chapter is not None:
        pc_filter["chapter"] = {"$eq": chapter}
    if verse is not None:
        pc_filter["verse"] = {"$eq": verse}

    index = _get_index()
    results = index.query(
        vector=q_vec,
        top_k=top_k,
        include_metadata=True,
        namespace=namespace,
        filter=pc_filter if pc_filter else None,
    )

    enriched = []
    for match in results.matches:
        doc = {
            "chunk_id": match.id,
            "score": round(match.score, 4),
        }
        doc.update(match.metadata or {})
        enriched.append(doc)

    return enriched
