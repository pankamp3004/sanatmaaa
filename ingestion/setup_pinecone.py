"""
Create the Pinecone serverless index (idempotent — safe to re-run).

Usage:
    python -m ingestion.setup_pinecone
"""

import sys
import os

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from pinecone import Pinecone, ServerlessSpec

from config.settings import (
    PINECONE_API_KEY,
    PINECONE_INDEX_NAME,
    PINECONE_CLOUD,
    PINECONE_REGION,
    EMBEDDING_DIMENSION,
    validate_ingestion,
)


def setup_index():
    validate_ingestion()
    pc = Pinecone(api_key=PINECONE_API_KEY)

    existing = [i.name for i in pc.list_indexes()]
    if PINECONE_INDEX_NAME in existing:
        print(f"[pinecone] Index '{PINECONE_INDEX_NAME}' already exists — skipping.")
    else:
        print(f"[pinecone] Creating index '{PINECONE_INDEX_NAME}' ...")
        pc.create_index(
            name=PINECONE_INDEX_NAME,
            dimension=EMBEDDING_DIMENSION,
            metric="cosine",
            spec=ServerlessSpec(cloud=PINECONE_CLOUD, region=PINECONE_REGION),
        )
        print("[pinecone] Index created.")

    index = pc.Index(PINECONE_INDEX_NAME)
    stats = index.describe_index_stats()
    print(f"[pinecone] Stats: {stats}")
    return index


if __name__ == "__main__":
    setup_index()
