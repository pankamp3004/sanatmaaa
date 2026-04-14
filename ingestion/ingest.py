"""
Ingestion pipeline — load Gita chapter JSONs, embed, and upsert to Pinecone.

All chunk content is stored as Pinecone metadata (no S3).
Each scripture lives in its own Pinecone namespace.

Usage:
    python -m ingestion.ingest
    python -m ingestion.ingest --dry-run
    python -m ingestion.ingest --namespace bhagavad-gita
"""

import sys
import os
import json
import glob
import argparse
import time

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from sentence_transformers import SentenceTransformer
from pinecone import Pinecone
from tqdm import tqdm

from config.settings import (
    PINECONE_API_KEY,
    PINECONE_INDEX_NAME,
    EMBEDDING_MODEL,
    DEFAULT_NAMESPACE,
    validate_ingestion,
)

BATCH_SIZE = 50
EMBED_BATCH = 64
DATA_GLOB = os.path.join(
    os.path.dirname(__file__), "..", "data", "row", "gita", "chapter_*.json"
)

METADATA_FIELDS = [
    "scripture",
    "category",
    "sub_category",
    "chapter",
    "verse",
    "chunk_type",
    "sanskrit",
    "transliteration",
    "hindi",
    "english",
    "commentary_hi",
    "commentary_en",
]

# Pinecone free tier: 40KB metadata limit per vector.
# Devanagari is 3 bytes/char in UTF-8, so commentary_hi must be limited tightly.
# English is 1 byte/char, so commentary_en can be larger.
# Budget: ~10KB commentary_en + ~8KB commentary_hi + ~3KB other fields ≈ 21KB (safe)
COMMENTARY_EN_LIMIT = 10_000   # chars → ~10KB
COMMENTARY_HI_LIMIT = 2_500    # chars → ~7.5KB (Devanagari @ ~3 bytes/char)


def load_all_chunks(glob_pattern: str) -> list[dict]:
    files = sorted(glob.glob(glob_pattern))
    if not files:
        raise FileNotFoundError(
            f"No files matched: {glob_pattern}\n"
            "Ensure the data/row/gita/ folder contains chapter_*.json files."
        )
    print(f"[load] Found {len(files)} chapter files.")
    chunks = []
    for fp in files:
        with open(fp, encoding="utf-8") as f:
            data = json.load(f)
        if isinstance(data, list):
            chunks.extend(data)
        else:
            chunks.append(data)
    print(f"[load] Total chunks: {len(chunks)}")
    return chunks


def build_vector(chunk: dict, vector: list[float]) -> dict:
    metadata = {}
    for key in METADATA_FIELDS:
        val = chunk.get(key)
        if val is None:
            continue
        if key == "commentary_en" and isinstance(val, str):
            val = val[:COMMENTARY_EN_LIMIT]
        elif key == "commentary_hi" and isinstance(val, str):
            val = val[:COMMENTARY_HI_LIMIT]
        metadata[key] = val
    return {
        "id": chunk["chunk_id"],
        "values": vector,
        "metadata": metadata,
    }


def run(dry_run: bool = False, namespace: str = DEFAULT_NAMESPACE):
    validate_ingestion()

    print(f"[config] Index: {PINECONE_INDEX_NAME}  |  Namespace: {namespace}")
    print(f"[config] Embedding model: {EMBEDDING_MODEL}")

    model = SentenceTransformer(EMBEDDING_MODEL)
    pc_index = Pinecone(api_key=PINECONE_API_KEY).Index(PINECONE_INDEX_NAME)
    chunks = load_all_chunks(DATA_GLOB)

    ids = [c["chunk_id"] for c in chunks]
    if len(ids) != len(set(ids)):
        dupes = {x for x in ids if ids.count(x) > 1}
        raise ValueError(f"Duplicate chunk_ids: {dupes}")
    print(f"[validate] All {len(ids)} chunk_ids are unique.")

    if dry_run:
        print("[dry-run] Validation passed. No data uploaded.")
        sample = chunks[0]
        print(f"[dry-run] Sample chunk_id: {sample['chunk_id']}")
        print(f"[dry-run] text_to_embed length: {len(sample.get('text_to_embed', ''))}")
        return

    total_upserted = 0
    pinecone_batch: list[dict] = []

    for i in tqdm(range(0, len(chunks), EMBED_BATCH), desc="Embedding + upsert"):
        batch = chunks[i : i + EMBED_BATCH]
        texts = [c.get("text_to_embed") or c.get("english", "") for c in batch]
        vectors = model.encode(texts, normalize_embeddings=True).tolist()

        for chunk, vec in zip(batch, vectors):
            pinecone_batch.append(build_vector(chunk, vec))

        while len(pinecone_batch) >= BATCH_SIZE:
            to_send = pinecone_batch[:BATCH_SIZE]
            pinecone_batch = pinecone_batch[BATCH_SIZE:]
            pc_index.upsert(vectors=to_send, namespace=namespace)
            total_upserted += len(to_send)
            time.sleep(0.05)

    if pinecone_batch:
        pc_index.upsert(vectors=pinecone_batch, namespace=namespace)
        total_upserted += len(pinecone_batch)

    print(f"\nIngestion complete.")
    print(f"  Vectors upserted : {total_upserted}")
    print(f"  Index             : {PINECONE_INDEX_NAME}")
    print(f"  Namespace         : {namespace}")

    stats = pc_index.describe_index_stats()
    print(f"  Total vectors     : {stats.total_vector_count}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Ingest Gita data into Pinecone")
    parser.add_argument("--dry-run", action="store_true", help="Validate only")
    parser.add_argument(
        "--namespace", default=DEFAULT_NAMESPACE, help="Pinecone namespace"
    )
    args = parser.parse_args()
    run(dry_run=args.dry_run, namespace=args.namespace)
