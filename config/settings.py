import os
from pathlib import Path

from dotenv import load_dotenv

# Load .env from repo root (works even if cwd is not the project folder, e.g. some Streamlit runs).
_ROOT = Path(__file__).resolve().parent.parent
load_dotenv(_ROOT / ".env")

# Hugging Face Hub — used by sentence-transformers when resolving / downloading models.
# Either name works; we normalize so huggingface_hub always sees a token.
_hf = os.getenv("HF_TOKEN") or os.getenv("HUGGINGFACE_HUB_TOKEN")
if _hf:
    os.environ["HF_TOKEN"] = _hf.strip()
    os.environ["HUGGINGFACE_HUB_TOKEN"] = _hf.strip()

# ── Pinecone ──────────────────────────────────────────────────────────────
PINECONE_API_KEY = os.getenv("PINECONE_API_KEY")
PINECONE_INDEX_NAME = os.getenv("PINECONE_INDEX_NAME", "sanatma")
PINECONE_CLOUD = os.getenv("PINECONE_CLOUD", "aws")
PINECONE_REGION = os.getenv("PINECONE_REGION", "us-east-1")

# ── Cerebras LLM ─────────────────────────────────────────────────────────
CEREBRAS_API_KEY = os.getenv("CEREBRAS_API_KEY")
# Public Cerebras inference IDs — see https://inference-docs.cerebras.ai/models
# Production: llama3.1-8b, gpt-oss-120b (not "llama-3.3-70b"; that id is not on Cerebras Cloud).
CEREBRAS_MODEL = os.getenv("CEREBRAS_MODEL", "llama3.1-8b")

# ── Embeddings ────────────────────────────────────────────────────────────
EMBEDDING_MODEL = os.getenv("EMBEDDING_MODEL", "all-MiniLM-L6-v2")
EMBEDDING_DIMENSION = int(os.getenv("EMBEDDING_DIMENSION", "384"))

# ── Retrieval ─────────────────────────────────────────────────────────────
# Slightly higher default helps indirect / life questions match more relevant verses.
TOP_K = int(os.getenv("TOP_K", "7"))

# ── Default namespace (extensible per-scripture) ──────────────────────────
DEFAULT_NAMESPACE = os.getenv("DEFAULT_NAMESPACE", "bhagavad-gita")


def validate_ingestion():
    """Validate env vars required for ingestion."""
    missing = [
        name
        for name, val in [
            ("PINECONE_API_KEY", PINECONE_API_KEY),
        ]
        if not val
    ]
    if missing:
        raise EnvironmentError(f"Missing env vars: {', '.join(missing)}")


def validate_runtime():
    """Validate env vars required for the chatbot runtime."""
    missing = [
        name
        for name, val in [
            ("PINECONE_API_KEY", PINECONE_API_KEY),
            ("CEREBRAS_API_KEY", CEREBRAS_API_KEY),
        ]
        if not val
    ]
    if missing:
        raise EnvironmentError(f"Missing env vars: {', '.join(missing)}")
