# Sanatma — Bhagavad Gita RAG Chatbot

Semantic Q&A over the Bhagavad Gita — including **indirect life questions** (stress, conflict, duty, low mood) answered with Gita-based wisdom, citations, and relatable examples — plus bilingual (Hindi/English) support, verse lookup, and Sanskrit on request.

**Stack:** Pinecone · SentenceTransformers · Cerebras · LangGraph · Streamlit

## Setup

```bash
# 1. Create virtual environment
python -m venv .venv
.venv\Scripts\activate        # Windows
# source .venv/bin/activate   # macOS/Linux

# 2. Install dependencies
pip install -r requirements.txt

# 3. Configure environment
cp .env.example .env
# Edit .env with your PINECONE_API_KEY and CEREBRAS_API_KEY
```

## Ingestion

Run once to create the Pinecone index and upsert all 700 Gita verses:

```bash
# Create index (idempotent)
python -m ingestion.setup_pinecone

# Ingest data (validates, embeds, and upserts)
python -m ingestion.ingest

# Dry-run first to validate data without uploading
python -m ingestion.ingest --dry-run
```

## Run the Chatbot

```bash
streamlit run app/streamlit_app.py
```

## Project Structure

```
├── app/                  Streamlit chat UI
├── config/               Environment configuration
├── core/                 Embedding model, LLM, and prompts
├── data/row/gita/        Source JSON (18 chapters, gitignored)
├── ingestion/            Pinecone index setup + data ingestion
├── retrieval/            Pinecone retriever + LangGraph RAG pipeline
└── utils/                Query parsing (chapter/verse extraction)
```

## Adding Future Scriptures

1. Place JSON data in `data/row/<scripture_name>/`
2. Run ingestion with a custom namespace: `python -m ingestion.ingest --namespace <name>`
3. Add the namespace to the Streamlit sidebar's scripture selector
