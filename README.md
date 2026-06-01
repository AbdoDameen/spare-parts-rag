# 🔧 Spare Parts RAG

**Vector search over your spare parts catalogue.**

Describe a part in plain English — the system finds the right match from your Excel-based parts list using semantic search. No part numbers required.

## How it works

```
User: "heating element for a Samsung oven"
           ↓
   sentence-transformers (local, free)
           ↓
   ChromaDB vector search
           ↓
   Returns: matching parts with similarity scores
```

## Quick Start

```bash
# 1. Install dependencies
pip install -r requirements.txt

# 2. Point config.yaml at your Excel files
#    (edit ingestion.source_dir in config.yaml)

# 3. Ingest your data
python ingestor.py

# 4. Launch the web UI
streamlit run app.py
```

## What you get

- **Streamlit web UI** — search box, results with relevance scores
- **CLI ingestor** — batch-indexes Excel files from a directory
- **Auto-detects column headers** — handles different formats across files
- **Local embeddings** — all-MiniLM-L6-v2, runs on CPU, no API costs
- **Persistent vector store** — index once, search many times

## File Structure

```
spare-parts-rag/
├── app.py              ← Streamlit web UI
├── ingestor.py         ← CLI for batch ingestion
├── config.yaml         ← Point this at your data directory
├── requirements.txt
├── src/
│   ├── config.py       ← Config loader
│   ├── embedder.py     ← sentence-transformers wrapper
│   ├── db.py           ← ChromaDB wrapper
│   ├── ingest.py       ← Excel parser + embedding pipeline
│   └── query.py        ← Search logic
└── chroma_db/          ← Created on first ingest (gitignored)
```

## Data Format

The system reads **.xlsx** and **.xls** files and auto-detects columns by name.
Expected columns: part number/code, description/name, quantity, and optionally model/compatibility info.

Place your files in the directory specified in `config.yaml` (`ingestion.source_dir`), then run `python ingestor.py`.

## CLI Commands

```bash
python ingestor.py                    # Ingest from configured directory
python ingestor.py --source /my/path  # Override source dir
python ingestor.py --reset            # Clear DB and re-ingest
python ingestor.py --status           # Show how many parts are indexed
```
