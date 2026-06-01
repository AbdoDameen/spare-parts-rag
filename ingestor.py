#!/usr/bin/env python3
"""
Spare Parts RAG — Ingestion CLI

Usage:
  python ingestor.py                    # Ingest from config.yaml source_dir
  python ingestor.py --source /path     # Override source directory
  python ingestor.py --reset            # Clear existing vector DB before ingesting
  python ingestor.py --status           # Show what's in the vector DB
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

# Add project root to path
sys.path.insert(0, str(Path(__file__).parent))

from src.config import load_config
from src.db import VectorDB
from src.embedder import Embedder
from src.ingest import ingest_directory, get_ingestion_summary


def main():
    parser = argparse.ArgumentParser(description="Ingest spare parts Excel files into the vector database")
    parser.add_argument("--source", help="Override source directory (default: from config.yaml)")
    parser.add_argument("--reset", action="store_true", help="Clear existing vector DB before ingesting")
    parser.add_argument("--status", action="store_true", help="Show current vector DB status")
    args = parser.parse_args()

    cfg = load_config()

    # Init components
    embed_cfg = cfg.get("embedding", {})
    embedder = Embedder(
        model_name=embed_cfg.get("model", "all-MiniLM-L6-v2"),
        device=embed_cfg.get("device", "cpu"),
    )

    store_cfg = cfg.get("vector_store", {})
    db = VectorDB(
        persist_dir=store_cfg.get("persist_dir", "chroma_db"),
        collection_name=store_cfg.get("collection_name", "spare_parts"),
    )

    if args.status:
        summary = get_ingestion_summary(db)
        print(f"Vector DB: {summary['total_parts']} parts indexed")
        return

    if args.reset:
        print("Resetting vector database...")
        db.reset(confirm=True)
        print("Done.")

    source_dir = args.source or cfg.get("ingestion", {}).get("source_dir", "")
    if not source_dir:
        print("Error: No source directory specified. Set it in config.yaml or pass --source")
        sys.exit(1)

    ingest_directory(source_dir, embedder, db)


if __name__ == "__main__":
    main()
