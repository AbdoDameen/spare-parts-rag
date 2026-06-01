"""
Query module — takes a natural language query and returns the best-matching parts.
"""
from __future__ import annotations

from typing import Any, Optional

from src.db import VectorDB
from src.embedder import Embedder


def search_parts(
    query_text: str,
    embedder: Embedder,
    db: VectorDB,
    top_k: int = 10,
    min_score: float = 0.3,
) -> list[dict[str, Any]]:
    """
    Search for spare parts matching a free-text description.
    Returns a list of results sorted by relevance, each containing:
      - part_number, description, model, source_file
      - score (cosine similarity, 0-1 where 1 = exact match)
    """
    # Embed the query
    query_vec = embedder.encode_query(query_text)

    # Query the vector store
    results = db.query(query_embedding=query_vec, top_k=top_k)

    if not results["ids"] or not results["ids"][0]:
        return []

    parsed = []
    for i in range(len(results["ids"][0])):
        distance = results["distances"][0][i] if results["distances"] else 1.0
        # ChromaDB returns cosine distance (0 = identical, 2 = opposite)
        # Convert to similarity score (1 = identical)
        score = 1.0 - (distance / 2.0)

        if score < min_score:
            continue

        meta = results["metadatas"][0][i] if results["metadatas"] else {}
        doc = results["documents"][0][i] if results["documents"] else ""

        parsed.append({
            "part_number": meta.get("part_number", ""),
            "description": meta.get("description", ""),
            "model": meta.get("model", ""),
            "source_file": meta.get("source_file", ""),
            "quantity": meta.get("quantity", ""),
            "document": doc,
            "score": round(score, 4),
        })

    return parsed


def format_results(results: list[dict[str, Any]], query: str) -> str:
    """Format search results as a readable string."""
    if not results:
        return "No matching parts found."

    lines = [f"Results for: \"{query}\"", "─" * 60]
    for i, r in enumerate(results, 1):
        lines.append(f"\n{i}. {r['part_number']}  (score: {r['score']:.3f})")
        if r["description"]:
            lines.append(f"   Description: {r['description']}")
        if r["model"]:
            lines.append(f"   Model: {r['model']}")
        if r.get("quantity"):
            lines.append(f"   Qty: {r['quantity']}")
        if r["source_file"]:
            lines.append(f"   Source: {r['source_file']}")
    return "\n".join(lines)
