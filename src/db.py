"""
ChromaDB wrapper — manages the vector store lifecycle.
"""
from __future__ import annotations

from pathlib import Path
from typing import Any, Optional

import chromadb


class VectorDB:
    """Thin wrapper around ChromaDB for part embeddings."""

    def __init__(self, persist_dir: str, collection_name: str = "spare_parts"):
        self.persist_dir = Path(persist_dir)
        self.persist_dir.mkdir(parents=True, exist_ok=True)

        self.client = chromadb.PersistentClient(path=str(self.persist_dir))
        self.collection_name = collection_name

    def get_or_create_collection(self):
        """Get existing collection or create a new one."""
        return self.client.get_or_create_collection(
            name=self.collection_name,
            metadata={"hnsw:space": "cosine"},
        )

    def add_parts(
        self,
        ids: list[str],
        embeddings: list[list[float]],
        metadatas: list[dict[str, Any]],
        documents: list[str],
    ) -> None:
        """Add parts to the vector store."""
        collection = self.get_or_create_collection()
        batch_size = 100
        for i in range(0, len(ids), batch_size):
            collection.add(
                ids=ids[i : i + batch_size],
                embeddings=embeddings[i : i + batch_size],
                metadatas=metadatas[i : i + batch_size],
                documents=documents[i : i + batch_size],
            )

    def query(
        self,
        query_embedding: list[float],
        top_k: int = 10,
        where: Optional[dict] = None,
    ) -> dict:
        """Query the vector store by embedding similarity."""
        collection = self.get_or_create_collection()
        results = collection.query(
            query_embeddings=[query_embedding],
            n_results=top_k,
            where=where,
            include=["metadatas", "documents", "distances"],
        )
        return results

    def count(self) -> int:
        """Return the number of parts in the collection."""
        collection = self.get_or_create_collection()
        return collection.count()

    def reset(self, confirm: bool = False) -> None:
        """Delete and recreate the collection."""
        if not confirm:
            raise RuntimeError("Must pass confirm=True to reset the DB")
        try:
            self.client.delete_collection(self.collection_name)
        except ValueError:
            pass  # collection didn't exist
