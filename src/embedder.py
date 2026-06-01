"""
Embedding module — wraps sentence-transformers for generating
vector embeddings from part descriptions and queries.
"""
from __future__ import annotations

from functools import lru_cache
from typing import Optional

from sentence_transformers import SentenceTransformer


class Embedder:
    """Lightweight wrapper around a sentence-transformers model."""

    def __init__(self, model_name: str = "all-MiniLM-L6-v2", device: str = "cpu"):
        self.model_name = model_name
        self.device = device
        self._model: Optional[SentenceTransformer] = None

    @property
    def model(self) -> SentenceTransformer:
        if self._model is None:
            self._model = SentenceTransformer(self.model_name, device=self.device)
        return self._model

    def encode(self, texts: list[str]) -> list[list[float]]:
        """Encode a list of texts into a list of embedding vectors."""
        embeddings = self.model.encode(texts, show_progress_bar=False)
        return embeddings.tolist()

    def encode_query(self, query: str) -> list[float]:
        """Encode a single query string."""
        return self.encode([query])[0]

    @property
    def dimension(self) -> int:
        """Return the embedding dimension of the loaded model."""
        return self.model.get_sentence_embedding_dimension()
