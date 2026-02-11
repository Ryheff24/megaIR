"""Local sentence-transformers embedder."""

from __future__ import annotations

import numpy as np

from backend.app.embedding.base import BaseEmbedder


class LocalEmbedder(BaseEmbedder):
    """Embedder using sentence-transformers for local (CPU/MPS) models."""

    def __init__(self, model_id: str = "sentence-transformers/all-MiniLM-L6-v2") -> None:
        self._model_id = model_id
        self._model = None
        self._dimension: int | None = None

    def _load_model(self):
        """Lazy-load the sentence-transformers model."""
        if self._model is None:
            from sentence_transformers import SentenceTransformer

            self._model = SentenceTransformer(self._model_id)
            self._dimension = self._model.get_sentence_embedding_dimension()

    async def embed(self, texts: list[str], text_type: str = "query") -> np.ndarray:
        """Embed texts using the local model. Returns shape (n, dim)."""
        self._load_model()
        embeddings = self._model.encode(texts, convert_to_numpy=True, show_progress_bar=False)
        return np.asarray(embeddings, dtype=np.float32)

    @property
    def dimension(self) -> int:
        self._load_model()
        assert self._dimension is not None
        return self._dimension

    @property
    def model_name(self) -> str:
        return self._model_id
