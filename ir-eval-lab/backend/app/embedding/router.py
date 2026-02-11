"""Embedding router — delegates to local or HPC embedder based on model registry."""

from __future__ import annotations

import numpy as np

from shared.model_registry import MODEL_REGISTRY, RunLocation, ModelType
from backend.app.embedding.sentence_transformers import LocalEmbedder
from backend.app.hpc.client import HPCClient


class EmbeddingRouter:
    """Routes embedding requests to the appropriate backend (local or HPC)."""

    def __init__(self, hpc_client: HPCClient | None = None) -> None:
        self._local_embedders: dict[str, LocalEmbedder] = {}
        self._hpc_client = hpc_client

    def _get_local_embedder(self, model_name: str) -> LocalEmbedder:
        if model_name not in self._local_embedders:
            self._local_embedders[model_name] = LocalEmbedder(model_id=model_name)
        return self._local_embedders[model_name]

    async def route(
        self, model_name: str, texts: list[str], text_type: str = "query"
    ) -> np.ndarray:
        """Route embedding to local or HPC based on model registry."""
        spec = MODEL_REGISTRY.get(model_name)

        if spec is None or spec.location == RunLocation.LOCAL:
            # Default to local
            embedder = self._get_local_embedder(model_name)
            return await embedder.embed(texts, text_type=text_type)

        if spec.location == RunLocation.HPC:
            if self._hpc_client is None:
                raise RuntimeError(
                    f"Model '{model_name}' requires HPC but no HPCClient configured."
                )
            return await self._hpc_client.embed(
                model_name=model_name, texts=texts, text_type=text_type
            )

        raise ValueError(f"Unknown run location for model '{model_name}': {spec.location}")
