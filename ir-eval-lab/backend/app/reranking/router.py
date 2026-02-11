"""Reranking router — delegates to local or HPC reranker based on model registry."""

from __future__ import annotations

from shared.model_registry import MODEL_REGISTRY, RunLocation
from backend.app.reranking.base import BaseReranker
from backend.app.reranking.flashrank_reranker import FlashRankReranker
from backend.app.hpc.client import HPCClient


class RerankingRouter:
    """Routes reranking requests to the appropriate backend (local or HPC)."""

    def __init__(self, hpc_client: HPCClient | None = None) -> None:
        self._local_rerankers: dict[str, BaseReranker] = {}
        self._hpc_client = hpc_client

    def _get_local_reranker(self, model_name: str) -> BaseReranker:
        if model_name not in self._local_rerankers:
            if model_name == "flashrank":
                self._local_rerankers[model_name] = FlashRankReranker(model_name=model_name)
            else:
                # Default to FlashRank for unknown local rerankers
                self._local_rerankers[model_name] = FlashRankReranker(model_name=model_name)
        return self._local_rerankers[model_name]

    async def rerank(
        self,
        model_name: str,
        query: str,
        documents: list[dict],
        top_k: int = 10,
    ) -> list[dict]:
        """Route reranking to local or HPC based on model registry."""
        spec = MODEL_REGISTRY.get(model_name)

        if spec is None or spec.location == RunLocation.LOCAL:
            reranker = self._get_local_reranker(model_name)
            return await reranker.rerank(query, documents, top_k=top_k)

        if spec.location == RunLocation.HPC:
            if self._hpc_client is None:
                raise RuntimeError(
                    f"Model '{model_name}' requires HPC but no HPCClient configured."
                )
            return await self._hpc_client.rerank(
                model_name=model_name, query=query, documents=documents, top_k=top_k
            )

        raise ValueError(f"Unknown run location for model '{model_name}': {spec.location}")
