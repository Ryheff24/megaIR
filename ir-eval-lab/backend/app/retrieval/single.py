"""Single retriever — one index search + optional reranking."""

from __future__ import annotations

from backend.app.indexing.base import BaseIndex
from backend.app.reranking.base import BaseReranker


class SingleRetriever:
    """Runs a single index search with optional reranking."""

    def __init__(
        self,
        index: BaseIndex,
        reranker: BaseReranker | None = None,
        rerank_top_k: int = 10,
    ) -> None:
        self._index = index
        self._reranker = reranker
        self._rerank_top_k = rerank_top_k

    async def retrieve(
        self,
        query: str,
        top_k: int = 10,
        query_vector: list[float] | None = None,
    ) -> list[dict]:
        """Retrieve documents for a query.

        For vector indexes, pass query_vector as well.
        """
        # Initial retrieval
        if query_vector is not None:
            # Qdrant-style: pass vector through search kwargs
            results = await self._index.search(query, top_k=top_k, query_vector=query_vector)
        else:
            results = await self._index.search(query, top_k=top_k)

        # Optional reranking
        if self._reranker is not None and results:
            results = await self._reranker.rerank(
                query, results, top_k=self._rerank_top_k
            )

        return results
