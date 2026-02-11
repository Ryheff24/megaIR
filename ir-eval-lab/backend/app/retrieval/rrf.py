"""Reciprocal Rank Fusion (RRF) retrieval."""

from __future__ import annotations

from collections import defaultdict


def rrf_score(rankings: list[list[dict]], k: int = 60) -> list[dict]:
    """Fuse multiple ranked lists using Reciprocal Rank Fusion.

    Args:
        rankings: List of ranked result lists. Each result is {doc_id, score, rank}.
        k: RRF constant (default 60).

    Returns:
        Fused ranked list sorted by RRF score descending.
    """
    scores: dict[str, float] = defaultdict(float)

    for ranking in rankings:
        for result in ranking:
            doc_id = result["doc_id"]
            rank = result["rank"]
            scores[doc_id] += 1.0 / (k + rank)

    # Sort by fused score descending
    sorted_docs = sorted(scores.items(), key=lambda x: x[1], reverse=True)

    return [
        {"doc_id": doc_id, "score": score, "rank": rank}
        for rank, (doc_id, score) in enumerate(sorted_docs, start=1)
    ]


class RRFRetriever:
    """Combines multiple retrievers using Reciprocal Rank Fusion."""

    def __init__(self, retrievers: list, rrf_k: int = 60) -> None:
        """
        Args:
            retrievers: List of retriever objects (each with an async `retrieve` method).
            rrf_k: RRF constant.
        """
        self._retrievers = retrievers
        self._rrf_k = rrf_k

    async def retrieve(self, query: str, top_k: int = 10, **kwargs) -> list[dict]:
        """Retrieve from all retrievers and fuse with RRF."""
        rankings = []
        for retriever in self._retrievers:
            results = await retriever.retrieve(query, top_k=top_k, **kwargs)
            rankings.append(results)

        fused = rrf_score(rankings, k=self._rrf_k)
        return fused[:top_k]
