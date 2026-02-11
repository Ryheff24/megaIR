"""FlashRank reranker implementation."""

from __future__ import annotations

from backend.app.reranking.base import BaseReranker


class FlashRankReranker(BaseReranker):
    """Reranker using the flashrank library (CPU, ultra-fast)."""

    def __init__(self, model_name: str = "flashrank") -> None:
        self._model_name = model_name
        self._ranker = None

    def _load_ranker(self):
        """Lazy-load the FlashRank model."""
        if self._ranker is None:
            from flashrank import Ranker, RerankRequest  # noqa: F401

            self._ranker = Ranker()

    async def rerank(self, query: str, documents: list[dict], top_k: int = 10) -> list[dict]:
        """Rerank documents for a query using FlashRank."""
        self._load_ranker()
        from flashrank import RerankRequest

        passages = [
            {"id": doc.get("doc_id", str(i)), "text": doc.get("text", "")}
            for i, doc in enumerate(documents)
        ]

        if not passages:
            return []

        rerank_request = RerankRequest(query=query, passages=passages)
        reranked = self._ranker.rerank(rerank_request)

        results = []
        for rank, item in enumerate(reranked[:top_k], start=1):
            results.append({
                "doc_id": item["id"],
                "score": float(item["score"]),
                "rank": rank,
                "text": item.get("text", ""),
            })
        return results

    @property
    def model_name(self) -> str:
        return self._model_name
