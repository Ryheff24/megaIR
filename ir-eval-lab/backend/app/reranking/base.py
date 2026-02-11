"""Abstract base class for reranking models."""

from abc import ABC, abstractmethod


class BaseReranker(ABC):
    """Interface for all reranker implementations."""

    @abstractmethod
    async def rerank(self, query: str, documents: list[dict], top_k: int = 10) -> list[dict]:
        """Rerank documents for a query. Returns sorted list of {doc_id, score, rank, text?}."""
        ...

    @property
    @abstractmethod
    def model_name(self) -> str:
        """Canonical model name."""
        ...
