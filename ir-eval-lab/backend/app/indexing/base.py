"""Abstract base class for search indexes."""

from abc import ABC, abstractmethod


class BaseIndex(ABC):
    """Interface for all index implementations."""

    @abstractmethod
    async def index_documents(self, documents: list[dict]) -> int:
        """Index a list of documents. Returns the number indexed."""
        ...

    @abstractmethod
    async def search(self, query: str, top_k: int = 10) -> list[dict]:
        """Search the index. Returns ranked list of {doc_id, score, rank}."""
        ...

    @abstractmethod
    async def delete_index(self) -> None:
        """Delete all indexed data."""
        ...

    @abstractmethod
    async def document_count(self) -> int:
        """Return the number of documents in the index."""
        ...
