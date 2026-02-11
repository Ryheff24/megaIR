"""In-process BM25 index using rank_bm25."""

from __future__ import annotations

import re

from rank_bm25 import BM25Okapi

from backend.app.indexing.base import BaseIndex


def _tokenize(text: str) -> list[str]:
    """Simple whitespace + lowercase tokenizer."""
    return re.findall(r"\w+", text.lower())


class BM25Index(BaseIndex):
    """BM25 index backed by rank_bm25 (in-memory)."""

    def __init__(self) -> None:
        self._documents: list[dict] = []
        self._bm25: BM25Okapi | None = None
        self._tokenized_corpus: list[list[str]] = []

    async def index_documents(self, documents: list[dict]) -> int:
        """Index documents. Each dict must have 'doc_id' and 'text'."""
        self._documents = list(documents)
        self._tokenized_corpus = [_tokenize(doc.get("text", "")) for doc in self._documents]
        if self._tokenized_corpus:
            self._bm25 = BM25Okapi(self._tokenized_corpus)
        else:
            self._bm25 = None
        return len(self._documents)

    async def search(self, query: str, top_k: int = 10) -> list[dict]:
        """Search indexed documents using BM25."""
        if self._bm25 is None or not self._documents:
            return []

        tokenized_query = _tokenize(query)
        scores = self._bm25.get_scores(tokenized_query)

        # Get top-k indices sorted by score descending
        ranked_indices = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)[:top_k]

        results = []
        for rank, idx in enumerate(ranked_indices, start=1):
            if scores[idx] <= 0:
                continue
            results.append({
                "doc_id": self._documents[idx]["doc_id"],
                "score": float(scores[idx]),
                "rank": rank,
            })
        return results

    async def delete_index(self) -> None:
        """Clear all indexed data."""
        self._documents = []
        self._tokenized_corpus = []
        self._bm25 = None

    async def document_count(self) -> int:
        """Return the number of indexed documents."""
        return len(self._documents)
