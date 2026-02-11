"""Tests for BM25 index."""

import pytest

from backend.app.indexing.bm25_rank import BM25Index


@pytest.mark.unit
@pytest.mark.asyncio
async def test_bm25_index_and_search():
    index = BM25Index()
    docs = [
        {"doc_id": "1", "text": "The quick brown fox jumps over the lazy dog"},
        {"doc_id": "2", "text": "Machine learning is a subset of artificial intelligence"},
        {"doc_id": "3", "text": "Information retrieval systems help users find relevant documents"},
    ]
    count = await index.index_documents(docs)
    assert count == 3

    results = await index.search("information retrieval", top_k=2)
    assert len(results) > 0
    assert results[0]["doc_id"] == "3"  # Most relevant
    assert results[0]["rank"] == 1
    assert results[0]["score"] > 0


@pytest.mark.unit
@pytest.mark.asyncio
async def test_bm25_document_count():
    index = BM25Index()
    assert await index.document_count() == 0

    docs = [
        {"doc_id": "1", "text": "Hello world"},
        {"doc_id": "2", "text": "Goodbye world"},
    ]
    await index.index_documents(docs)
    assert await index.document_count() == 2


@pytest.mark.unit
@pytest.mark.asyncio
async def test_bm25_delete_index():
    index = BM25Index()
    docs = [{"doc_id": "1", "text": "Some text"}]
    await index.index_documents(docs)
    assert await index.document_count() == 1

    await index.delete_index()
    assert await index.document_count() == 0

    results = await index.search("text", top_k=5)
    assert results == []
