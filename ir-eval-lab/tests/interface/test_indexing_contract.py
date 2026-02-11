"""Interface contract tests for BaseIndex implementations."""

import inspect

import pytest

from backend.app.indexing.base import BaseIndex
from backend.app.indexing.bm25_rank import BM25Index
from backend.app.indexing.elasticsearch_index import ElasticsearchIndex
from backend.app.indexing.qdrant_index import QdrantIndex


INDEX_IMPLEMENTATIONS = [BM25Index, ElasticsearchIndex, QdrantIndex]


@pytest.mark.interface
@pytest.mark.parametrize("cls", INDEX_IMPLEMENTATIONS, ids=lambda c: c.__name__)
def test_is_base_index_subclass(cls):
    """All index implementations must be subclasses of BaseIndex."""
    assert issubclass(cls, BaseIndex)


@pytest.mark.interface
@pytest.mark.parametrize("cls", INDEX_IMPLEMENTATIONS, ids=lambda c: c.__name__)
def test_has_index_documents_method(cls):
    """All implementations must have index_documents method."""
    assert hasattr(cls, "index_documents")
    sig = inspect.signature(cls.index_documents)
    params = list(sig.parameters.keys())
    assert "documents" in params


@pytest.mark.interface
@pytest.mark.parametrize("cls", INDEX_IMPLEMENTATIONS, ids=lambda c: c.__name__)
def test_has_search_method(cls):
    """All implementations must have search method."""
    assert hasattr(cls, "search")
    sig = inspect.signature(cls.search)
    params = list(sig.parameters.keys())
    assert "query" in params
    assert "top_k" in params


@pytest.mark.interface
@pytest.mark.parametrize("cls", INDEX_IMPLEMENTATIONS, ids=lambda c: c.__name__)
def test_has_delete_index_method(cls):
    """All implementations must have delete_index method."""
    assert hasattr(cls, "delete_index")


@pytest.mark.interface
@pytest.mark.parametrize("cls", INDEX_IMPLEMENTATIONS, ids=lambda c: c.__name__)
def test_has_document_count_method(cls):
    """All implementations must have document_count method."""
    assert hasattr(cls, "document_count")


@pytest.mark.interface
@pytest.mark.parametrize("cls", INDEX_IMPLEMENTATIONS, ids=lambda c: c.__name__)
def test_methods_are_async(cls):
    """All interface methods must be async."""
    for method_name in ["index_documents", "search", "delete_index", "document_count"]:
        method = getattr(cls, method_name)
        assert inspect.iscoroutinefunction(method), (
            f"{cls.__name__}.{method_name} must be async"
        )
