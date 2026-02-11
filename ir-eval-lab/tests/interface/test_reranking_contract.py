"""Interface contract tests for BaseReranker implementations."""

import inspect

import pytest

from backend.app.reranking.base import BaseReranker
from backend.app.reranking.flashrank_reranker import FlashRankReranker


RERANKER_IMPLEMENTATIONS = [FlashRankReranker]


@pytest.mark.interface
@pytest.mark.parametrize("cls", RERANKER_IMPLEMENTATIONS, ids=lambda c: c.__name__)
def test_is_base_reranker_subclass(cls):
    """All reranker implementations must be subclasses of BaseReranker."""
    assert issubclass(cls, BaseReranker)


@pytest.mark.interface
@pytest.mark.parametrize("cls", RERANKER_IMPLEMENTATIONS, ids=lambda c: c.__name__)
def test_has_rerank_method(cls):
    """All implementations must have rerank method."""
    assert hasattr(cls, "rerank")
    sig = inspect.signature(cls.rerank)
    params = list(sig.parameters.keys())
    assert "query" in params
    assert "documents" in params
    assert "top_k" in params


@pytest.mark.interface
@pytest.mark.parametrize("cls", RERANKER_IMPLEMENTATIONS, ids=lambda c: c.__name__)
def test_rerank_is_async(cls):
    """rerank() must be an async method."""
    assert inspect.iscoroutinefunction(cls.rerank)


@pytest.mark.interface
@pytest.mark.parametrize("cls", RERANKER_IMPLEMENTATIONS, ids=lambda c: c.__name__)
def test_has_model_name_property(cls):
    """All implementations must have model_name property."""
    assert hasattr(cls, "model_name")


@pytest.mark.interface
def test_flashrank_reranker_model_name():
    """FlashRankReranker should report its model name."""
    reranker = FlashRankReranker(model_name="flashrank")
    assert reranker.model_name == "flashrank"
