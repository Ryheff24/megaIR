"""Interface contract tests for BaseEmbedder implementations."""

import inspect

import pytest

from backend.app.embedding.base import BaseEmbedder
from backend.app.embedding.sentence_transformers import LocalEmbedder


EMBEDDER_IMPLEMENTATIONS = [LocalEmbedder]


@pytest.mark.interface
@pytest.mark.parametrize("cls", EMBEDDER_IMPLEMENTATIONS, ids=lambda c: c.__name__)
def test_is_base_embedder_subclass(cls):
    """All embedder implementations must be subclasses of BaseEmbedder."""
    assert issubclass(cls, BaseEmbedder)


@pytest.mark.interface
@pytest.mark.parametrize("cls", EMBEDDER_IMPLEMENTATIONS, ids=lambda c: c.__name__)
def test_has_embed_method(cls):
    """All implementations must have embed method."""
    assert hasattr(cls, "embed")
    sig = inspect.signature(cls.embed)
    params = list(sig.parameters.keys())
    assert "texts" in params
    assert "text_type" in params


@pytest.mark.interface
@pytest.mark.parametrize("cls", EMBEDDER_IMPLEMENTATIONS, ids=lambda c: c.__name__)
def test_embed_is_async(cls):
    """embed() must be an async method."""
    assert inspect.iscoroutinefunction(cls.embed)


@pytest.mark.interface
@pytest.mark.parametrize("cls", EMBEDDER_IMPLEMENTATIONS, ids=lambda c: c.__name__)
def test_has_dimension_property(cls):
    """All implementations must have dimension property."""
    # Check it's defined as a property on the class
    assert hasattr(cls, "dimension")


@pytest.mark.interface
@pytest.mark.parametrize("cls", EMBEDDER_IMPLEMENTATIONS, ids=lambda c: c.__name__)
def test_has_model_name_property(cls):
    """All implementations must have model_name property."""
    assert hasattr(cls, "model_name")


@pytest.mark.interface
def test_local_embedder_model_name():
    """LocalEmbedder should report its model name."""
    embedder = LocalEmbedder(model_id="sentence-transformers/all-MiniLM-L6-v2")
    assert embedder.model_name == "sentence-transformers/all-MiniLM-L6-v2"
