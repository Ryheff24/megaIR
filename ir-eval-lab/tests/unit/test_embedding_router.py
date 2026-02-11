"""Tests for EmbeddingRouter."""

from unittest.mock import AsyncMock, MagicMock, patch

import numpy as np
import pytest

from backend.app.embedding.router import EmbeddingRouter
from backend.app.hpc.client import HPCClient


@pytest.mark.unit
@pytest.mark.asyncio
async def test_route_local_model():
    """Test routing to local embedder for a local model."""
    router = EmbeddingRouter(hpc_client=None)

    with patch("backend.app.embedding.router.LocalEmbedder") as MockEmbedder:
        mock_instance = MagicMock()
        mock_instance.embed = AsyncMock(
            return_value=np.array([[0.1, 0.2, 0.3]], dtype=np.float32)
        )
        MockEmbedder.return_value = mock_instance

        result = await router.route(
            "sentence-transformers/all-MiniLM-L6-v2",
            ["hello world"],
            text_type="query",
        )

        assert isinstance(result, np.ndarray)
        assert result.shape == (1, 3)


@pytest.mark.unit
@pytest.mark.asyncio
async def test_route_hpc_model():
    """Test routing to HPC for a GPU model."""
    mock_hpc = AsyncMock(spec=HPCClient)
    mock_hpc.embed = AsyncMock(
        return_value=np.array([[0.1] * 4096], dtype=np.float32)
    )

    router = EmbeddingRouter(hpc_client=mock_hpc)

    result = await router.route(
        "Alibaba-NLP/qwen3-embedding-8b",
        ["hello world"],
        text_type="query",
    )

    mock_hpc.embed.assert_called_once_with(
        model_name="Alibaba-NLP/qwen3-embedding-8b",
        texts=["hello world"],
        text_type="query",
    )
    assert isinstance(result, np.ndarray)
