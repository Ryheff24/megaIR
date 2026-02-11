"""Tests for HPCClient."""

from unittest.mock import AsyncMock, patch

import httpx
import numpy as np
import pytest

from backend.app.hpc.client import HPCClient, HPCConfig


@pytest.fixture
def hpc_config():
    return HPCConfig(
        worker_url="http://test-hpc:9000",
        auth_token="test-token",
        timeout=10.0,
        max_retries=2,
        retry_delay=0.01,
    )


@pytest.mark.unit
@pytest.mark.asyncio
async def test_health_check_success(hpc_config):
    """Test successful health check."""
    client = HPCClient(config=hpc_config)

    mock_response = httpx.Response(200, json={"status": "healthy", "gpu_available": True})

    with patch.object(client, "_get_client") as mock_get:
        mock_http = AsyncMock()
        mock_http.get = AsyncMock(return_value=mock_response)
        mock_get.return_value = mock_http

        result = await client.health_check()
        assert result["status"] == "healthy"
        assert result["gpu_available"] is True


@pytest.mark.unit
@pytest.mark.asyncio
async def test_health_check_failure(hpc_config):
    """Test health check when worker is unreachable."""
    client = HPCClient(config=hpc_config)

    with patch.object(client, "_get_client") as mock_get:
        mock_http = AsyncMock()
        mock_http.get = AsyncMock(side_effect=httpx.ConnectError("Connection refused"))
        mock_get.return_value = mock_http

        result = await client.health_check()
        assert result["status"] == "unhealthy"
        assert "error" in result


@pytest.mark.unit
@pytest.mark.asyncio
async def test_embed_success(hpc_config):
    """Test successful embedding request."""
    client = HPCClient(config=hpc_config)

    embeddings = [[0.1, 0.2, 0.3], [0.4, 0.5, 0.6]]
    mock_response = httpx.Response(200, json={"embeddings": embeddings})

    with patch.object(client, "_get_client") as mock_get:
        mock_http = AsyncMock()
        mock_http.post = AsyncMock(return_value=mock_response)
        mock_get.return_value = mock_http

        result = await client.embed("test-model", ["hello", "world"])
        assert isinstance(result, np.ndarray)
        assert result.shape == (2, 3)


@pytest.mark.unit
@pytest.mark.asyncio
async def test_embed_retry(hpc_config):
    """Test embed retries on failure then succeeds."""
    client = HPCClient(config=hpc_config)

    embeddings = [[0.1, 0.2, 0.3]]
    mock_response_ok = httpx.Response(200, json={"embeddings": embeddings})
    mock_response_err = httpx.Response(500, json={"error": "internal"})
    mock_response_err.status_code = 500

    with patch.object(client, "_get_client") as mock_get:
        mock_http = AsyncMock()
        # First call raises, second succeeds
        mock_http.post = AsyncMock(
            side_effect=[httpx.HTTPStatusError("500", request=httpx.Request("POST", "http://test"), response=mock_response_err), mock_response_ok]
        )
        mock_get.return_value = mock_http

        result = await client.embed("test-model", ["hello"])
        assert isinstance(result, np.ndarray)
        assert result.shape == (1, 3)
        assert mock_http.post.call_count == 2


@pytest.mark.unit
@pytest.mark.asyncio
async def test_rerank_success(hpc_config):
    """Test successful rerank request."""
    client = HPCClient(config=hpc_config)

    reranked = [
        {"doc_id": "d1", "score": 0.95, "rank": 1},
        {"doc_id": "d2", "score": 0.85, "rank": 2},
    ]
    mock_response = httpx.Response(200, json={"rankings": reranked})

    with patch.object(client, "_get_client") as mock_get:
        mock_http = AsyncMock()
        mock_http.post = AsyncMock(return_value=mock_response)
        mock_get.return_value = mock_http

        doc_ids = ["d1", "d2"]
        doc_texts = ["A", "B"]
        result = await client.rerank("test-reranker", "query", doc_ids, doc_texts, top_k=2)
        assert len(result) == 2
        assert result[0]["doc_id"] == "d1"
