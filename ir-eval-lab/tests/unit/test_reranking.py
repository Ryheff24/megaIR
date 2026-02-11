"""Tests for reranking router."""

from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from backend.app.reranking.base import BaseReranker
from backend.app.reranking.router import RerankingRouter
from backend.app.hpc.client import HPCClient


@pytest.mark.unit
@pytest.mark.asyncio
async def test_flashrank_reranker_interface():
    """Test that FlashRankReranker satisfies the BaseReranker interface."""
    from backend.app.reranking.flashrank_reranker import FlashRankReranker

    reranker = FlashRankReranker()
    assert isinstance(reranker, BaseReranker)
    assert reranker.model_name == "flashrank"


@pytest.mark.unit
@pytest.mark.asyncio
async def test_reranking_router_delegation():
    """Test that RerankingRouter delegates to HPC for HPC models."""
    mock_hpc = AsyncMock(spec=HPCClient)
    mock_hpc.rerank = AsyncMock(
        return_value=[
            {"doc_id": "d1", "score": 0.95, "rank": 1},
            {"doc_id": "d2", "score": 0.85, "rank": 2},
        ]
    )

    router = RerankingRouter(hpc_client=mock_hpc)

    docs = [
        {"doc_id": "d1", "text": "Hello world"},
        {"doc_id": "d2", "text": "Goodbye world"},
    ]

    # HPC model
    result = await router.rerank(
        model_name="BAAI/bge-reranker-v2-m3",
        query="greeting",
        documents=docs,
        top_k=2,
    )

    mock_hpc.rerank.assert_called_once()
    assert len(result) == 2
    assert result[0]["doc_id"] == "d1"
