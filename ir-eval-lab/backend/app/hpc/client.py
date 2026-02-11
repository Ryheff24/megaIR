"""HPC worker client for remote embedding/reranking on GPU nodes."""

from __future__ import annotations

import logging
import uuid
from dataclasses import dataclass, field

import httpx
import numpy as np

logger = logging.getLogger(__name__)


@dataclass
class HPCConfig:
    """Configuration for HPC worker connection."""

    worker_url: str = "http://localhost:9000"
    auth_token: str = ""
    timeout: float = 300.0
    max_retries: int = 3
    retry_delay: float = 1.0


class HPCClient:
    """Client for communicating with the HPC GPU worker."""

    def __init__(self, config: HPCConfig | None = None) -> None:
        self._config = config or HPCConfig()
        self._client: httpx.AsyncClient | None = None

    async def _get_client(self) -> httpx.AsyncClient:
        if self._client is None:
            headers = {}
            if self._config.auth_token:
                headers["Authorization"] = f"Bearer {self._config.auth_token}"
            self._client = httpx.AsyncClient(
                base_url=self._config.worker_url,
                headers=headers,
                timeout=httpx.Timeout(self._config.timeout),
            )
        return self._client

    async def health_check(self) -> dict:
        """Check HPC worker health."""
        client = await self._get_client()
        try:
            resp = await client.get("/health")
            resp.raise_for_status()
            return resp.json()
        except httpx.HTTPError as e:
            logger.warning("HPC health check failed: %s", e)
            return {"status": "unhealthy", "error": str(e)}

    async def embed(
        self,
        model_name: str,
        texts: list[str],
        text_type: str = "query",
    ) -> np.ndarray:
        """Send texts to HPC worker for embedding."""
        client = await self._get_client()

        payload = {
            "request_id": str(uuid.uuid4()),
            "model": model_name,
            "texts": texts,
            "text_type": text_type,
        }

        last_error: Exception | None = None
        for attempt in range(self._config.max_retries):
            try:
                resp = await client.post("/embed", json=payload)
                resp.raise_for_status()
                data = resp.json()
                return np.array(data["embeddings"], dtype=np.float32)
            except httpx.HTTPError as e:
                last_error = e
                logger.warning(
                    "HPC embed attempt %d/%d failed: %s",
                    attempt + 1,
                    self._config.max_retries,
                    e,
                )
                if attempt < self._config.max_retries - 1:
                    import asyncio
                    await asyncio.sleep(self._config.retry_delay)

        raise RuntimeError(f"HPC embed failed after {self._config.max_retries} retries") from last_error

    async def rerank(
        self,
        model_name: str,
        query: str,
        doc_ids: list[str],
        doc_texts: list[str],
        top_k: int = 10,
    ) -> list[dict]:
        """Send query + documents to HPC worker for reranking."""
        client = await self._get_client()

        payload = {
            "request_id": str(uuid.uuid4()),
            "model": model_name,
            "query": query,
            "doc_ids": doc_ids,
            "doc_texts": doc_texts,
            "top_k": top_k,
        }

        last_error: Exception | None = None
        for attempt in range(self._config.max_retries):
            try:
                resp = await client.post("/rerank", json=payload)
                resp.raise_for_status()
                return resp.json()["rankings"]
            except httpx.HTTPError as e:
                last_error = e
                logger.warning(
                    "HPC rerank attempt %d/%d failed: %s",
                    attempt + 1,
                    self._config.max_retries,
                    e,
                )
                if attempt < self._config.max_retries - 1:
                    import asyncio
                    await asyncio.sleep(self._config.retry_delay)

        raise RuntimeError(
            f"HPC rerank failed after {self._config.max_retries} retries"
        ) from last_error

    async def close(self) -> None:
        """Close the HTTP client."""
        if self._client is not None:
            await self._client.aclose()
            self._client = None
