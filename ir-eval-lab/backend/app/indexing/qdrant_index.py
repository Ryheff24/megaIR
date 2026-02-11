"""Qdrant vector index implementation."""

from __future__ import annotations

import uuid

from qdrant_client import AsyncQdrantClient
from qdrant_client.models import (
    Distance,
    HnswConfigDiff,
    PointStruct,
    ScalarQuantization,
    ScalarQuantizationConfig,
    ScalarType,
    VectorParams,
)

from backend.app.indexing.base import BaseIndex


class QdrantIndex(BaseIndex):
    """Index backed by Qdrant vector database."""

    def __init__(
        self,
        url: str = "http://localhost:6333",
        collection_name: str = "ir_eval_docs",
        dimension: int = 384,
        distance: Distance = Distance.COSINE,
    ) -> None:
        self._url = url
        self._collection_name = collection_name
        self._dimension = dimension
        self._distance = distance
        self._client: AsyncQdrantClient | None = None

    async def _get_client(self) -> AsyncQdrantClient:
        if self._client is None:
            self._client = AsyncQdrantClient(url=self._url)
        return self._client

    async def _ensure_collection(self) -> None:
        client = await self._get_client()
        collections = await client.get_collections()
        existing = [c.name for c in collections.collections]
        if self._collection_name not in existing:
            await client.create_collection(
                collection_name=self._collection_name,
                vectors_config=VectorParams(
                    size=self._dimension,
                    distance=self._distance,
                ),
                hnsw_config=HnswConfigDiff(m=16, ef_construct=100),
                quantization_config=ScalarQuantization(
                    scalar=ScalarQuantizationConfig(
                        type=ScalarType.INT8,
                        always_ram=False,
                    )
                ),
            )

    async def index_documents(self, documents: list[dict]) -> int:
        """Upsert documents as points. Each dict must have 'doc_id', 'vector', and optionally 'text'."""
        await self._ensure_collection()
        client = await self._get_client()

        points = []
        for doc in documents:
            point_id = str(uuid.uuid5(uuid.NAMESPACE_DNS, doc["doc_id"]))
            points.append(
                PointStruct(
                    id=point_id,
                    vector=doc["vector"],
                    payload={"doc_id": doc["doc_id"], "text": doc.get("text", "")},
                )
            )

        if points:
            await client.upsert(collection_name=self._collection_name, points=points)

        return len(points)

    async def search(self, query: str, top_k: int = 10, query_vector: list[float] | None = None) -> list[dict]:
        """Search by query vector. The `query` param is unused; pass `query_vector` directly."""
        if query_vector is None:
            return []

        client = await self._get_client()
        hits = await client.query_points(
            collection_name=self._collection_name,
            query=query_vector,
            limit=top_k,
        )

        results = []
        for rank, hit in enumerate(hits.points, start=1):
            results.append({
                "doc_id": hit.payload.get("doc_id", ""),
                "score": float(hit.score),
                "rank": rank,
            })
        return results

    async def delete_index(self) -> None:
        """Delete the Qdrant collection."""
        client = await self._get_client()
        collections = await client.get_collections()
        existing = [c.name for c in collections.collections]
        if self._collection_name in existing:
            await client.delete_collection(collection_name=self._collection_name)

    async def document_count(self) -> int:
        """Return the number of points in the collection."""
        client = await self._get_client()
        try:
            info = await client.get_collection(collection_name=self._collection_name)
            return info.points_count or 0
        except Exception:
            return 0

    async def close(self) -> None:
        """Close the Qdrant client."""
        if self._client is not None:
            await self._client.close()
            self._client = None
