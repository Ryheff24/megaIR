"""Elasticsearch index implementation."""

from __future__ import annotations

from elasticsearch import AsyncElasticsearch
from elasticsearch.helpers import async_bulk

from backend.app.indexing.base import BaseIndex


class ElasticsearchIndex(BaseIndex):
    """Index backed by Elasticsearch."""

    def __init__(
        self,
        url: str = "http://localhost:9200",
        index_name: str = "ir_eval_docs",
        analyzer: str = "standard",
    ) -> None:
        self._url = url
        self._index_name = index_name
        self._analyzer = analyzer
        self._client: AsyncElasticsearch | None = None

    async def _get_client(self) -> AsyncElasticsearch:
        if self._client is None:
            self._client = AsyncElasticsearch(hosts=[self._url])
        return self._client

    async def _ensure_index(self) -> None:
        client = await self._get_client()
        if not await client.indices.exists(index=self._index_name):
            await client.indices.create(
                index=self._index_name,
                body={
                    "settings": {
                        "analysis": {"analyzer": {"default": {"type": self._analyzer}}},
                        "number_of_shards": 1,
                        "number_of_replicas": 0,
                    },
                    "mappings": {
                        "properties": {
                            "doc_id": {"type": "keyword"},
                            "text": {"type": "text"},
                        }
                    },
                },
            )

    async def index_documents(self, documents: list[dict]) -> int:
        """Bulk-index documents into Elasticsearch."""
        await self._ensure_index()
        client = await self._get_client()

        actions = [
            {
                "_index": self._index_name,
                "_id": doc["doc_id"],
                "_source": {"doc_id": doc["doc_id"], "text": doc.get("text", "")},
            }
            for doc in documents
        ]
        success, _ = await async_bulk(client, actions, refresh="wait_for")
        return success

    async def search(self, query: str, top_k: int = 10) -> list[dict]:
        """BM25 search via Elasticsearch."""
        client = await self._get_client()

        if not await client.indices.exists(index=self._index_name):
            return []

        resp = await client.search(
            index=self._index_name,
            body={"query": {"match": {"text": query}}, "size": top_k},
        )

        results = []
        for rank, hit in enumerate(resp["hits"]["hits"], start=1):
            results.append({
                "doc_id": hit["_source"]["doc_id"],
                "score": float(hit["_score"]),
                "rank": rank,
            })
        return results

    async def delete_index(self) -> None:
        """Delete the Elasticsearch index."""
        client = await self._get_client()
        if await client.indices.exists(index=self._index_name):
            await client.indices.delete(index=self._index_name)

    async def document_count(self) -> int:
        """Return the number of documents in the index."""
        client = await self._get_client()
        if not await client.indices.exists(index=self._index_name):
            return 0
        resp = await client.count(index=self._index_name)
        return resp["count"]

    async def close(self) -> None:
        """Close the Elasticsearch client."""
        if self._client is not None:
            await self._client.close()
            self._client = None
