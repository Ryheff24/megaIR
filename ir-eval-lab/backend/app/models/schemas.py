"""Pydantic models for API requests and responses."""

from __future__ import annotations

from enum import Enum
from typing import Any

from pydantic import BaseModel, Field


# ── Enums ──


class RetrieverType(str, Enum):
    BM25 = "bm25"
    DENSE = "dense"
    HYBRID = "hybrid"


class ChunkingStrategy(str, Enum):
    FIXED = "fixed"
    SENTENCE = "sentence"
    RECURSIVE = "recursive"
    SLIDING_WINDOW = "sliding_window"


# ── Config models ──


class EmbeddingConfig(BaseModel):
    model_name: str = "sentence-transformers/all-MiniLM-L6-v2"
    batch_size: int = 64


class RerankConfig(BaseModel):
    enabled: bool = False
    model_name: str = "flashrank"
    top_k: int = 10


class RetrievalConfig(BaseModel):
    retriever_type: RetrieverType = RetrieverType.BM25
    model_name: str | None = None
    top_k: int = 10
    embedding: EmbeddingConfig = Field(default_factory=EmbeddingConfig)
    rerank: RerankConfig = Field(default_factory=RerankConfig)
    chunking_strategy: ChunkingStrategy | None = None
    chunk_size: int = 512
    chunk_overlap: int = 50
    rrf_k: int = 60


# ── Request models ──


class EvalRequest(BaseModel):
    dataset_name: str
    retrieval_config: RetrievalConfig = Field(default_factory=RetrievalConfig)
    metrics: list[str] = Field(default_factory=lambda: ["ndcg@10", "mrr@10", "recall@100"])
    description: str = ""


# ── Response models ──


class DocumentScore(BaseModel):
    doc_id: str
    score: float
    rank: int
    text: str | None = None


class QueryResult(BaseModel):
    query_id: str
    query_text: str | None = None
    documents: list[DocumentScore] = Field(default_factory=list)


class MetricResult(BaseModel):
    metric_name: str
    value: float
    per_query: dict[str, float] | None = None


class EvalResult(BaseModel):
    eval_id: str
    dataset_name: str
    retrieval_config: RetrievalConfig
    metrics: list[MetricResult] = Field(default_factory=list)
    query_results: list[QueryResult] | None = None
    status: str = "pending"
    error: str | None = None
    metadata: dict[str, Any] = Field(default_factory=dict)


class DatasetInfo(BaseModel):
    name: str
    num_queries: int | None = None
    num_documents: int | None = None
    description: str = ""


class HPCStatus(BaseModel):
    connected: bool = False
    worker_url: str = ""
    gpu_available: bool = False
    models_loaded: list[str] = Field(default_factory=list)
    error: str | None = None
