"""Evaluation runner — orchestrates dataset loading, retrieval, reranking, and metrics."""

from __future__ import annotations

import uuid
from typing import Any

from backend.app.datasets.loader import DatasetLoader
from backend.app.evaluation.metrics import compute_all_metrics
from backend.app.indexing.base import BaseIndex
from backend.app.models.schemas import (
    DocumentScore,
    EvalRequest,
    EvalResult,
    MetricResult,
    QueryResult,
    RetrievalConfig,
    RetrieverType,
)


class EvalRunner:
    """Orchestrates: dataset loading → indexing → retrieval → optional reranking → metrics."""

    def __init__(
        self,
        index: BaseIndex,
        embedding_router=None,
        reranking_router=None,
    ) -> None:
        self._index = index
        self._embedding_router = embedding_router
        self._reranking_router = reranking_router

    async def run(self, request: EvalRequest, data_dir: str = ".") -> EvalResult:
        """Execute a full evaluation pipeline."""
        eval_id = str(uuid.uuid4())

        try:
            loader = DatasetLoader(base_dir=data_dir)

            # Load dataset
            queries = loader.load_queries(request.dataset_name)
            qrels = loader.load_qrels(request.dataset_name)

            # Retrieve
            config = request.retrieval_config
            results: dict[str, list[dict]] = {}

            for qid, query_text in queries.items():
                hits = await self._index.search(query_text, top_k=config.top_k)
                results[qid] = hits

            # Optional reranking
            if config.rerank.enabled and self._reranking_router is not None:
                for qid, query_text in queries.items():
                    if results.get(qid):
                        results[qid] = await self._reranking_router.rerank(
                            model_name=config.rerank.model_name,
                            query=query_text,
                            documents=results[qid],
                            top_k=config.rerank.top_k,
                        )

            # Compute metrics
            all_metrics = compute_all_metrics(qrels, results)

            metric_results = [
                MetricResult(metric_name=name, value=value)
                for name, value in all_metrics.items()
            ]

            # Build query results
            query_results = []
            for qid, hits in results.items():
                doc_scores = [
                    DocumentScore(doc_id=h["doc_id"], score=h["score"], rank=h["rank"])
                    for h in hits
                ]
                query_results.append(
                    QueryResult(
                        query_id=qid,
                        query_text=queries.get(qid),
                        documents=doc_scores,
                    )
                )

            return EvalResult(
                eval_id=eval_id,
                dataset_name=request.dataset_name,
                retrieval_config=config,
                metrics=metric_results,
                query_results=query_results,
                status="completed",
            )

        except Exception as e:
            return EvalResult(
                eval_id=eval_id,
                dataset_name=request.dataset_name,
                retrieval_config=request.retrieval_config,
                status="failed",
                error=str(e),
            )
