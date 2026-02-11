"""HPC batch manager for managing background embedding/rerank tasks."""

from __future__ import annotations

import asyncio
import logging
import uuid
from dataclasses import dataclass, field
from enum import Enum
from typing import Any

from backend.app.hpc.client import HPCClient

logger = logging.getLogger(__name__)


class BatchStatus(str, Enum):
    PENDING = "pending"
    RUNNING = "running"
    COMPLETED = "completed"
    FAILED = "failed"


@dataclass
class BatchJob:
    job_id: str
    task_type: str  # "embed" or "rerank"
    model_name: str
    status: BatchStatus = BatchStatus.PENDING
    result: Any = None
    error: str | None = None


class HPCBatchManager:
    """Manages batched embedding/reranking jobs through the HPC worker."""

    def __init__(self, client: HPCClient) -> None:
        self._client = client
        self._jobs: dict[str, BatchJob] = {}

    async def submit_embed(
        self,
        model_name: str,
        texts: list[str],
        text_type: str = "query",
    ) -> str:
        """Submit an embedding batch job. Returns job_id."""
        job_id = str(uuid.uuid4())
        job = BatchJob(job_id=job_id, task_type="embed", model_name=model_name)
        self._jobs[job_id] = job

        # Run in background
        asyncio.create_task(self._run_embed(job, texts, text_type))
        return job_id

    async def submit_rerank(
        self,
        model_name: str,
        query: str,
        documents: list[dict],
        top_k: int = 10,
    ) -> str:
        """Submit a reranking batch job. Returns job_id."""
        job_id = str(uuid.uuid4())
        job = BatchJob(job_id=job_id, task_type="rerank", model_name=model_name)
        self._jobs[job_id] = job

        asyncio.create_task(self._run_rerank(job, query, documents, top_k))
        return job_id

    async def _run_embed(self, job: BatchJob, texts: list[str], text_type: str) -> None:
        job.status = BatchStatus.RUNNING
        try:
            result = await self._client.embed(
                model_name=job.model_name, texts=texts, text_type=text_type
            )
            job.result = result
            job.status = BatchStatus.COMPLETED
        except Exception as e:
            job.error = str(e)
            job.status = BatchStatus.FAILED
            logger.error("Embed batch job %s failed: %s", job.job_id, e)

    async def _run_rerank(
        self, job: BatchJob, query: str, documents: list[dict], top_k: int
    ) -> None:
        job.status = BatchStatus.RUNNING
        try:
            result = await self._client.rerank(
                model_name=job.model_name, query=query, documents=documents, top_k=top_k
            )
            job.result = result
            job.status = BatchStatus.COMPLETED
        except Exception as e:
            job.error = str(e)
            job.status = BatchStatus.FAILED
            logger.error("Rerank batch job %s failed: %s", job.job_id, e)

    def get_job(self, job_id: str) -> BatchJob | None:
        """Get a job by ID."""
        return self._jobs.get(job_id)

    def list_jobs(self) -> list[BatchJob]:
        """List all jobs."""
        return list(self._jobs.values())
