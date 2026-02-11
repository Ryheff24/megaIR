"""Celery task definitions for async evaluation runs."""

from __future__ import annotations

import logging

from celery import Celery

from backend.app.config import settings

logger = logging.getLogger(__name__)

celery_app = Celery(
    "ir_eval_lab",
    broker=settings.redis_url,
    backend=settings.redis_url,
)

celery_app.conf.update(
    task_serializer="json",
    accept_content=["json"],
    result_serializer="json",
    timezone="UTC",
    enable_utc=True,
    task_track_started=True,
    task_acks_late=True,
    worker_prefetch_multiplier=1,
)


@celery_app.task(bind=True, name="ir_eval_lab.run_evaluation")
def run_evaluation_task(self, eval_request_dict: dict) -> dict:
    """Run an evaluation pipeline asynchronously.

    This task is designed to be called from the API and runs the full
    evaluation pipeline: dataset loading → retrieval → metrics.
    """
    import asyncio

    from backend.app.evaluation.runner import EvalRunner
    from backend.app.indexing.bm25_rank import BM25Index
    from backend.app.models.schemas import EvalRequest

    request = EvalRequest(**eval_request_dict)

    async def _run():
        index = BM25Index()
        runner = EvalRunner(index=index)
        result = await runner.run(request)
        return result.model_dump()

    try:
        self.update_state(state="RUNNING")
        loop = asyncio.new_event_loop()
        result = loop.run_until_complete(_run())
        loop.close()
        return result
    except Exception as e:
        logger.exception("Evaluation task failed: %s", e)
        return {"status": "failed", "error": str(e)}


@celery_app.task(name="ir_eval_lab.health_check")
def health_check_task() -> dict:
    """Simple health check task."""
    return {"status": "ok", "worker": "celery"}
