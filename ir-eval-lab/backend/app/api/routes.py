"""API route definitions."""

from __future__ import annotations

import uuid
from typing import Any

from fastapi import APIRouter, HTTPException

from backend.app.config import settings
from backend.app.models.schemas import (
    DatasetInfo,
    EvalRequest,
    EvalResult,
    HPCStatus,
)
from shared.model_registry import MODEL_REGISTRY, ModelType, RunLocation

router = APIRouter()

# In-memory result store (replace with DB in production)
_results_store: dict[str, dict] = {}


@router.get("/api/health")
async def health_check() -> dict:
    """Local health check."""
    return {"status": "ok", "app": settings.app_name}


@router.post("/api/eval/run")
async def run_evaluation(request: EvalRequest) -> dict:
    """Run an evaluation pipeline.

    For async execution with Celery, import and call the task.
    This endpoint provides a synchronous fallback.
    """
    eval_id = str(uuid.uuid4())

    # Store as pending
    _results_store[eval_id] = {
        "eval_id": eval_id,
        "dataset_name": request.dataset_name,
        "retrieval_config": request.retrieval_config.model_dump(),
        "metrics": [],
        "status": "pending",
    }

    try:
        from backend.app.tasks.celery_tasks import run_evaluation_task

        task = run_evaluation_task.delay(request.model_dump())
        _results_store[eval_id]["celery_task_id"] = task.id
        _results_store[eval_id]["status"] = "submitted"
    except Exception:
        # Celery not available — mark for manual processing
        _results_store[eval_id]["status"] = "queued_local"

    return {"eval_id": eval_id, "status": _results_store[eval_id]["status"]}


@router.get("/api/eval/results")
async def list_results() -> list[dict]:
    """List all evaluation results."""
    return list(_results_store.values())


@router.get("/api/eval/results/{eval_id}")
async def get_result(eval_id: str) -> dict:
    """Get a specific evaluation result."""
    if eval_id not in _results_store:
        raise HTTPException(status_code=404, detail=f"Result {eval_id} not found")
    return _results_store[eval_id]


@router.get("/api/datasets")
async def list_datasets() -> list[DatasetInfo]:
    """List available datasets."""
    # Placeholder: in production, scan the data directory
    return [
        DatasetInfo(name="msmarco-passage", description="MS MARCO Passage Ranking"),
    ]


@router.get("/api/models")
async def list_models() -> list[dict]:
    """List models from the shared registry."""
    models = []
    for name, spec in MODEL_REGISTRY.items():
        models.append({
            "name": name,
            "type": spec.model_type.value,
            "location": spec.location.value,
            "dimension": spec.dimension,
            "gpu_memory_gb": spec.gpu_memory_gb,
            "notes": spec.notes,
        })
    return models


@router.get("/api/hpc/status")
async def hpc_status() -> HPCStatus:
    """Get HPC worker status."""
    from backend.app.hpc.client import HPCClient, HPCConfig

    config = HPCConfig(
        worker_url=settings.hpc_worker_url,
        auth_token=settings.hpc_auth_token,
    )
    client = HPCClient(config=config)

    try:
        status = await client.health_check()
        return HPCStatus(
            connected=status.get("status") != "unhealthy",
            worker_url=settings.hpc_worker_url,
            gpu_available=status.get("gpu_count", 0) > 0,
            models_loaded=[m.get("model", m) if isinstance(m, dict) else m for m in status.get("loaded_models", [])],
        )
    except Exception as e:
        return HPCStatus(
            connected=False,
            worker_url=settings.hpc_worker_url,
            error=str(e),
        )
    finally:
        await client.close()
