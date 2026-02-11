"""Local mock HPC worker for non-CCR testing."""

from __future__ import annotations

import hashlib
from typing import Any

from fastapi import FastAPI
from pydantic import BaseModel, Field


app = FastAPI(title="IR Eval Mock HPC Worker", version="0.1.0")


class EmbedRequest(BaseModel):
    model: str
    texts: list[str] = Field(min_length=1)
    text_type: str = "query"


class RerankRequest(BaseModel):
    model: str
    query: str
    documents: list[dict[str, Any]] = Field(min_length=1)
    top_k: int = 10


def _embed_text(text: str, dim: int = 8) -> list[float]:
    digest = hashlib.sha256(text.encode("utf-8")).digest()
    values = []
    for i in range(dim):
        b = digest[i]
        values.append((b / 255.0) * 2.0 - 1.0)
    return values


@app.get("/health")
async def health() -> dict[str, Any]:
    return {
        "status": "ok",
        "gpu_available": False,
        "models_loaded": [],
        "mock": True,
    }


@app.post("/embed")
async def embed(req: EmbedRequest) -> dict[str, Any]:
    embeddings = [_embed_text(t) for t in req.texts]
    return {
        "model": req.model,
        "count": len(embeddings),
        "dimension": len(embeddings[0]) if embeddings else 0,
        "embeddings": embeddings,
        "mock": True,
    }


@app.post("/rerank")
async def rerank(req: RerankRequest) -> dict[str, Any]:
    # Deterministic ranking heuristic for local testability.
    scored = []
    for doc in req.documents:
        doc_id = str(doc.get("doc_id", ""))
        text = str(doc.get("text", ""))
        score = float(len(set(req.query.lower().split()) & set(text.lower().split())))
        scored.append({"doc_id": doc_id, "score": score, "text": text})

    scored.sort(key=lambda x: x["score"], reverse=True)
    top = scored[: req.top_k]
    results = [
        {"doc_id": d["doc_id"], "score": d["score"], "rank": i + 1, "text": d["text"]}
        for i, d in enumerate(top)
    ]
    return {"results": results, "mock": True}
