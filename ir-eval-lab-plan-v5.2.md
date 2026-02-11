# IR Evaluation Lab — Plan v5.2 (Consolidated)

This is the single authoritative plan. It merges v5.1 + hardening fixes inline.

---

## REVISION HISTORY

| Version | What changed |
|---------|-------------|
| v1 | Initial 7-layer architecture, 15+ backends, dataset spec, test plan |
| v2 | HPC/local split, Slurm scripts, REST + file fallback, phasing |
| v3 | Auth, doc-ID rerank, binary embeddings, multi-GPU accelerate, autossh, graceful shutdown |
| **v4** | **Errata applied: fsync FD fix, _encode_hf device fix, idempotency fix, drain tracking, /embed/corpus impl, DocStore KeyError fix, tokenizer-based batch limits, wall_seconds from Slurm env, Qdrant memory config, shared/ import lint, node parsing fix** |
| **v5** | **Fixes: /health uptime, drain covers /embed/corpus, corpus status keyed by request_id + background job cleanup, atomic shard/meta writes + resume from docs_completed, rerank persists vscratch_path, Qdrant compose memory limits clarified + always_ram default off** |
| **v5.1** | **Cleanup pass: fixed snippet syntax, added optional total_docs field, aligned /embed/corpus response with contract, moved corpus embedding work off the event loop via `asyncio.to_thread` (including line counting), restored `RerankRequest` class block, switched checkpoint timestamps to true UTC (`datetime.now(timezone.utc)`), calibrated ETA via `IR_EVAL_EMBED_DOCS_PER_HOUR`, removed stray `PROCESS_START_TIME` lines from backend snippets** |
| **v5.2** | **Hardening pass: model-id errors mapped to 400s, request_id UUID validation, safe corpus pointer semantics, single-flight lock per output_dir, doc_id sidecar files for corpus shards, resume by `last_line_num`, adapter-based query/doc embedding behavior, precision policy made explicit, chunked DocStore lookups, `/models` + `/unload` endpoints added, result/pointer directory fsyncs, fallback binary size guard** |

---

## DECISIONS

**Worker binding:** `127.0.0.1` (tunnel-only) + shared secret token. Defense in depth.

**Model naming:** Full HuggingFace ID everywhere. `BAAI/bge-reranker-v2-m3`, `Alibaba-NLP/qwen3-embedding-8b`, etc. No aliases in the wire protocol. Single `MODEL_REGISTRY` is the source of truth.

**File format:** `.json` for metadata/results, `.f16bin` for raw embeddings. No `.jsonl`. Embed responses carry two vscratch fields: `vscratch_bin` (binary vectors) and `vscratch_meta` (JSON metadata).

---

## ARCHITECTURE OVERVIEW

```
┌─────────────────────────────────────────────────────────────────────┐
│                     LOCAL (Mac M1 Max, 32GB)                        │
│                                                                     │
│  ┌──────────┐  ┌──────────────┐  ┌─────────────────────────────┐   │
│  │ React UI │──│ FastAPI      │──│ Docker Compose              │   │
│  │ (3000)   │  │ Backend      │  │  ├─ Elasticsearch (BM25)    │   │
│  │          │  │ (8000)       │  │  ├─ Qdrant (dense, disk)    │   │
│  │          │  │  ├─ Celery   │  │  ├─ Redis                   │   │
│  │          │  │  └─ Postgres │  │  └─ (Phase 2+: profiles)    │   │
│  └──────────┘  └──────┬───────┘  └─────────────────────────────────┘ │
│                       │                                             │
│    In-process:        │   ┌────────────────────────────────┐       │
│    • rank-bm25        │   │  Small Models (MPS)            │       │
│    • FAISS (micro     │   │  • all-MiniLM-L6-v2 (384d)    │       │
│      dataset only)    │   │  • FlashRank                   │       │
│                       │   └────────────────────────────────┘       │
│                       │                                             │
│  autossh tunnel ──────┼──── localhost:9000 ↔ CCR node:9000         │
│                       │                                             │
└───────────────────────┼─────────────────────────────────────────────┘
                        │
          REST API (via autossh tunnel, token-authenticated)
          + SSH/SCP polling for /vscratch fallback (no SSHFS)
                        │
┌───────────────────────┼─────────────────────────────────────────────┐
│                  UB CCR (2× H100 80GB)                              │
│                                                                     │
│  ┌───────────────────────────────────────────────────────────────┐  │
│  │ Apptainer Container (nvcr.io/nvidia/pytorch:24.07-py3)        │  │
│  │                                                               │  │
│  │  GPU Worker (FastAPI on 127.0.0.1:9000, token-auth)           │  │
│  │  ├─ POST /embed              → b64 inline (queries)           │  │
│  │  ├─ POST /embed/corpus       → async sharded binary           │  │
│  │  ├─ GET  /embed/corpus/status/:id → progress check            │  │
│  │  ├─ POST /rerank             → doc-ID based, reads docstore   │  │
│  │  ├─ POST /colbert/index      → checkpointed ColBERT build     │  │
│  │  ├─ POST /colbert/search     → ColBERT retrieval              │  │
│  │  ├─ POST /splade/encode      → SPLADE sparse expansion        │  │
│  │  ├─ GET  /health             → GPU status + time remaining    │  │
│  │  ├─ GET  /models             → loaded models + memory + dtype │  │
│  │  └─ POST /unload             → free GPU memory                │  │
│  │                                                               │  │
│  │  SIGTERM/USR1 → set draining → await active requests → exit   │  │
│  │  Model load lock → no concurrent load/unload                  │  │
│  │  Idempotency → existing request_id returns from .json+.f16bin │  │
│  └───────────────────────────────────────────────────────────────┘  │
│                                                                     │
│  Storage: /vscratch/<group>/ir-eval-lab/                            │
│  ├─ data/msmarco/collection.tsv          (2.9 GB)                  │
│  ├─ data/msmarco/docstore.sqlite         (indexed for doc_id→text) │
│  ├─ models/huggingface/                  (~50 GB cached weights)   │
│  ├─ embeddings/                                                     │
│  │  ├─ Alibaba-NLP--qwen3-embedding-8b/                           │
│  │  │  ├─ shard-00000.f16bin             (10K docs per shard)      │
│  │  │  ├─ shard-00001.f16bin                                       │
│  │  │  ├─ ...                                                       │
│  │  │  └─ meta.json                      (dim, count, dtype, done) │
│  │  └─ BAAI--bge-m3/                                               │
│  ├─ indexes/                                                        │
│  │  ├─ faiss-qwen3-8b-hnsw.index                                   │
│  │  └─ colbert-v2-msmarco/                                         │
│  ├─ results/                             (per-request outputs)      │
│  │  ├─ <request_id>.json                 (metadata)                 │
│  │  └─ <request_id>.f16bin               (embedding vectors)       │
│  ├─ containers/ir-eval-worker.sif                                   │
│  └─ logs/                                                           │
│                                                                     │
│  $SLURMTMPDIR (25GB local SSD): temp batch IO, model load cache    │
└─────────────────────────────────────────────────────────────────────┘
```

---

## STORAGE BUDGET (ALL FP16)

| Item | Size | Calculation |
|------|------|-------------|
| MS MARCO corpus (TSV) | 2.9 GB | raw text |
| MS MARCO docstore (SQLite) | ~3.5 GB | indexed for fast doc_id lookup |
| Model weights (all) | ~50 GB | Qwen3-8B(16) + E5-mistral(14) + NV-Embed(14) + BGE-M3(2) + ColBERT(0.4) + SPLADE(0.4) |
| Qwen3-8B embeddings (fp16) | **~68 GB** | 8.8M × 4096 × 2 bytes |
| E5-mistral embeddings (fp16) | **~68 GB** | 8.8M × 4096 × 2 bytes |
| BGE-M3 embeddings (fp16) | **~17 GB** | 8.8M × 1024 × 2 bytes |
| FAISS indexes | ~50 GB | HNSW w/ PQ compression per embedding set |
| ColBERT index | ~30 GB | multi-vector compressed (PLAID) |
| SPLADE sparse vectors | ~5 GB | sparse format |
| Results/logs | ~2 GB | |
| Container (.sif) | ~8 GB | |
| **Total** | **~305 GB** | 3% of 10TB quota |

---

## MODEL REGISTRY

Single source of truth. Every layer uses these exact strings.

```python
# shared/model_registry.py
"""
Model registry. This module is imported by BOTH the Mac backend and the
CCR GPU worker. It MUST NOT import anything beyond the Python standard library.

Enforced by CI lint (see .github/workflows/test.yml).
"""

# stdlib only
from dataclasses import dataclass
from enum import Enum

class ModelType(Enum):
    EMBEDDING = "embedding"
    RERANKER = "reranker"
    COLBERT = "colbert"
    SPLADE = "splade"

class RunLocation(Enum):
    LOCAL = "local"     # Mac M1 MPS/CPU
    HPC = "hpc"         # CCR H100

@dataclass(frozen=True)
class ModelSpec:
    hf_id: str                  # canonical ID, used everywhere
    model_type: ModelType
    location: RunLocation
    dimension: int | None       # embedding dim, None for rerankers
    dtype: str                  # "float16" or "float32"
    gpu_memory_gb: float        # estimated VRAM usage
    num_gpus: int               # 1 or 2
    notes: str = ""
    # NOTE: batch limits are enforced at runtime via actual tokenizer counts,
    # not stored here. See /embed endpoint for per-tier token limits.

MODEL_REGISTRY: dict[str, ModelSpec] = {
    # ── Embeddings: Local ──
    "sentence-transformers/all-MiniLM-L6-v2": ModelSpec(
        hf_id="sentence-transformers/all-MiniLM-L6-v2",
        model_type=ModelType.EMBEDDING, location=RunLocation.LOCAL,
        dimension=384, dtype="float32", gpu_memory_gb=0.08,
        num_gpus=0,
        notes="80MB, baseline, runs on CPU/MPS"
    ),

    # ── Embeddings: HPC ──
    "Alibaba-NLP/qwen3-embedding-8b": ModelSpec(
        hf_id="Alibaba-NLP/qwen3-embedding-8b",
        model_type=ModelType.EMBEDDING, location=RunLocation.HPC,
        dimension=4096, dtype="float16", gpu_memory_gb=16.0,
        num_gpus=2,
        notes="MTEB SOTA, requires device_map=auto"
    ),
    "intfloat/e5-mistral-7b-instruct": ModelSpec(
        hf_id="intfloat/e5-mistral-7b-instruct",
        model_type=ModelType.EMBEDDING, location=RunLocation.HPC,
        dimension=4096, dtype="float16", gpu_memory_gb=14.0,
        num_gpus=2,
        notes="Mistral-based, strong on MTEB"
    ),
    "nvidia/NV-Embed-v2": ModelSpec(
        hf_id="nvidia/NV-Embed-v2",
        model_type=ModelType.EMBEDDING, location=RunLocation.HPC,
        dimension=4096, dtype="float16", gpu_memory_gb=14.0,
        num_gpus=2,
        notes="NVIDIA SOTA"
    ),
    "BAAI/bge-m3": ModelSpec(
        hf_id="BAAI/bge-m3",
        model_type=ModelType.EMBEDDING, location=RunLocation.HPC,
        dimension=1024, dtype="float16", gpu_memory_gb=2.0,
        num_gpus=1,
        notes="Multilingual 100+ langs, also does sparse"
    ),
    "BAAI/bge-large-en-v1.5": ModelSpec(
        hf_id="BAAI/bge-large-en-v1.5",
        model_type=ModelType.EMBEDDING, location=RunLocation.HPC,
        dimension=1024, dtype="float16", gpu_memory_gb=1.3,
        num_gpus=1,
        notes="Strong English-only"
    ),

    # ── Rerankers: Local ──
    "flashrank": ModelSpec(
        hf_id="flashrank",
        model_type=ModelType.RERANKER, location=RunLocation.LOCAL,
        dimension=None, dtype="float32", gpu_memory_gb=0.0,
        num_gpus=0,
        notes="Ultra-fast CPU reranker"
    ),
    "cross-encoder/ms-marco-MiniLM-L-6-v2": ModelSpec(
        hf_id="cross-encoder/ms-marco-MiniLM-L-6-v2",
        model_type=ModelType.RERANKER, location=RunLocation.LOCAL,
        dimension=None, dtype="float32", gpu_memory_gb=0.08,
        num_gpus=0,
        notes="Small cross-encoder, runs on MPS"
    ),

    # ── Rerankers: HPC ──
    "BAAI/bge-reranker-v2-m3": ModelSpec(
        hf_id="BAAI/bge-reranker-v2-m3",
        model_type=ModelType.RERANKER, location=RunLocation.HPC,
        dimension=None, dtype="float16", gpu_memory_gb=1.5,
        num_gpus=1,
        notes="Best open-source reranker, multilingual"
    ),
    "BAAI/bge-reranker-large": ModelSpec(
        hf_id="BAAI/bge-reranker-large",
        model_type=ModelType.RERANKER, location=RunLocation.HPC,
        dimension=None, dtype="float16", gpu_memory_gb=1.3,
        num_gpus=1,
    ),

    # ── ColBERT ──
    "colbert-ir/colbertv2.0": ModelSpec(
        hf_id="colbert-ir/colbertv2.0",
        model_type=ModelType.COLBERT, location=RunLocation.HPC,
        dimension=128, dtype="float16", gpu_memory_gb=0.44,
        num_gpus=1,
        notes="Late interaction, per-token embeddings"
    ),

    # ── SPLADE ──
    "naver/splade-v3": ModelSpec(
        hf_id="naver/splade-v3",
        model_type=ModelType.SPLADE, location=RunLocation.HPC,
        dimension=None, dtype="float16", gpu_memory_gb=0.44,
        num_gpus=1,
        notes="Learned sparse expansion"
    ),
}

def get_model(name: str) -> ModelSpec:
    if name not in MODEL_REGISTRY:
        raise ValueError(
            f"Unknown model '{name}'. Available: {list(MODEL_REGISTRY.keys())}"
        )
    return MODEL_REGISTRY[name]

def models_for_location(loc: RunLocation) -> list[ModelSpec]:
    return [m for m in MODEL_REGISTRY.values() if m.location == loc]

def models_of_type(t: ModelType) -> list[ModelSpec]:
    return [m for m in MODEL_REGISTRY.values() if m.model_type == t]
```

CI lint for stdlib-only imports:
```yaml
# .github/workflows/test.yml (excerpt)
- name: Verify shared/ has no non-stdlib imports
  run: |
    python -c "
    import ast
    ALLOWED = {'dataclasses', 'enum', 'typing', 'pathlib', 'os', 'json'}
    tree = ast.parse(open('shared/model_registry.py').read())
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                assert alias.name.split('.')[0] in ALLOWED, f'Bad import: {alias.name}'
        elif isinstance(node, ast.ImportFrom):
            if node.module:
                assert node.module.split('.')[0] in ALLOWED, f'Bad import: {node.module}'
    print('shared/model_registry.py: import check passed')
    "
```

---

## REST CONTRACT

### Authentication

Every request:
```
Authorization: Bearer <IR_EVAL_TOKEN>
```

Shared secret via environment variable.

### POST /embed (query batches — inline b64 return)

```python
# Request
POST /embed
Authorization: Bearer <token>
{
    "request_id": "uuid-generated-once",
    "model": "Alibaba-NLP/qwen3-embedding-8b",
    "texts": ["what is machine learning", ...],
    "text_type": "query",   # required: "query" | "document"
    "precision": "float16"  # v5.2: only float16 supported for persisted artifacts
}

# Response
{
    "request_id": "uuid",
    "model": "Alibaba-NLP/qwen3-embedding-8b",
    "dimension": 4096,
    "count": 10,
    "embeddings_b64": "base64-encoded-float16-bytes",
    "time_ms": 234,
    "vscratch_bin": "/vscratch/.../results/uuid.f16bin",
    "vscratch_meta": "/vscratch/.../results/uuid.json"
}

# v5.2 semantics:
# - request_id must be a valid UUID.
# - text_type is applied through model adapters (query/document prefixes).
# - precision is explicit: currently float16 only (400 if other values are sent).
```

### POST /embed/corpus (full corpus — file-only, async)

```python
# Request
POST /embed/corpus
Authorization: Bearer <token>
{
    "request_id": "uuid",
    "model": "Alibaba-NLP/qwen3-embedding-8b",
    "corpus_path": "/vscratch/.../data/msmarco/collection.tsv",
    "output_dir": "/vscratch/.../embeddings/Alibaba-NLP--qwen3-embedding-8b/",
    "batch_size": 256,
    "checkpoint_every": 10000,
    "precision": "float16"
}

# Response (immediate)
{
    "request_id": "uuid",
    "status": "started",       # or "completed" if already done, "in_progress" if resuming
    "output_dir": "/vscratch/.../embeddings/...",
    "total_docs": 8841823,
    "estimated_time_hours": 4.5   # from calibrated docs/hour throughput
}

# ETA is derived from total_docs / IR_EVAL_EMBED_DOCS_PER_HOUR
# (default 1,965,000 docs/hour; tune from observed runs).

# Progress: <output_dir>/meta.json (updated every checkpoint)
{
    "model": "Alibaba-NLP/qwen3-embedding-8b",
    "dimension": 4096, "dtype": "float16",
    "last_line_num": 351024,
    "total_docs": 8841823, "docs_completed": 350000,
    "num_shards": 35,
    "has_doc_id_sidecars": true,
    "status": "in_progress",
    "last_checkpoint": "2026-02-10T12:34:56Z"
}

# Binary vectors: <output_dir>/shard-00000.f16bin (10K docs × 4096 × 2B ≈ 80MB each)
# Doc IDs sidecar: <output_dir>/shard-00000.ids (one doc_id per line, same order as vectors)
# Indexing jobs MUST refuse to run if any shard is missing its matching `.ids` sidecar.
```

### GET /embed/corpus/status/:request_id

Returns current `<output_dir>/meta.json` for the job, plus `task_state` when the worker is alive.

Durable mapping `request_id → output_dir` is stored at `/vscratch/.../results/corpus-<request_id>.json` so status lookups work even after worker restarts.

### POST /rerank (doc-ID based)

```python
# Request
POST /rerank
Authorization: Bearer <token>
{
    "request_id": "uuid",
    "model": "BAAI/bge-reranker-v2-m3",
    "query": "what is machine learning",
    "doc_ids": ["3456789", "1234567", "7890123", ...],  # must contain at least 1 id
    "top_k": 10
}

# Response
{
    "request_id": "uuid",
    "rankings": [
        {"doc_id": "1234567", "score": 0.98, "rank": 1},
        {"doc_id": "3456789", "score": 0.72, "rank": 2},
        ...
    ],
    "num_missing": 0,
    "time_ms": 567,
    "vscratch_path": "/vscratch/.../results/uuid.json"
}
```

### GET /health

```python
{
    "status": "ok",              # or "draining"
    "gpu_count": 2,
    "gpus": [
        {"device": 0, "name": "NVIDIA H100 80GB HBM3",
         "total_gb": 80.0, "used_gb": 16.2},
        ...
    ],
    "loaded_models": [
        {"model": "Alibaba-NLP/qwen3-embedding-8b", "dtype": "float16",
         "memory_gb": 16.2, "last_used": "2026-02-10T12:00:00Z"}
    ],
    "uptime_seconds": 3600,
    "slurm_job_id": "12345678",
    "time_remaining_seconds": 7200,    # live from SLURM_JOB_END_TIME
    "draining": false
}
```

### GET /models and POST /unload

```python
GET /models
{
    "loaded_models": [
        {"model": "...", "dtype": "float16", "memory_gb": 16.2, "last_used": "2026-02-10T12:00:00Z"}
    ]
}

POST /unload
{
    "model": "Alibaba-NLP/qwen3-embedding-8b"
}
```

---

## GPU WORKER — DOCSTORE

```python
# gpu_worker/docstore.py

import sqlite3

class DocStore:
    """Fast doc_id → text lookup from SQLite on /vscratch."""

    def __init__(self, db_path: str):
        self.db_path = db_path

    def _connect(self):
        # Use a short-lived read connection per call; safer with concurrent requests.
        conn = sqlite3.connect(self.db_path, check_same_thread=False)
        conn.execute("PRAGMA query_only=ON")
        conn.execute("PRAGMA mmap_size=1073741824")  # 1GB mmap
        return conn

    def get_texts(self, doc_ids: list[str]) -> tuple[list[str], list[str], list[str]]:
        """Returns (texts, found_ids, missing_ids).

        texts and found_ids are parallel lists of docs that were found.
        missing_ids lists any doc_ids not in the docstore.
        """
        if not doc_ids:
            return [], [], []

        # SQLite parameter limit is often 999; chunk to stay safe.
        max_params = 500
        id_to_text: dict[str, str] = {}
        conn = self._connect()
        try:
            for i in range(0, len(doc_ids), max_params):
                chunk = doc_ids[i:i + max_params]
                placeholders = ",".join("?" for _ in chunk)
                rows = conn.execute(
                    f"SELECT doc_id, text FROM documents WHERE doc_id IN ({placeholders})",
                    chunk,
                ).fetchall()
                id_to_text.update({r[0]: r[1] for r in rows})
        finally:
            conn.close()

        texts, found_ids, missing_ids = [], [], []
        for did in doc_ids:
            if did in id_to_text:
                texts.append(id_to_text[did])
                found_ids.append(did)
            else:
                missing_ids.append(did)

        return texts, found_ids, missing_ids

    @staticmethod
    def build_from_tsv(tsv_path: str, db_path: str):
        """One-time build: collection.tsv → docstore.sqlite"""
        conn = sqlite3.connect(db_path)
        conn.execute("CREATE TABLE documents (doc_id TEXT PRIMARY KEY, text TEXT)")
        batch = []
        with open(tsv_path) as f:
            for line in f:
                doc_id, text = line.strip().split("\t", 1)
                batch.append((doc_id, text))
                if len(batch) >= 50000:
                    conn.executemany("INSERT INTO documents VALUES (?,?)", batch)
                    conn.commit()
                    batch = []
        if batch:
            conn.executemany("INSERT INTO documents VALUES (?,?)", batch)
            conn.commit()
        conn.execute("PRAGMA optimize")
        conn.close()
```

---

## GPU WORKER — SERVER

```python
# gpu_worker/server.py

import os, json, time, signal, threading, asyncio, base64, logging, uuid
import torch, numpy as np, uvicorn
from pathlib import Path
from datetime import datetime, timezone
from fastapi import FastAPI, HTTPException, Depends, Header
from pydantic import BaseModel, Field
from contextlib import asynccontextmanager
from dataclasses import dataclass

log = logging.getLogger(__name__)
PROCESS_START_TIME = time.time()

# ═══════════════════════════════════════════════════════════
# AUTH
# ═══════════════════════════════════════════════════════════

EXPECTED_TOKEN = os.environ.get("IR_EVAL_TOKEN", "")

def verify_token(authorization: str = Header(...)):
    if not EXPECTED_TOKEN:
        raise HTTPException(500, "IR_EVAL_TOKEN not set on worker")
    if authorization != f"Bearer {EXPECTED_TOKEN}":
        raise HTTPException(401, "Invalid token")

def parse_request_id_or_400(request_id: str) -> str:
    """Strict UUID validation to prevent path traversal and malformed IDs."""
    try:
        return str(uuid.UUID(request_id))
    except ValueError:
        raise HTTPException(400, "request_id must be a valid UUID")

MAX_EMBED_TEXTS = int(os.environ.get("IR_EVAL_MAX_EMBED_TEXTS", "512"))
MAX_INLINE_EMBED_BYTES = int(os.environ.get("IR_EVAL_MAX_INLINE_EMBED_BYTES", str(8 * 1024 * 1024)))


# ═══════════════════════════════════════════════════════════
# GRACEFUL SHUTDOWN (tracks active requests, awaits drain)
# ═══════════════════════════════════════════════════════════

class ShutdownState:
    def __init__(self):
        self.draining = False
        self.active_requests = 0
        self._lock = asyncio.Lock()
        self._drained = asyncio.Event()
        self._drained.set()  # initially "drained" (no active work)

    async def enter_request(self) -> bool:
        async with self._lock:
            if self.draining:
                return False
            self.active_requests += 1
            self._drained.clear()
            return True

    async def exit_request(self):
        async with self._lock:
            self.active_requests -= 1
            if self.active_requests <= 0:
                self.active_requests = 0
                self._drained.set()

    async def wait_for_drain(self, timeout: float = 60.0) -> bool:
        try:
            await asyncio.wait_for(self._drained.wait(), timeout=timeout)
            return True
        except asyncio.TimeoutError:
            return False

shutdown = ShutdownState()

# Signal handler (runs in main thread, sets flag for async watcher)
_shutdown_requested = threading.Event()

def handle_signal(signum, frame):
    _shutdown_requested.set()

signal.signal(signal.SIGTERM, handle_signal)
signal.signal(signal.SIGUSR1, handle_signal)

async def shutdown_watcher():
    """Background task: watches for SIGTERM/USR1, drains, exits."""
    while True:
        if _shutdown_requested.is_set():
            shutdown.draining = True
            log.info("[SHUTDOWN] Draining active requests...")
            drain_timeout = 300 if _background_jobs else 60
            drained = await shutdown.wait_for_drain(timeout=drain_timeout)
            if drained:
                log.info("[SHUTDOWN] All requests complete. Exiting.")
            else:
                log.warning(f"[SHUTDOWN] Timeout. {shutdown.active_requests} requests still active.")
            os._exit(0)
        await asyncio.sleep(1)


# ═══════════════════════════════════════════════════════════
# WALL TIME (read from Slurm environment — single source of truth)
# ═══════════════════════════════════════════════════════════

def get_wall_seconds_remaining() -> int:
    """Derive remaining wall time from Slurm environment."""
    # Best: SLURM_JOB_END_TIME is a Unix timestamp
    end_time = os.environ.get("SLURM_JOB_END_TIME")
    if end_time:
        return max(0, int(end_time) - int(time.time()))

    # Fallback: parse from squeue
    job_id = os.environ.get("SLURM_JOB_ID")
    if job_id:
        try:
            import subprocess
            result = subprocess.run(
                ["squeue", "-j", job_id, "-h", "-o", "%L"],
                capture_output=True, text=True, timeout=5,
            )
            if result.returncode == 0 and result.stdout.strip():
                t = result.stdout.strip()
                days = 0
                if "-" in t:  # DD-HH:MM:SS
                    d, t = t.split("-", 1)
                    days = int(d)
                parts = t.split(":")
                if len(parts) == 3:      # HH:MM:SS
                    h, m, s = map(int, parts)
                elif len(parts) == 2:    # MM:SS
                    h = 0
                    m, s = map(int, parts)
                else:
                    h = m = s = 0
                return days * 86400 + h * 3600 + m * 60 + s
        except Exception:
            pass

    # Last resort
    log.warning("Could not determine Slurm wall time; defaulting to 7h")
    return 7 * 3600


# ═══════════════════════════════════════════════════════════
# MODEL MANAGER (explicit multi-GPU + concurrency lock)
# ═══════════════════════════════════════════════════════════

class ModelManager:
    def __init__(self, vscratch_path: str, scratch_path: str):
        self.vscratch = Path(vscratch_path)
        self.scratch = Path(scratch_path)
        self.loaded_models: dict[str, dict] = {}
        self.device_count = torch.cuda.device_count()
        self._load_lock = threading.Lock()

    def get_or_load(self, model_name: str, model_type: str = "embedding"):
        if model_name in self.loaded_models:
            self.loaded_models[model_name]["last_used"] = time.time()
            return self.loaded_models[model_name]

        with self._load_lock:
            # Double-check after acquiring lock
            if model_name in self.loaded_models:
                return self.loaded_models[model_name]
            if model_type == "embedding":
                return self._load_embedding(model_name)
            elif model_type == "reranker":
                return self._load_reranker(model_name)

    def _load_embedding(self, model_name: str):
        from shared.model_registry import get_model
        spec = get_model(model_name)

        if spec.num_gpus >= 2:
            # Explicit accelerate device_map for 7B+ models
            from transformers import AutoModel, AutoTokenizer
            tokenizer = AutoTokenizer.from_pretrained(
                model_name, trust_remote_code=True)
            model = AutoModel.from_pretrained(
                model_name,
                device_map="auto",
                torch_dtype=torch.float16,
                trust_remote_code=True,
            )
            model.eval()
            entry = {
                "model": model, "tokenizer": tokenizer,
                "type": "embedding_hf", "spec": spec,
                "last_used": time.time(),
            }
        else:
            from sentence_transformers import SentenceTransformer
            model = SentenceTransformer(model_name, device="cuda:0")
            entry = {
                "model": model, "type": "embedding_st", "spec": spec,
                "last_used": time.time(),
            }

        self.loaded_models[model_name] = entry
        return entry

    def _load_reranker(self, model_name: str):
        from sentence_transformers import CrossEncoder
        from shared.model_registry import get_model
        spec = get_model(model_name)
        model = CrossEncoder(
            model_name, device="cuda:0",
            max_length=512, trust_remote_code=True,
        )
        entry = {
            "model": model, "type": "reranker", "spec": spec,
            "last_used": time.time(),
        }
        self.loaded_models[model_name] = entry
        return entry

    def unload(self, model_name: str):
        with self._load_lock:
            if model_name in self.loaded_models:
                del self.loaded_models[model_name]
                torch.cuda.empty_cache()
                return True
            return False

    def gpu_status(self):
        return [{
            "device": i,
            "name": torch.cuda.get_device_name(i),
            "total_gb": round(
                torch.cuda.get_device_properties(i).total_memory / 1e9, 1),
            "used_gb": round(torch.cuda.memory_allocated(i) / 1e9, 1),
        } for i in range(self.device_count)]

    def loaded_model_info(self):
        return [{
            "model": name,
            "dtype": entry["spec"].dtype,
            "memory_gb": entry["spec"].gpu_memory_gb,
            "last_used": datetime.fromtimestamp(
                entry["last_used"], tz=timezone.utc
            ).isoformat(timespec="seconds").replace("+00:00", "Z"),
        } for name, entry in self.loaded_models.items()]


# ═══════════════════════════════════════════════════════════
# PERSISTENCE (atomic write with proper fsync)
# ═══════════════════════════════════════════════════════════

def _fsync_dir(path: Path):
    try:
        dir_fd = os.open(path, os.O_DIRECTORY)
        os.fsync(dir_fd)
        os.close(dir_fd)
    except Exception:
        pass

def persist_result(vscratch: Path, request_id: str, data: dict) -> str:
    request_id = str(uuid.UUID(request_id))
    results_dir = vscratch / "results"
    results_dir.mkdir(parents=True, exist_ok=True)
    output_path = results_dir / f"{request_id}.json"
    tmp_path = output_path.with_suffix(".tmp")
    with open(tmp_path, "w") as f:
        json.dump(data, f)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp_path, output_path)
    _fsync_dir(results_dir)
    return str(output_path)

def persist_embeddings(vscratch: Path, request_id: str,
                       embeddings: np.ndarray) -> str:
    request_id = str(uuid.UUID(request_id))
    results_dir = vscratch / "results"
    results_dir.mkdir(parents=True, exist_ok=True)
    bin_path = results_dir / f"{request_id}.f16bin"
    tmp_path = bin_path.with_suffix(".tmp")
    with open(tmp_path, "wb") as f:
        embeddings.astype(np.float16).tofile(f)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp_path, bin_path)
    _fsync_dir(results_dir)
    return str(bin_path)


# ═══════════════════════════════════════════════════════════
# ENCODING (HF transformers path for device_map=auto models)
# ═══════════════════════════════════════════════════════════

@dataclass(frozen=True)
class EmbeddingAdapter:
    query_prefix: str = ""
    doc_prefix: str = ""
    pooling: str = "mean"   # "mean" | "cls"
    max_length: int = 512

EMBEDDING_ADAPTERS: dict[str, EmbeddingAdapter] = {
    # Keep defaults conservative; tune with model cards/benchmarks.
    "Alibaba-NLP/qwen3-embedding-8b": EmbeddingAdapter(
        query_prefix="query: ", doc_prefix="passage: ", pooling="mean", max_length=512
    ),
    "intfloat/e5-mistral-7b-instruct": EmbeddingAdapter(
        query_prefix="Instruct: Retrieve relevant passages.\nQuery: ",
        doc_prefix="passage: ",
        pooling="mean",
        max_length=512,
    ),
    "nvidia/NV-Embed-v2": EmbeddingAdapter(
        query_prefix="query: ", doc_prefix="passage: ", pooling="mean", max_length=512
    ),
}

def _adapter_for(model_name: str) -> EmbeddingAdapter:
    return EMBEDDING_ADAPTERS.get(model_name, EmbeddingAdapter())

def _prepare_texts(texts: list[str], text_type: str, adapter: EmbeddingAdapter) -> list[str]:
    prefix = adapter.query_prefix if text_type == "query" else adapter.doc_prefix
    if not prefix:
        return texts
    return [f"{prefix}{t}" for t in texts]

def _pool(token_embeddings, mask, strategy: str):
    if strategy == "cls":
        return token_embeddings[:, 0]
    # default mean pooling
    return (token_embeddings * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1e-9)

def _encode_hf(entry, texts, adapter: EmbeddingAdapter, precision: str = "float16"):
    """Encode with HF transformers for sharded (device_map='auto') models."""
    tokenizer = entry["tokenizer"]
    model = entry["model"]

    encoded = tokenizer(
        texts, padding=True, truncation=True,
        max_length=adapter.max_length, return_tensors="pt",
    )

    # For device_map="auto", find the device of the first real parameter.
    # Accelerate's hooks handle cross-device dispatch during forward().
    first_device = next(model.parameters()).device
    encoded = {k: v.to(first_device) for k, v in encoded.items()}

    with torch.no_grad():
        outputs = model(**encoded)

    # Output may land on a different device after sharded forward pass
    token_embeddings = outputs.last_hidden_state
    mask = encoded["attention_mask"].unsqueeze(-1).float()
    mask = mask.to(token_embeddings.device)

    embeddings = _pool(token_embeddings, mask, adapter.pooling)
    embeddings = torch.nn.functional.normalize(embeddings, p=2, dim=1)
    out = embeddings.float().cpu().numpy()
    return out.astype(np.float16 if precision == "float16" else np.float32)


# ═══════════════════════════════════════════════════════════
# APP + LIFESPAN
# ═══════════════════════════════════════════════════════════

manager: ModelManager = None
docstore = None
_background_jobs: dict[str, asyncio.Task] = {}
_output_dir_claims: dict[str, str] = {}  # output_dir -> request_id (active only)
_admission_lock = asyncio.Lock()

@asynccontextmanager
async def lifespan(app: FastAPI):
    global manager, docstore
    vscratch = os.environ.get("IR_EVAL_HOME", "/vscratch")
    scratch = os.environ.get("IR_EVAL_SCRATCH", "/tmp")

    manager = ModelManager(vscratch, scratch)

    from gpu_worker.docstore import DocStore
    db_path = os.path.join(vscratch, "data/msmarco/docstore.sqlite")
    if os.path.exists(db_path):
        docstore = DocStore(db_path)

    watcher = asyncio.create_task(shutdown_watcher())
    yield
    watcher.cancel()

app = FastAPI(title="IR Eval Lab GPU Worker", lifespan=lifespan)


# ═══════════════════════════════════════════════════════════
# ENDPOINTS
# ═══════════════════════════════════════════════════════════

# ── POST /embed ──

class EmbedRequest(BaseModel):
    request_id: str
    model: str
    texts: list[str] = Field(min_length=1, max_length=512)
    text_type: str = "query"
    precision: str = "float16"

@app.post("/embed", dependencies=[Depends(verify_token)])
async def embed(req: EmbedRequest):
    if not await shutdown.enter_request():
        raise HTTPException(503, "Worker is draining")
    try:
        vscratch = Path(manager.vscratch)
        req_id = parse_request_id_or_400(req.request_id)

        if req.precision != "float16":
            raise HTTPException(400, "Only precision='float16' is supported in v5.2")
        if req.text_type not in {"query", "document"}:
            raise HTTPException(400, "text_type must be 'query' or 'document'")
        if len(req.texts) > MAX_EMBED_TEXTS:
            raise HTTPException(400, f"Too many texts: {len(req.texts)} > {MAX_EMBED_TEXTS}")

        # ── Idempotency: check for BOTH metadata AND binary ──
        meta_path = vscratch / "results" / f"{req_id}.json"
        bin_path = vscratch / "results" / f"{req_id}.f16bin"

        if meta_path.exists() and bin_path.exists():
            with open(meta_path) as f:
                meta = json.load(f)
            raw = np.fromfile(bin_path, dtype=np.float16)
            meta["embeddings_b64"] = base64.b64encode(raw.tobytes()).decode()
            return meta

        # ── Validate model ──
        from shared.model_registry import get_model, ModelType
        try:
            spec = get_model(req.model)
        except ValueError as e:
            raise HTTPException(400, str(e))
        if spec.model_type != ModelType.EMBEDDING:
            raise HTTPException(400, f"{req.model} is not an embedding model")
        adapter = _adapter_for(req.model)
        prepared_texts = _prepare_texts(req.texts, req.text_type, adapter)

        # ── Load model ──
        entry = manager.get_or_load(req.model, "embedding")

        # ── Token-based batch validation (actual tokenizer) ──
        if entry["type"] == "embedding_hf":
            tokenizer = entry["tokenizer"]
        else:
            tokenizer = entry["model"].tokenizer

        token_counts = [
            len(tokenizer.encode(t, truncation=True, max_length=adapter.max_length))
            for t in prepared_texts
        ]
        total_tokens = sum(token_counts)

        # Per-tier limits: sharded models have less batch throughput
        TOKEN_LIMITS = {0: 128_000, 1: 64_000, 2: 32_000}
        limit = TOKEN_LIMITS.get(spec.num_gpus, 64_000)

        if total_tokens > limit:
            raise HTTPException(400,
                f"Batch too large: {total_tokens} tokens (limit {limit}). "
                f"Split into smaller batches.")

        # ── Encode ──
        t0 = time.time()

        if entry["type"] == "embedding_st":
            embeddings = entry["model"].encode(
                prepared_texts, batch_size=len(prepared_texts),
                normalize_embeddings=True, show_progress_bar=False,
            )
        else:
            embeddings = _encode_hf(entry, prepared_texts, adapter, req.precision)

        embeddings = embeddings.astype(np.float16)
        elapsed_ms = (time.time() - t0) * 1000

        # ── Persist binary + metadata ──
        persist_embeddings(vscratch, req_id, embeddings)
        meta = {
            "request_id": req_id,
            "model": req.model,
            "dimension": int(embeddings.shape[1]),
            "count": int(embeddings.shape[0]),
            "text_type": req.text_type,
            "precision": req.precision,
            "time_ms": round(elapsed_ms, 1),
            "vscratch_bin": str(bin_path),
            "vscratch_meta": str(meta_path),
        }
        persist_result(vscratch, req_id, meta)

        inline_bytes = embeddings.nbytes
        if inline_bytes > MAX_INLINE_EMBED_BYTES:
            raise HTTPException(
                413,
                f"Inline embedding payload too large ({inline_bytes} bytes). "
                f"Reduce batch size or fetch from vscratch_bin."
            )

        # ── Return with inline b64 ──
        return {
            **meta,
            "embeddings_b64": base64.b64encode(embeddings.tobytes()).decode(),
        }
    finally:
        await shutdown.exit_request()


# ── POST /embed/corpus ──

class EmbedCorpusRequest(BaseModel):
    request_id: str
    model: str
    corpus_path: str
    output_dir: str
    batch_size: int = 256
    checkpoint_every: int = 10000
    precision: str = "float16"
    total_docs: int | None = None

def _count_corpus_lines(corpus_path: str) -> int:
    """Count corpus rows in a worker thread; do not block the event loop."""
    with open(corpus_path) as f:
        return sum(1 for _ in f)

def _estimate_corpus_hours(total_docs: int | None) -> float | None:
    """
    ETA heuristic.
    Tune with IR_EVAL_EMBED_DOCS_PER_HOUR from production measurements.
    Default 1,965,000 docs/hour makes 8.84M docs ~= 4.5h.
    """
    if not total_docs:
        return None
    docs_per_hour = float(os.environ.get("IR_EVAL_EMBED_DOCS_PER_HOUR", "1965000"))
    return round(total_docs / max(docs_per_hour, 1.0), 1)

@app.post("/embed/corpus", dependencies=[Depends(verify_token)])
async def embed_corpus(req: EmbedCorpusRequest):
    """
    Kick off (or resume) a full-corpus embedding job.
    This endpoint returns immediately; progress is tracked in <output_dir>/meta.json and via GET /embed/corpus/status/{request_id}.
    """
    if shutdown.draining:
        raise HTTPException(503, "Worker is draining")

    req_id = parse_request_id_or_400(req.request_id)
    from shared.model_registry import get_model, ModelType
    try:
        spec = get_model(req.model)
    except ValueError as e:
        raise HTTPException(400, str(e))
    if spec.model_type != ModelType.EMBEDDING:
        raise HTTPException(400, f"{req.model} is not an embedding model")

    requested_output_dir = Path(req.output_dir).resolve()
    pointer_output_dir = _read_corpus_job_pointer(req_id)
    if pointer_output_dir and Path(pointer_output_dir).resolve() != requested_output_dir:
        raise HTTPException(
            409,
            f"request_id {req_id} is already bound to output_dir={pointer_output_dir}. "
            f"Reuse that output_dir or pick a new request_id.",
        )

    output_dir = Path(pointer_output_dir).resolve() if pointer_output_dir else requested_output_dir
    req = req.model_copy(update={"request_id": req_id, "output_dir": str(output_dir)})
    output_dir.mkdir(parents=True, exist_ok=True)
    meta_path = output_dir / "meta.json"

    corpus_total = req.total_docs
    if corpus_total is None:
        try:
            corpus_total = await asyncio.to_thread(_count_corpus_lines, req.corpus_path)
        except Exception:
            corpus_total = None

    est_hours = _estimate_corpus_hours(corpus_total)

    # If this request_id is already running, do not launch another task.
    existing_task = _background_jobs.get(req_id)
    if existing_task and not existing_task.done():
        return {
            "request_id": req_id,
            "status": "in_progress",
            "output_dir": str(output_dir),
            "total_docs": corpus_total,
            "estimated_time_hours": est_hours,
        }

    # Already completed?
    if meta_path.exists():
        with open(meta_path) as f:
            meta = json.load(f)
        if meta.get("status") == "completed":
            return {
                "request_id": req_id,
                "status": "completed",
                "output_dir": str(output_dir),
                "total_docs": meta.get("total_docs", corpus_total),
                "estimated_time_hours": 0,
            }

        # If the job is in progress, return status without starting a second background task.
        existing_task = _background_jobs.get(req_id)
        if meta.get("status") == "in_progress" and existing_task and not existing_task.done():
            return {
                "request_id": req_id,
                "status": "in_progress",
                "output_dir": str(output_dir),
                "total_docs": meta.get("total_docs", corpus_total),
                "estimated_time_hours": est_hours,
            }

    # If a background task exists but is done, treat it as finished/failed based on exception.
    existing_task = _background_jobs.get(req_id)
    if existing_task and existing_task.done():
        try:
            exc = existing_task.exception()
        except asyncio.CancelledError:
            exc = RuntimeError("cancelled")
        _background_jobs.pop(req_id, None)
        if exc:
            # If meta isn't already marked failed, mark it failed now.
            _safe_write_meta(
                output_dir, meta_path, req, total_docs=corpus_total,
                status="failed", error=str(exc), dimension=spec.dimension
            )

    # Start a new background job with admission control:
    # single-flight per output_dir to prevent shard/meta races.
    async with _admission_lock:
        owner = _output_dir_claims.get(str(output_dir))
        if owner and owner != req_id:
            raise HTTPException(
                409,
                f"output_dir {output_dir} is already in use by request_id={owner}"
            )

        if not await shutdown.enter_request():
            raise HTTPException(503, "Worker is draining")

        _output_dir_claims[str(output_dir)] = req_id
        if not pointer_output_dir:
            _write_corpus_job_pointer(req_id, str(output_dir))

        task = asyncio.create_task(
            _run_corpus_embedding(req, req_id, corpus_total, spec.dimension, str(output_dir))
        )
        _background_jobs[req_id] = task

    def _cleanup(_t: asyncio.Task):
        _background_jobs.pop(req_id, None)
        if _output_dir_claims.get(str(output_dir)) == req_id:
            _output_dir_claims.pop(str(output_dir), None)

    task.add_done_callback(_cleanup)

    return {
        "request_id": req_id,
        "status": "started",
        "output_dir": str(output_dir),
        "total_docs": corpus_total,
        "estimated_time_hours": est_hours,
    }

@app.get("/embed/corpus/status/{request_id}", dependencies=[Depends(verify_token)])
async def embed_corpus_status(request_id: str):
    """
    Return the current meta.json for this request_id, plus task_state if the worker is still alive.
    Durable mapping is stored at /vscratch/results/corpus-<request_id>.json.
    """
    req_id = parse_request_id_or_400(request_id)
    output_dir = _read_corpus_job_pointer(req_id)
    if not output_dir:
        raise HTTPException(404, "Job not found")
    output_dir = Path(output_dir)
    meta_path = output_dir / "meta.json"
    if not meta_path.exists():
        raise HTTPException(404, "meta.json not found for job")

    with open(meta_path) as f:
        meta = json.load(f)

    task = _background_jobs.get(req_id)
    if task is None:
        meta["task_state"] = "not_running"
    elif task.done():
        try:
            exc = task.exception()
        except asyncio.CancelledError:
            exc = RuntimeError("cancelled")
        meta["task_state"] = "failed" if exc else "completed"
        if exc and meta.get("status") != "failed":
            meta["status"] = "failed"
            meta["error"] = str(exc)
    else:
        meta["task_state"] = "running"

    return meta

def _corpus_job_pointer_path(vscratch: Path, request_id: str) -> Path:
    request_id = str(uuid.UUID(request_id))
    return vscratch / "results" / f"corpus-{request_id}.json"

def _write_corpus_job_pointer(request_id: str, output_dir: str):
    vscratch = Path(manager.vscratch)
    results_dir = vscratch / "results"
    results_dir.mkdir(parents=True, exist_ok=True)
    path = _corpus_job_pointer_path(vscratch, request_id)
    tmp = path.with_suffix(".tmp")
    payload = {"request_id": request_id, "output_dir": output_dir, "updated_at": time.time()}
    with open(tmp, "w") as f:
        json.dump(payload, f)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)
    _fsync_dir(results_dir)

def _read_corpus_job_pointer(request_id: str) -> str | None:
    vscratch = Path(manager.vscratch)
    try:
        path = _corpus_job_pointer_path(vscratch, request_id)
    except ValueError:
        return None
    if not path.exists():
        return None
    with open(path) as f:
        payload = json.load(f)
    return payload.get("output_dir")

def _safe_write_meta(output_dir: Path, meta_path: Path, req: EmbedCorpusRequest,
                     total_docs: int | None, status: str, docs_completed: int = 0,
                     num_shards: int = 0, error: str | None = None,
                     dimension: int | None = None, last_line_num: int = -1):
    meta = {
        "request_id": req.request_id,
        "model": req.model,
        "dimension": dimension,
        "dtype": req.precision,
        "total_docs": total_docs,
        "docs_completed": docs_completed,
        "last_line_num": last_line_num,
        "num_shards": num_shards,
        "has_doc_id_sidecars": True,
        "status": status,
        "last_checkpoint": datetime.now(timezone.utc)
        .isoformat(timespec="seconds")
        .replace("+00:00", "Z"),
    }
    if error:
        meta["error"] = error

    tmp = meta_path.with_suffix(".tmp")
    with open(tmp, "w") as mf:
        json.dump(meta, mf)
        mf.flush()
        os.fsync(mf.fileno())
    os.replace(tmp, meta_path)
    _fsync_dir(output_dir)

async def _run_corpus_embedding(
    req: EmbedCorpusRequest,
    req_id: str,
    total_docs: int | None,
    dimension: int | None,
    output_dir: str,
):
    """Run corpus embedding off the event loop; keep only orchestration async."""
    normalized_req = req.model_copy(update={"request_id": req_id, "output_dir": output_dir})
    try:
        await asyncio.to_thread(_run_corpus_embedding_sync, normalized_req, total_docs, dimension)
    finally:
        # Mark this long-running job as part of drain accounting.
        await shutdown.exit_request()

def _run_corpus_embedding_sync(
    req: EmbedCorpusRequest,
    total_docs: int | None,
    dimension: int | None,
):
    """Background: encode full corpus in checkpointed shards with atomic writes."""
    output_dir = Path(req.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    meta_path = output_dir / "meta.json"

    # Resume state
    docs_completed = 0
    shard_idx = 0
    last_line_num = -1
    if meta_path.exists():
        try:
            with open(meta_path) as f:
                meta = json.load(f)
            docs_completed = int(meta.get("docs_completed") or 0)
            shard_idx = int(meta.get("num_shards") or 0)
            last_line_num = int(meta.get("last_line_num", -1))
            if total_docs is None:
                total_docs = meta.get("total_docs")
            if dimension is None:
                dimension = meta.get("dimension")
        except Exception:
            docs_completed, shard_idx, last_line_num = 0, 0, -1

    batch_texts: list[str] = []
    batch_doc_ids: list[str] = []
    shard_buffer: list[np.ndarray] = []
    shard_doc_ids: list[str] = []

    def _flush_shard():
        nonlocal shard_idx, shard_buffer, shard_doc_ids
        if not shard_buffer:
            return
        all_vecs = np.concatenate(shard_buffer)
        vec_path = output_dir / f"shard-{shard_idx:05d}.f16bin"
        ids_path = output_dir / f"shard-{shard_idx:05d}.ids"
        vec_tmp = vec_path.with_suffix(".tmp")
        ids_tmp = ids_path.with_suffix(".tmp")

        with open(vec_tmp, "wb") as sf:
            all_vecs.tofile(sf)
            sf.flush()
            os.fsync(sf.fileno())
        with open(ids_tmp, "w") as idf:
            idf.write("\n".join(shard_doc_ids))
            idf.write("\n")
            idf.flush()
            os.fsync(idf.fileno())

        os.replace(vec_tmp, vec_path)
        os.replace(ids_tmp, ids_path)
        _fsync_dir(output_dir)
        shard_buffer = []
        shard_doc_ids = []
        shard_idx += 1

    try:
        from shared.model_registry import get_model, ModelType
        try:
            spec = get_model(req.model)
        except ValueError as e:
            raise RuntimeError(str(e))
        if spec.model_type != ModelType.EMBEDDING:
            raise RuntimeError(f"{req.model} is not an embedding model")
        if dimension is None:
            dimension = spec.dimension

        entry = manager.get_or_load(req.model, "embedding")
        adapter = _adapter_for(req.model)

        # Ensure meta exists
        _safe_write_meta(output_dir, meta_path, req, total_docs=total_docs,
                         status="in_progress", docs_completed=docs_completed,
                         num_shards=shard_idx, dimension=dimension,
                         last_line_num=last_line_num)

        with open(req.corpus_path) as f:
            for line_num, line in enumerate(f):
                if line_num <= last_line_num:
                    continue
                last_line_num = line_num

                if shutdown.draining:
                    # Safe-to-resume checkpoint on drain signal
                    if batch_texts:
                        prepared = _prepare_texts(batch_texts, "document", adapter)
                        if entry["type"] == "embedding_st":
                            vecs = entry["model"].encode(
                                prepared,
                                batch_size=len(prepared),
                                normalize_embeddings=True,
                                show_progress_bar=False,
                            )
                        else:
                            vecs = _encode_hf(entry, prepared, adapter, "float16")
                        shard_buffer.append(np.asarray(vecs, dtype=np.float16))
                        shard_doc_ids.extend(batch_doc_ids)
                        docs_completed += len(batch_texts)
                        batch_texts, batch_doc_ids = [], []
                    _flush_shard()
                    _safe_write_meta(
                        output_dir, meta_path, req, total_docs=total_docs,
                        status="draining", docs_completed=docs_completed,
                        num_shards=shard_idx, dimension=dimension,
                        last_line_num=last_line_num,
                    )
                    return

                parts = line.rstrip("\n").split("\t", 1)
                if len(parts) != 2:
                    continue
                doc_id, doc_text = parts
                batch_texts.append(doc_text)
                batch_doc_ids.append(doc_id)

                if len(batch_texts) >= req.batch_size:
                    prepared = _prepare_texts(batch_texts, "document", adapter)
                    if entry["type"] == "embedding_st":
                        vecs = entry["model"].encode(
                            prepared,
                            batch_size=len(prepared),
                            normalize_embeddings=True,
                            show_progress_bar=False,
                        )
                    else:
                        vecs = _encode_hf(entry, prepared, adapter, "float16")

                    shard_buffer.append(np.asarray(vecs, dtype=np.float16))
                    shard_doc_ids.extend(batch_doc_ids)
                    docs_completed += len(batch_texts)
                    batch_texts, batch_doc_ids = [], []

                    if docs_completed % req.checkpoint_every < req.batch_size:
                        _flush_shard()
                        _safe_write_meta(output_dir, meta_path, req, total_docs=total_docs,
                                         status="in_progress", docs_completed=docs_completed,
                                         num_shards=shard_idx, dimension=dimension,
                                         last_line_num=last_line_num)

        # Flush remaining
        if batch_texts:
            prepared = _prepare_texts(batch_texts, "document", adapter)
            if entry["type"] == "embedding_st":
                vecs = entry["model"].encode(
                    prepared,
                    batch_size=len(prepared),
                    normalize_embeddings=True,
                    show_progress_bar=False,
                )
            else:
                vecs = _encode_hf(entry, prepared, adapter, "float16")

            shard_buffer.append(np.asarray(vecs, dtype=np.float16))
            shard_doc_ids.extend(batch_doc_ids)
            docs_completed += len(batch_texts)
            batch_texts, batch_doc_ids = [], []

        _flush_shard()
        _safe_write_meta(output_dir, meta_path, req, total_docs=total_docs,
                         status="completed", docs_completed=docs_completed,
                         num_shards=shard_idx, dimension=dimension,
                         last_line_num=last_line_num)

    except Exception as e:
        _safe_write_meta(output_dir, meta_path, req, total_docs=total_docs,
                         status="failed", docs_completed=docs_completed,
                         num_shards=shard_idx, error=str(e), dimension=dimension,
                         last_line_num=last_line_num)
        raise


class RerankRequest(BaseModel):
    request_id: str
    model: str
    query: str
    doc_ids: list[str] = Field(min_length=1)
    top_k: int = 10

@app.post("/rerank", dependencies=[Depends(verify_token)])
async def rerank(req: RerankRequest):
    if not await shutdown.enter_request():
        raise HTTPException(503, "Worker is draining")
    try:
        vscratch = Path(manager.vscratch)
        req_id = parse_request_id_or_400(req.request_id)

        # Idempotency
        result_path = vscratch / "results" / f"{req_id}.json"
        if result_path.exists():
            with open(result_path) as f:
                return json.load(f)

        if docstore is None:
            raise HTTPException(500, "Docstore not loaded. Run setup-vscratch.sh first.")

        from shared.model_registry import get_model, ModelType
        try:
            spec = get_model(req.model)
        except ValueError as e:
            raise HTTPException(400, str(e))
        if spec.model_type != ModelType.RERANKER:
            raise HTTPException(400, f"{req.model} is not a reranker")

        t0 = time.time()
        entry = manager.get_or_load(req.model, "reranker")

        # Read texts from docstore — handles missing doc_ids gracefully
        texts, found_ids, missing_ids = docstore.get_texts(req.doc_ids)

        if missing_ids:
            log.warning(
                f"Rerank {req.request_id}: {len(missing_ids)} doc_ids not found "
                f"(first 5: {missing_ids[:5]})"
            )

        if not found_ids:
            raise HTTPException(400, "None of the provided doc_ids exist in docstore")

        pairs = [(req.query, text) for text in texts]
        scores = entry["model"].predict(pairs)
        elapsed_ms = (time.time() - t0) * 1000

        ranked = sorted(zip(found_ids, scores), key=lambda x: x[1], reverse=True)
        rankings = [
            {"doc_id": did, "score": float(s), "rank": i + 1}
            for i, (did, s) in enumerate(ranked[:req.top_k])
        ]

        result = {
            "request_id": req_id,
            "rankings": rankings,
            "num_missing": len(missing_ids),
            "time_ms": round(elapsed_ms, 1),
        }
        # Include vscratch_path in the persisted idempotency payload
        result["vscratch_path"] = str(vscratch / "results" / f"{req_id}.json")
        persist_result(vscratch, req_id, result)
        return result
    finally:
        await shutdown.exit_request()


@app.get("/models", dependencies=[Depends(verify_token)])
async def list_models():
    return {"loaded_models": manager.loaded_model_info() if manager else []}


class UnloadRequest(BaseModel):
    model: str


@app.post("/unload", dependencies=[Depends(verify_token)])
async def unload_model(req: UnloadRequest):
    removed = manager.unload(req.model) if manager else False
    return {"model": req.model, "unloaded": removed}


# ── GET /health ──

@app.get("/health")
async def health():
    return {
        "status": "draining" if shutdown.draining else "ok",
        "gpu_count": manager.device_count if manager else 0,
        "gpus": manager.gpu_status() if manager else [],
        "loaded_models": manager.loaded_model_info() if manager else [],
        "uptime_seconds": int(time.time() - PROCESS_START_TIME),
        "slurm_job_id": os.environ.get("SLURM_JOB_ID", "unknown"),
        "time_remaining_seconds": get_wall_seconds_remaining(),
        "draining": shutdown.draining,
    }
```

---

## SLURM SCRIPTS

### GPU Worker (long-running service)

```bash
#!/bin/bash -l
#SBATCH --job-name=ir-eval-gpu-worker
#SBATCH --cluster=ub-hpc
#SBATCH --partition=general-compute
#SBATCH --qos=general-compute
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=96G
#SBATCH --gpus-per-node=2
#SBATCH --constraint=H100
#SBATCH --time=08:00:00
#SBATCH --signal=B:USR1@120
#SBATCH --output=/vscratch/%g/ir-eval-lab/logs/worker-%j.out
#SBATCH --error=/vscratch/%g/ir-eval-lab/logs/worker-%j.err

export IR_EVAL_HOME="/vscratch/${SLURM_JOB_ACCOUNT}/ir-eval-lab"
export HF_HOME="${IR_EVAL_HOME}/models/huggingface"
export TRANSFORMERS_CACHE="${HF_HOME}"
export TORCH_HOME="${IR_EVAL_HOME}/models/torch"
export TMPDIR="${SLURMTMPDIR}"
export IR_EVAL_SCRATCH="${SLURMTMPDIR}/ir-eval"

mkdir -p "${IR_EVAL_SCRATCH}"

echo "=== IR EVAL GPU WORKER ==="
echo "Node: $(hostname)"
echo "Job:  ${SLURM_JOB_ID}"
echo "Port: 9000 (127.0.0.1 only)"
echo "Tunnel: ssh -L 9000:$(hostname):9000 ${USER}@vortex.ccr.buffalo.edu"
echo "Token: set IR_EVAL_TOKEN env var"
echo "Wall:  $(squeue -j ${SLURM_JOB_ID} -h -o '%l')"
echo "=========================="

# NOTE: no --wall-seconds arg. Worker reads SLURM_JOB_END_TIME directly.
apptainer exec --nv \
    --bind "${IR_EVAL_HOME}:${IR_EVAL_HOME}" \
    --bind "${SLURMTMPDIR}:${SLURMTMPDIR}" \
    "${IR_EVAL_HOME}/containers/ir-eval-worker.sif" \
    python -m gpu_worker.server \
        --host 127.0.0.1 \
        --port 9000 \
        --log-file "${IR_EVAL_HOME}/logs/worker-${SLURM_JOB_ID}.log"
```

### Batch Corpus Embedding

```bash
#!/bin/bash -l
#SBATCH --job-name=ir-eval-embed-corpus
#SBATCH --cluster=ub-hpc
#SBATCH --partition=general-compute
#SBATCH --qos=general-compute
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=96G
#SBATCH --gpus-per-node=2
#SBATCH --constraint=H100
#SBATCH --time=12:00:00
#SBATCH --signal=B:USR1@120
#SBATCH --output=/vscratch/%g/ir-eval-lab/logs/embed-%j.out
#SBATCH --error=/vscratch/%g/ir-eval-lab/logs/embed-%j.err

export IR_EVAL_HOME="/vscratch/${SLURM_JOB_ACCOUNT}/ir-eval-lab"
export HF_HOME="${IR_EVAL_HOME}/models/huggingface"
export TMPDIR="${SLURMTMPDIR}"

MODEL=${1:-"Alibaba-NLP/qwen3-embedding-8b"}

apptainer exec --nv \
    --bind "${IR_EVAL_HOME}:${IR_EVAL_HOME}" \
    --bind "${SLURMTMPDIR}:${SLURMTMPDIR}" \
    "${IR_EVAL_HOME}/containers/ir-eval-worker.sif" \
    python -m gpu_worker.embed_corpus \
        --model "${MODEL}" \
        --corpus "${IR_EVAL_HOME}/data/msmarco/collection.tsv" \
        --output "${IR_EVAL_HOME}/embeddings/$(echo ${MODEL} | tr '/' '--')" \
        --batch-size 256 \
        --checkpoint-every 10000 \
        --precision float16 \
        --num-gpus 2
```

### ColBERT Indexing (Checkpointed)

```bash
#!/bin/bash -l
#SBATCH --job-name=ir-eval-colbert-index
#SBATCH --cluster=ub-hpc
#SBATCH --partition=general-compute
#SBATCH --qos=general-compute
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=96G
#SBATCH --gpus-per-node=2
#SBATCH --constraint=H100
#SBATCH --time=24:00:00
#SBATCH --signal=B:USR1@120
#SBATCH --output=/vscratch/%g/ir-eval-lab/logs/colbert-%j.out
#SBATCH --error=/vscratch/%g/ir-eval-lab/logs/colbert-%j.err

export IR_EVAL_HOME="/vscratch/${SLURM_JOB_ACCOUNT}/ir-eval-lab"
export HF_HOME="${IR_EVAL_HOME}/models/huggingface"
export TMPDIR="${SLURMTMPDIR}"

apptainer exec --nv \
    --bind "${IR_EVAL_HOME}:${IR_EVAL_HOME}" \
    --bind "${SLURMTMPDIR}:${SLURMTMPDIR}" \
    "${IR_EVAL_HOME}/containers/ir-eval-worker.sif" \
    python -m gpu_worker.colbert_index \
        --checkpoint "colbert-ir/colbertv2.0" \
        --corpus "${IR_EVAL_HOME}/data/msmarco/collection.tsv" \
        --output "${IR_EVAL_HOME}/indexes/colbert-v2-msmarco" \
        --num-gpus 2 \
        --batch-size 512 \
        --resume
```

---

## LOCAL BACKEND — HPC CLIENT

```python
# backend/app/hpc/client.py

import httpx, json, asyncio, uuid, base64, logging
from pathlib import Path
from dataclasses import dataclass

log = logging.getLogger(__name__)

@dataclass
class HPCConfig:
    worker_url: str = "http://localhost:9000"
    auth_token: str = ""
    ssh_user: str = ""
    ssh_host: str = "vortex.ccr.buffalo.edu"
    vscratch_remote: str = ""
    timeout_seconds: int = 300
    retry_attempts: int = 3
    retry_delay: float = 5.0
    poll_interval: float = 10.0
    poll_timeout: float = 600.0
    max_inline_binary_bytes: int = 8 * 1024 * 1024

class HPCClient:

    def __init__(self, config: HPCConfig):
        self.config = config
        self.client = httpx.AsyncClient(
            base_url=config.worker_url,
            timeout=config.timeout_seconds,
            headers={"Authorization": f"Bearer {config.auth_token}"},
        )

    async def health_check(self) -> dict | None:
        try:
            resp = await self.client.get("/health")
            return resp.json() if resp.status_code == 200 else None
        except Exception:
            return None

    async def embed(self, model: str, texts: list[str],
                    text_type: str = "query") -> dict:
        request_id = str(uuid.uuid4())  # generated once before retry loop

        for attempt in range(self.config.retry_attempts):
            try:
                resp = await self.client.post("/embed", json={
                    "request_id": request_id,
                    "model": model,
                    "texts": texts,
                    "text_type": text_type,
                    "precision": "float16",
                })

                if resp.status_code == 200:
                    return resp.json()
                elif resp.status_code == 503:
                    log.warning("Worker is draining, needs new Slurm job")
                    break
                elif resp.status_code == 401:
                    raise RuntimeError("Auth token mismatch")
                elif resp.status_code == 400:
                    raise ValueError(f"Bad request: {resp.text}")
                else:
                    log.warning(f"Embed attempt {attempt+1}: HTTP {resp.status_code}")
                    if attempt < self.config.retry_attempts - 1:
                        await asyncio.sleep(self.config.retry_delay * (attempt + 1))

            except (httpx.ConnectError, httpx.ReadTimeout) as e:
                log.warning(f"Embed attempt {attempt+1} failed: {e}")
                if attempt < self.config.retry_attempts - 1:
                    await asyncio.sleep(self.config.retry_delay * (attempt + 1))

        # All retries exhausted → poll /vscratch via SSH
        return await self._poll_vscratch_result(request_id, expect_binary=True)

    async def rerank(self, model: str, query: str,
                     doc_ids: list[str], top_k: int = 10) -> dict:
        request_id = str(uuid.uuid4())

        for attempt in range(self.config.retry_attempts):
            try:
                resp = await self.client.post("/rerank", json={
                    "request_id": request_id,
                    "model": model,
                    "query": query,
                    "doc_ids": doc_ids,
                    "top_k": top_k,
                })

                if resp.status_code == 200:
                    return resp.json()
                elif resp.status_code in (401, 400):
                    raise RuntimeError(f"Rerank error: {resp.status_code} {resp.text}")
                elif resp.status_code == 503:
                    log.warning("Worker draining")
                    break
                else:
                    log.warning(f"Rerank attempt {attempt+1}: HTTP {resp.status_code}")
                    if attempt < self.config.retry_attempts - 1:
                        await asyncio.sleep(self.config.retry_delay * (attempt + 1))

            except (httpx.ConnectError, httpx.ReadTimeout) as e:
                log.warning(f"Rerank attempt {attempt+1} failed: {e}")
                if attempt < self.config.retry_attempts - 1:
                    await asyncio.sleep(self.config.retry_delay * (attempt + 1))

        return await self._poll_vscratch_result(request_id, expect_binary=False)

    async def _poll_vscratch_result(self, request_id: str,
                                     expect_binary: bool = False) -> dict:
        """Poll /vscratch via SSH (no SSHFS). For embed, also fetches .f16bin."""
        if not self.config.ssh_user or not self.config.vscratch_remote:
            raise RuntimeError(
                f"REST failed and SSH fallback not configured. "
                f"Request {request_id} may have partial results on /vscratch."
            )

        remote_meta = f"{self.config.vscratch_remote}/results/{request_id}.json"
        remote_bin = f"{self.config.vscratch_remote}/results/{request_id}.f16bin"
        ssh_target = f"{self.config.ssh_user}@{self.config.ssh_host}"
        deadline = asyncio.get_event_loop().time() + self.config.poll_timeout

        log.info(f"Polling /vscratch for {request_id} (timeout {self.config.poll_timeout}s)")

        while asyncio.get_event_loop().time() < deadline:
            try:
                proc = await asyncio.create_subprocess_exec(
                    "ssh", ssh_target, f"cat {remote_meta} 2>/dev/null",
                    stdout=asyncio.subprocess.PIPE,
                    stderr=asyncio.subprocess.PIPE,
                )
                stdout, _ = await asyncio.wait_for(proc.communicate(), timeout=30)

                if proc.returncode == 0 and stdout.strip():
                    meta = json.loads(stdout)

                    if expect_binary:
                        # Guardrail: do not pull arbitrarily large blobs via SSH cat.
                        size_proc = await asyncio.create_subprocess_exec(
                            "ssh", ssh_target, f"stat -c%s {remote_bin} 2>/dev/null",
                            stdout=asyncio.subprocess.PIPE,
                            stderr=asyncio.subprocess.PIPE,
                        )
                        sz_out, _ = await asyncio.wait_for(size_proc.communicate(), timeout=30)
                        if size_proc.returncode != 0 or not sz_out.strip():
                            await asyncio.sleep(self.config.poll_interval)
                            continue
                        remote_size = int(sz_out.strip())
                        if remote_size > self.config.max_inline_binary_bytes:
                            raise RuntimeError(
                                f"Remote embedding blob too large for inline fallback: "
                                f"{remote_size} bytes > {self.config.max_inline_binary_bytes}."
                            )

                        proc2 = await asyncio.create_subprocess_exec(
                            "ssh", ssh_target, f"cat {remote_bin} 2>/dev/null",
                            stdout=asyncio.subprocess.PIPE,
                            stderr=asyncio.subprocess.PIPE,
                        )
                        binout, _ = await asyncio.wait_for(proc2.communicate(), timeout=60)
                        if proc2.returncode == 0 and binout:
                            meta["embeddings_b64"] = base64.b64encode(binout).decode()
                        else:
                            await asyncio.sleep(self.config.poll_interval)
                            continue

                    return meta

            except Exception as e:
                log.debug(f"Poll attempt failed: {e}")

            await asyncio.sleep(self.config.poll_interval)

        raise RuntimeError(f"Request {request_id} not found after {self.config.poll_timeout}s")
```

---

## CONNECTION MANAGEMENT

### autossh tunnel script

```bash
#!/bin/bash
# scripts/connect-hpc.sh — autossh with auto-reconnect + node range expansion

set -e

CCR_USER="${CCR_USER:?Set CCR_USER env var}"
CCR_HOST="vortex.ccr.buffalo.edu"

JOB_INFO=$(ssh ${CCR_USER}@${CCR_HOST} \
    "squeue -u ${CCR_USER} --name=ir-eval-gpu-worker -h -o '%i %N'" 2>/dev/null | head -1)

if [ -z "$JOB_INFO" ]; then
    echo "ERROR: No ir-eval-gpu-worker job running."
    echo "Submit: ssh ${CCR_USER}@${CCR_HOST} 'sbatch /vscratch/.../slurm/gpu-worker.sh'"
    exit 1
fi

JOB=$(echo "$JOB_INFO" | awk '{print $1}')
RAW_NODES=$(echo "$JOB_INFO" | awk '{print $2}')

# Expand compressed node ranges (e.g. cpn-h21-[32-33] → cpn-h21-32)
NODE=$(ssh ${CCR_USER}@${CCR_HOST} \
    "scontrol show hostnames ${RAW_NODES}" 2>/dev/null | head -1)

if [ -z "$NODE" ]; then
    echo "ERROR: Could not resolve node from '${RAW_NODES}'"
    exit 1
fi

echo "Worker: node=${NODE}, job=${JOB}"
echo "Starting autossh tunnel: localhost:9000 → ${NODE}:9000"

export AUTOSSH_GATETIME=0
autossh -M 0 -N \
    -o "ServerAliveInterval=15" \
    -o "ServerAliveCountMax=3" \
    -o "ExitOnForwardFailure=yes" \
    -L 9000:${NODE}:9000 \
    ${CCR_USER}@${CCR_HOST}
```

### Backend connection monitor

```python
# backend/app/hpc/connection.py

import asyncio, logging
from app.hpc.client import HPCClient

log = logging.getLogger(__name__)

class HPCConnectionMonitor:
    """Polls /health, tracks worker state, warns UI when down."""

    def __init__(self, hpc_client: HPCClient, check_interval: float = 30):
        self.client = hpc_client
        self.interval = check_interval
        self.status = "unknown"
        self.last_health: dict | None = None
        self.time_remaining: int | None = None

    async def start(self):
        while True:
            try:
                health = await self.client.health_check()
                if health:
                    self.status = "ok"
                    self.last_health = health
                    self.time_remaining = health.get("time_remaining_seconds")

                    if self.time_remaining and self.time_remaining < 600:
                        log.warning(
                            f"GPU worker has {self.time_remaining}s remaining.")

                    if health.get("draining"):
                        self.status = "degraded"
                        log.warning("GPU worker is draining")
                else:
                    self.status = "disconnected"
                    log.warning("GPU worker unreachable")
            except Exception as e:
                self.status = "disconnected"
                log.error(f"Health check failed: {e}")

            await asyncio.sleep(self.interval)
```

---

## DENSE RETRIEVAL: WHERE IT RUNS

Mac cannot host FAISS for 8.8M × 4096 dims in 32GB.

| Scenario | Where | Method |
|----------|-------|--------|
| Full corpus dense search (recommended) | CCR | FAISS GPU w/ IVF-PQ or Qdrant near /vscratch |
| Full corpus dense search (optional) | Qdrant on Mac (Docker) | Only if host memory/disk and ingest throughput are validated |
| Micro dataset (tests) | Mac in-process | FAISS flat, 100 docs |
| Pre-computed embeddings | /vscratch | Binary shards → loaded into Qdrant |

For Mac-hosted full-corpus Qdrant, require an explicit artifact transfer/versioning step (checksums + model/corpus version tags) before serving queries.

Qdrant collection config:

```python
from qdrant_client.models import (
    VectorParams, Distance, HnswConfigDiff,
    ScalarQuantizationConfig, ScalarType,
    OptimizersConfigDiff,
)

client.create_collection(
    collection_name="msmarco-qwen3",
    vectors_config=VectorParams(
        size=4096,
        distance=Distance.COSINE,
        on_disk=True,
        hnsw_config=HnswConfigDiff(
            m=16, ef_construct=128,
            on_disk=True,
        ),
        quantization_config=ScalarQuantizationConfig(
            type=ScalarType.INT8,
            quantile=0.99,
            always_ram=False,      # default: keep quantized vectors off-RAM for 4096d at 8.8M scale; enable only for smaller collections
        ),
    ),
    optimizers_config=OptimizersConfigDiff(
        memmap_threshold=20000,
    ),
)
```

Docker memory cap:
```yaml
qdrant:
  image: qdrant/qdrant:<PINNED_VERSION>
  ports: ["6333:6333"]
  volumes: ["qdrant-data:/qdrant/storage"]
  # NOTE: docker-compose (non-Swarm) ignores deploy.resources.limits.
  # Use mem_limit (Compose v2) and ensure Docker Desktop has enough memory allocated.
  mem_limit: 12g
```

---

## APPTAINER CONTAINER

```
Bootstrap: docker
From: nvcr.io/nvidia/pytorch:24.07-py3

%labels
    Author IR-Eval-Lab
    Version 5

%post
    pip install --no-cache-dir \
        sentence-transformers>=3.0 \
        transformers>=4.44 \
        accelerate>=0.33 \
        fastapi>=0.111 \
        uvicorn[standard]>=0.30 \
        colbert-ai>=0.2.19 \
        pydantic>=2.0 \
        numpy>=1.26 \
        safetensors \
        einops \
        flash-attn==2.6.3 --no-build-isolation

%environment
    export TOKENIZERS_PARALLELISM=true

%runscript
    exec python -m gpu_worker.server "$@"
```

---

## PHASE PLAN

### Phase 1a: End-to-End Eval Loop (ship first)

**Local (Mac):**
- Docker: Elasticsearch (BM25) + Qdrant (dense, disk-backed) + Redis + Postgres
- In-process: rank-bm25, all-MiniLM-L6-v2, FlashRank
- Backend: FastAPI + Celery + HPC client
- Frontend: React eval UI

**CCR:**
- GPU worker: `/embed` + `/rerank` + `/embed/corpus`
- Models: Qwen3-Embedding-8B + BGE-reranker-v2-m3
- Docstore (SQLite)

**Retrieval:** Single-index + RRF hybrid

**Evaluation:** nDCG@{1,5,10,100}, MRR@10, Recall@{10,100,1000}, Precision@{1,5,10}, MAP, latency p50/p95/p99

**Tests:** ~275 (unit, interface, integration, e2e, performance)
- Add embedding quality regression set (5-20 fixed query/doc checks) to catch adapter/pooling/prompt regressions.

### Phase 1b: Exotic Paradigms

- ColBERTv2 (late interaction)
- SPLADE-v3 (learned sparse)

### Phase 2: More Models + Backends

Additional embedders, rerankers, vector DBs, retrieval strategies.

### Phase 3: Polish

BEIR, judgment UI, RAG pipeline, pipeline builder UI, LaTeX export.

---

## PROJECT STRUCTURE

```
ir-eval-lab/
├── shared/
│   └── model_registry.py
├── backend/
│   └── app/
│       ├── main.py
│       ├── config.py
│       ├── models/
│       ├── api/
│       ├── indexing/
│       │   ├── base.py
│       │   ├── bm25_rank.py
│       │   ├── elasticsearch_index.py
│       │   └── qdrant_index.py
│       ├── embedding/
│       │   ├── base.py
│       │   ├── router.py
│       │   └── sentence_transformers.py
│       ├── reranking/
│       │   ├── base.py
│       │   ├── router.py
│       │   └── flashrank_reranker.py
│       ├── retrieval/
│       │   ├── single.py
│       │   └── rrf.py
│       ├── chunking/
│       │   ├── fixed.py
│       │   ├── sentence.py
│       │   ├── recursive.py
│       │   └── sliding_window.py
│       ├── evaluation/
│       │   ├── metrics.py
│       │   └── runner.py
│       ├── datasets/
│       │   └── loader.py
│       ├── hpc/
│       │   ├── client.py
│       │   ├── connection.py
│       │   └── batch_manager.py
│       └── tasks/
│           └── celery_tasks.py
├── gpu_worker/
│   ├── server.py
│   ├── docstore.py
│   ├── embed_corpus.py
│   ├── colbert_index.py          # Phase 1b
│   ├── splade_encode.py          # Phase 1b
│   └── model_manager.py
├── frontend/src/
├── slurm/
│   ├── gpu-worker.sh
│   ├── embed-corpus.sh
│   ├── colbert-index.sh          # Phase 1b
│   └── splade-encode.sh          # Phase 1b
├── containers/
│   └── ir-eval-worker.def
├── scripts/
│   ├── connect-hpc.sh
│   ├── setup-vscratch.sh
│   ├── download-msmarco.sh
│   └── download-models.sh
├── tests/
│   ├── conftest.py
│   ├── fixtures/
│   ├── unit/
│   ├── interface/
│   ├── integration/
│   ├── e2e/
│   └── performance/
├── docker-compose.yml
├── docker-compose.override.yml   # Phase 2+ profiles
├── requirements.txt
├── requirements-gpu.txt
└── pyproject.toml
```
