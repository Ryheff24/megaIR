"""GPU Worker FastAPI server — runs on CCR H100 nodes via Apptainer."""

import asyncio
import base64
import json
import logging
import os
import signal
import threading
import time
import uuid
from contextlib import asynccontextmanager
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import uvicorn
from fastapi import Depends, FastAPI, Header, HTTPException
from pydantic import BaseModel, Field

from gpu_worker.docstore import DocStore
from gpu_worker.model_manager import ModelManager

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
MAX_INLINE_EMBED_BYTES = int(
    os.environ.get("IR_EVAL_MAX_INLINE_EMBED_BYTES", str(8 * 1024 * 1024))
)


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
                log.warning(
                    f"[SHUTDOWN] Timeout. {shutdown.active_requests} requests still active."
                )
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
                capture_output=True,
                text=True,
                timeout=5,
            )
            if result.returncode == 0 and result.stdout.strip():
                t = result.stdout.strip()
                days = 0
                if "-" in t:  # DD-HH:MM:SS
                    d, t = t.split("-", 1)
                    days = int(d)
                parts = t.split(":")
                if len(parts) == 3:  # HH:MM:SS
                    h, m, s = map(int, parts)
                elif len(parts) == 2:  # MM:SS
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


def persist_embeddings(vscratch: Path, request_id: str, embeddings: np.ndarray) -> str:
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
    pooling: str = "mean"  # "mean" | "cls"
    max_length: int = 512


EMBEDDING_ADAPTERS: dict[str, EmbeddingAdapter] = {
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
    import torch

    if strategy == "cls":
        return token_embeddings[:, 0]
    # default mean pooling
    return (token_embeddings * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1e-9)


def _encode_hf(entry, texts, adapter: EmbeddingAdapter, precision: str = "float16"):
    """Encode with HF transformers for sharded (device_map='auto') models."""
    import torch

    tokenizer = entry["tokenizer"]
    model = entry["model"]

    encoded = tokenizer(
        texts,
        padding=True,
        truncation=True,
        max_length=adapter.max_length,
        return_tensors="pt",
    )

    # For device_map="auto", find the device of the first real parameter.
    first_device = next(model.parameters()).device
    encoded = {k: v.to(first_device) for k, v in encoded.items()}

    with torch.no_grad():
        outputs = model(**encoded)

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

manager: ModelManager | None = None
docstore: DocStore | None = None
_background_jobs: dict[str, asyncio.Task] = {}
_output_dir_claims: dict[str, str] = {}  # output_dir -> request_id (active only)
_admission_lock = asyncio.Lock()


@asynccontextmanager
async def lifespan(app: FastAPI):
    global manager, docstore
    vscratch = os.environ.get("IR_EVAL_HOME", "/vscratch")
    scratch = os.environ.get("IR_EVAL_SCRATCH", "/tmp")

    manager = ModelManager(vscratch, scratch)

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
        from shared.model_registry import ModelType, get_model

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
            raise HTTPException(
                400,
                f"Batch too large: {total_tokens} tokens (limit {limit}). "
                f"Split into smaller batches.",
            )

        # ── Encode ──
        t0 = time.time()

        if entry["type"] == "embedding_st":
            embeddings = entry["model"].encode(
                prepared_texts,
                batch_size=len(prepared_texts),
                normalize_embeddings=True,
                show_progress_bar=False,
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
                f"Reduce batch size or fetch from vscratch_bin.",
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
    """ETA heuristic. Default 1,965,000 docs/hour ≈ 8.84M docs in ~4.5h."""
    if not total_docs:
        return None
    docs_per_hour = float(os.environ.get("IR_EVAL_EMBED_DOCS_PER_HOUR", "1965000"))
    return round(total_docs / max(docs_per_hour, 1.0), 1)


@app.post("/embed/corpus", dependencies=[Depends(verify_token)])
async def embed_corpus(req: EmbedCorpusRequest):
    """Kick off (or resume) a full-corpus embedding job."""
    if shutdown.draining:
        raise HTTPException(503, "Worker is draining")

    req_id = parse_request_id_or_400(req.request_id)
    from shared.model_registry import ModelType, get_model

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
            _safe_write_meta(
                output_dir,
                meta_path,
                req,
                total_docs=corpus_total,
                status="failed",
                error=str(exc),
                dimension=spec.dimension,
            )

    # Start a new background job with admission control
    async with _admission_lock:
        owner = _output_dir_claims.get(str(output_dir))
        if owner and owner != req_id:
            raise HTTPException(
                409, f"output_dir {output_dir} is already in use by request_id={owner}"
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
    """Return the current meta.json for this request_id, plus task_state."""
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


def _safe_write_meta(
    output_dir: Path,
    meta_path: Path,
    req: EmbedCorpusRequest,
    total_docs: int | None,
    status: str,
    docs_completed: int = 0,
    num_shards: int = 0,
    error: str | None = None,
    dimension: int | None = None,
    last_line_num: int = -1,
):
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
        from shared.model_registry import ModelType, get_model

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
        _safe_write_meta(
            output_dir,
            meta_path,
            req,
            total_docs=total_docs,
            status="in_progress",
            docs_completed=docs_completed,
            num_shards=shard_idx,
            dimension=dimension,
            last_line_num=last_line_num,
        )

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
                        output_dir,
                        meta_path,
                        req,
                        total_docs=total_docs,
                        status="draining",
                        docs_completed=docs_completed,
                        num_shards=shard_idx,
                        dimension=dimension,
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
                        _safe_write_meta(
                            output_dir,
                            meta_path,
                            req,
                            total_docs=total_docs,
                            status="in_progress",
                            docs_completed=docs_completed,
                            num_shards=shard_idx,
                            dimension=dimension,
                            last_line_num=last_line_num,
                        )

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
        _safe_write_meta(
            output_dir,
            meta_path,
            req,
            total_docs=total_docs,
            status="completed",
            docs_completed=docs_completed,
            num_shards=shard_idx,
            dimension=dimension,
            last_line_num=last_line_num,
        )

    except Exception as e:
        _safe_write_meta(
            output_dir,
            meta_path,
            req,
            total_docs=total_docs,
            status="failed",
            docs_completed=docs_completed,
            num_shards=shard_idx,
            error=str(e),
            dimension=dimension,
            last_line_num=last_line_num,
        )
        raise


# ── POST /rerank ──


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

        from shared.model_registry import ModelType, get_model

        try:
            spec = get_model(req.model)
        except ValueError as e:
            raise HTTPException(400, str(e))
        if spec.model_type != ModelType.RERANKER:
            raise HTTPException(400, f"{req.model} is not a reranker")

        t0 = time.time()
        entry = manager.get_or_load(req.model, "reranker")

        # Read texts from docstore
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
            for i, (did, s) in enumerate(ranked[: req.top_k])
        ]

        result = {
            "request_id": req_id,
            "rankings": rankings,
            "num_missing": len(missing_ids),
            "time_ms": round(elapsed_ms, 1),
        }
        result["vscratch_path"] = str(vscratch / "results" / f"{req_id}.json")
        persist_result(vscratch, req_id, result)
        return result
    finally:
        await shutdown.exit_request()


# ── GET /models ──


@app.get("/models", dependencies=[Depends(verify_token)])
async def list_models():
    return {"loaded_models": manager.loaded_model_info() if manager else []}


# ── POST /unload ──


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


# ═══════════════════════════════════════════════════════════
# CLI entry point
# ═══════════════════════════════════════════════════════════

if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="IR Eval Lab GPU Worker")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=9000)
    parser.add_argument("--log-file", default=None)
    args = parser.parse_args()

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(name)s %(levelname)s %(message)s",
        filename=args.log_file,
    )

    uvicorn.run(app, host=args.host, port=args.port)
