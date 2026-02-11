"""Offline corpus embedding CLI.

Usage (via Slurm):
    python -m gpu_worker.embed_corpus \
        --model "Alibaba-NLP/qwen3-embedding-8b" \
        --corpus /vscratch/.../data/msmarco/collection.tsv \
        --output /vscratch/.../embeddings/Alibaba-NLP--qwen3-embedding-8b/ \
        --batch-size 256 \
        --checkpoint-every 10000 \
        --precision float16 \
        --num-gpus 2

Produces:
    <output>/shard-NNNNN.f16bin   (10K docs × dim × 2 bytes)
    <output>/shard-NNNNN.ids      (one doc_id per line, same order)
    <output>/meta.json            (progress metadata, updated every checkpoint)
"""

from __future__ import annotations

import argparse
import json
import os
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import torch

from shared.model_registry import MODEL_REGISTRY, get_model

# ── Constants ──────────────────────────────────────────────

DOCS_PER_SHARD = 10_000
DEFAULT_DOCS_PER_HOUR = 1_965_000  # calibrated throughput for ETA

# ── Helpers ────────────────────────────────────────────────


def _count_lines(path: str) -> int:
    """Count lines in a file efficiently."""
    count = 0
    with open(path, "rb") as f:
        for _ in f:
            count += 1
    return count


def _fsync_dir(path: Path) -> None:
    """Best-effort directory fsync."""
    try:
        fd = os.open(str(path), os.O_RDONLY)
        try:
            os.fsync(fd)
        finally:
            os.close(fd)
    except OSError:
        pass


def _write_meta(output_dir: Path, meta: dict) -> None:
    """Atomic meta.json write with fsync."""
    meta_path = output_dir / "meta.json"
    tmp_path = output_dir / "meta.json.tmp"
    with open(tmp_path, "w") as f:
        json.dump(meta, f, indent=2)
        f.flush()
        os.fsync(f.fileno())
    tmp_path.rename(meta_path)
    _fsync_dir(output_dir)


def _write_shard(
    output_dir: Path,
    shard_idx: int,
    vectors: np.ndarray,
    doc_ids: list[str],
) -> None:
    """Write a binary shard + doc_id sidecar file."""
    shard_name = f"shard-{shard_idx:05d}"
    bin_path = output_dir / f"{shard_name}.f16bin"
    ids_path = output_dir / f"{shard_name}.ids"

    # Write binary vectors
    fp16 = vectors.astype(np.float16)
    with open(bin_path, "wb") as f:
        fp16.tofile(f)
        f.flush()
        os.fsync(f.fileno())

    # Write doc_id sidecar
    with open(ids_path, "w") as f:
        f.write("\n".join(doc_ids) + "\n")
        f.flush()
        os.fsync(f.fileno())

    _fsync_dir(output_dir)


# ── Adapter for prefixes ──────────────────────────────────

_ADAPTERS: dict[str, dict] = {
    "Alibaba-NLP/qwen3-embedding-8b": {
        "prefix": "passage: ",
        "pooling": "mean",
        "max_length": 512,
    },
    "intfloat/e5-mistral-7b-instruct": {
        "prefix": "passage: ",
        "pooling": "last",
        "max_length": 4096,
    },
    "BAAI/bge-m3": {
        "prefix": "",
        "pooling": "cls",
        "max_length": 8192,
    },
    "BAAI/bge-large-en-v1.5": {
        "prefix": "",
        "pooling": "cls",
        "max_length": 512,
    },
    "nvidia/NV-Embed-v2": {
        "prefix": "",
        "pooling": "mean",
        "max_length": 4096,
    },
}


def _get_adapter(model_id: str) -> dict:
    return _ADAPTERS.get(model_id, {"prefix": "", "pooling": "mean", "max_length": 512})


# ── Main embedding logic ──────────────────────────────────


def embed_corpus(
    model_id: str,
    corpus_path: str,
    output_dir: str,
    batch_size: int = 256,
    checkpoint_every: int = 10_000,
    precision: str = "float16",
    num_gpus: int = 1,
) -> None:
    """Embed an entire corpus from a TSV file into sharded f16bin files."""
    spec = get_model(model_id)
    adapter = _get_adapter(model_id)
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)

    # ── Check for resume ──
    meta_path = output / "meta.json"
    resume_from = 0
    if meta_path.exists():
        with open(meta_path) as f:
            existing_meta = json.load(f)
        if existing_meta.get("status") == "completed":
            print(f"[embed_corpus] Already completed: {output_dir}")
            return
        resume_from = existing_meta.get("last_line_num", 0)
        print(f"[embed_corpus] Resuming from line {resume_from}")

    # ── Count total lines ──
    print(f"[embed_corpus] Counting lines in {corpus_path}...")
    total_docs = _count_lines(corpus_path)
    eta_hours = total_docs / DEFAULT_DOCS_PER_HOUR
    print(f"[embed_corpus] Total docs: {total_docs}, ETA: {eta_hours:.1f}h")

    # ── Load model ──
    print(f"[embed_corpus] Loading model: {model_id}")
    from transformers import AutoModel, AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(model_id, trust_remote_code=True)

    device_map = "auto" if num_gpus > 1 else ("cuda:0" if torch.cuda.is_available() else "cpu")
    model = AutoModel.from_pretrained(
        model_id,
        torch_dtype=torch.float16 if precision == "float16" else torch.float32,
        device_map=device_map,
        trust_remote_code=True,
    )
    model.eval()
    print(f"[embed_corpus] Model loaded on {device_map}")

    # ── Embedding loop ──
    dimension = spec.dimension
    prefix = adapter["prefix"]
    max_length = adapter["max_length"]
    pooling = adapter["pooling"]

    batch_texts: list[str] = []
    batch_ids: list[str] = []
    shard_vectors: list[np.ndarray] = []
    shard_ids: list[str] = []
    shard_idx = resume_from // DOCS_PER_SHARD
    docs_completed = resume_from
    line_num = 0

    t0 = time.time()

    with open(corpus_path, "r") as f:
        for raw_line in f:
            line_num += 1
            if line_num <= resume_from:
                continue

            parts = raw_line.rstrip("\n").split("\t", 1)
            if len(parts) != 2:
                continue
            doc_id, text = parts
            batch_ids.append(doc_id)
            batch_texts.append(f"{prefix}{text}" if prefix else text)

            if len(batch_texts) >= batch_size:
                vecs = _encode_batch(model, tokenizer, batch_texts, max_length, pooling, dimension)
                shard_vectors.append(vecs)
                shard_ids.extend(batch_ids)
                batch_texts.clear()
                batch_ids.clear()

                docs_completed += vecs.shape[0]

                # Flush shard when full
                if len(shard_ids) >= DOCS_PER_SHARD:
                    all_vecs = np.vstack(shard_vectors)
                    _write_shard(output, shard_idx, all_vecs[:DOCS_PER_SHARD], shard_ids[:DOCS_PER_SHARD])
                    # Carry over remainder
                    remainder_vecs = all_vecs[DOCS_PER_SHARD:]
                    remainder_ids = shard_ids[DOCS_PER_SHARD:]
                    shard_vectors = [remainder_vecs] if len(remainder_vecs) > 0 else []
                    shard_ids = list(remainder_ids)
                    shard_idx += 1

                # Checkpoint
                if docs_completed % checkpoint_every < batch_size:
                    elapsed = time.time() - t0
                    _write_meta(output, {
                        "model": model_id,
                        "dimension": dimension,
                        "dtype": precision,
                        "last_line_num": line_num,
                        "total_docs": total_docs,
                        "docs_completed": docs_completed,
                        "num_shards": shard_idx,
                        "has_doc_id_sidecars": True,
                        "status": "in_progress",
                        "elapsed_seconds": round(elapsed, 1),
                        "last_checkpoint": datetime.now(timezone.utc).isoformat(),
                    })
                    rate = docs_completed / elapsed if elapsed > 0 else 0
                    remaining = (total_docs - docs_completed) / rate if rate > 0 else 0
                    print(
                        f"[embed_corpus] {docs_completed}/{total_docs} "
                        f"({100 * docs_completed / total_docs:.1f}%) "
                        f"ETA: {remaining / 3600:.1f}h"
                    )

    # ── Flush remaining batch ──
    if batch_texts:
        vecs = _encode_batch(model, tokenizer, batch_texts, max_length, pooling, dimension)
        shard_vectors.append(vecs)
        shard_ids.extend(batch_ids)
        docs_completed += vecs.shape[0]

    # ── Flush remaining shard ──
    if shard_ids:
        all_vecs = np.vstack(shard_vectors)
        while len(shard_ids) > 0:
            chunk_vecs = all_vecs[:DOCS_PER_SHARD]
            chunk_ids = shard_ids[:DOCS_PER_SHARD]
            _write_shard(output, shard_idx, chunk_vecs, chunk_ids)
            all_vecs = all_vecs[DOCS_PER_SHARD:]
            shard_ids = shard_ids[DOCS_PER_SHARD:]
            shard_idx += 1

    # ── Final meta ──
    elapsed = time.time() - t0
    _write_meta(output, {
        "model": model_id,
        "dimension": dimension,
        "dtype": precision,
        "last_line_num": line_num,
        "total_docs": total_docs,
        "docs_completed": docs_completed,
        "num_shards": shard_idx,
        "has_doc_id_sidecars": True,
        "status": "completed",
        "elapsed_seconds": round(elapsed, 1),
        "last_checkpoint": datetime.now(timezone.utc).isoformat(),
    })
    print(f"[embed_corpus] Done: {docs_completed} docs, {shard_idx} shards, {elapsed:.0f}s")


@torch.no_grad()
def _encode_batch(
    model: torch.nn.Module,
    tokenizer,
    texts: list[str],
    max_length: int,
    pooling: str,
    dimension: int | None,
) -> np.ndarray:
    """Encode a batch of texts into float16 numpy vectors."""
    encoded = tokenizer(
        texts,
        padding=True,
        truncation=True,
        max_length=max_length,
        return_tensors="pt",
    )
    # Move to same device as model
    device = next(model.parameters()).device
    encoded = {k: v.to(device) for k, v in encoded.items()}

    outputs = model(**encoded)
    hidden = outputs.last_hidden_state  # (batch, seq_len, dim)

    if pooling == "cls":
        embeddings = hidden[:, 0, :]
    elif pooling == "last":
        # Use the last non-padding token
        attention_mask = encoded["attention_mask"]
        seq_lengths = attention_mask.sum(dim=1) - 1
        embeddings = hidden[torch.arange(hidden.size(0)), seq_lengths]
    else:
        # mean pooling
        attention_mask = encoded["attention_mask"].unsqueeze(-1)
        embeddings = (hidden * attention_mask).sum(dim=1) / attention_mask.sum(dim=1).clamp(min=1)

    # Normalize
    embeddings = torch.nn.functional.normalize(embeddings, p=2, dim=1)

    return embeddings.cpu().to(torch.float16).numpy()


# ── CLI ────────────────────────────────────────────────────


def main() -> None:
    parser = argparse.ArgumentParser(description="Embed a corpus into sharded f16bin files.")
    parser.add_argument("--model", required=True, help="HuggingFace model ID")
    parser.add_argument("--corpus", required=True, help="Path to corpus TSV (doc_id\\ttext)")
    parser.add_argument("--output", required=True, help="Output directory for shards")
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--checkpoint-every", type=int, default=10_000)
    parser.add_argument("--precision", default="float16", choices=["float16", "float32"])
    parser.add_argument("--num-gpus", type=int, default=1)
    args = parser.parse_args()

    embed_corpus(
        model_id=args.model,
        corpus_path=args.corpus,
        output_dir=args.output,
        batch_size=args.batch_size,
        checkpoint_every=args.checkpoint_every,
        precision=args.precision,
        num_gpus=args.num_gpus,
    )


if __name__ == "__main__":
    main()
