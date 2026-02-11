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
        notes="80MB, baseline, runs on CPU/MPS",
    ),

    # ── Embeddings: HPC ──
    "Alibaba-NLP/qwen3-embedding-8b": ModelSpec(
        hf_id="Alibaba-NLP/qwen3-embedding-8b",
        model_type=ModelType.EMBEDDING, location=RunLocation.HPC,
        dimension=4096, dtype="float16", gpu_memory_gb=16.0,
        num_gpus=2,
        notes="MTEB SOTA, requires device_map=auto",
    ),
    "intfloat/e5-mistral-7b-instruct": ModelSpec(
        hf_id="intfloat/e5-mistral-7b-instruct",
        model_type=ModelType.EMBEDDING, location=RunLocation.HPC,
        dimension=4096, dtype="float16", gpu_memory_gb=14.0,
        num_gpus=2,
        notes="Mistral-based, strong on MTEB",
    ),
    "nvidia/NV-Embed-v2": ModelSpec(
        hf_id="nvidia/NV-Embed-v2",
        model_type=ModelType.EMBEDDING, location=RunLocation.HPC,
        dimension=4096, dtype="float16", gpu_memory_gb=14.0,
        num_gpus=2,
        notes="NVIDIA SOTA",
    ),
    "BAAI/bge-m3": ModelSpec(
        hf_id="BAAI/bge-m3",
        model_type=ModelType.EMBEDDING, location=RunLocation.HPC,
        dimension=1024, dtype="float16", gpu_memory_gb=2.0,
        num_gpus=1,
        notes="Multilingual 100+ langs, also does sparse",
    ),
    "BAAI/bge-large-en-v1.5": ModelSpec(
        hf_id="BAAI/bge-large-en-v1.5",
        model_type=ModelType.EMBEDDING, location=RunLocation.HPC,
        dimension=1024, dtype="float16", gpu_memory_gb=1.3,
        num_gpus=1,
        notes="Strong English-only",
    ),

    # ── Rerankers: Local ──
    "flashrank": ModelSpec(
        hf_id="flashrank",
        model_type=ModelType.RERANKER, location=RunLocation.LOCAL,
        dimension=None, dtype="float32", gpu_memory_gb=0.0,
        num_gpus=0,
        notes="Ultra-fast CPU reranker",
    ),
    "cross-encoder/ms-marco-MiniLM-L-6-v2": ModelSpec(
        hf_id="cross-encoder/ms-marco-MiniLM-L-6-v2",
        model_type=ModelType.RERANKER, location=RunLocation.LOCAL,
        dimension=None, dtype="float32", gpu_memory_gb=0.08,
        num_gpus=0,
        notes="Small cross-encoder, runs on MPS",
    ),

    # ── Rerankers: HPC ──
    "BAAI/bge-reranker-v2-m3": ModelSpec(
        hf_id="BAAI/bge-reranker-v2-m3",
        model_type=ModelType.RERANKER, location=RunLocation.HPC,
        dimension=None, dtype="float16", gpu_memory_gb=1.5,
        num_gpus=1,
        notes="Best open-source reranker, multilingual",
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
        notes="Late interaction, per-token embeddings",
    ),

    # ── SPLADE ──
    "naver/splade-v3": ModelSpec(
        hf_id="naver/splade-v3",
        model_type=ModelType.SPLADE, location=RunLocation.HPC,
        dimension=None, dtype="float16", gpu_memory_gb=0.44,
        num_gpus=1,
        notes="Learned sparse expansion",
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
