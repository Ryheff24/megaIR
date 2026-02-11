#!/bin/bash
# scripts/download-models.sh — Pre-download HuggingFace model weights to /vscratch
#
# Usage:
#   bash scripts/download-models.sh [group]
#
# Downloads all HPC-tier models from the MODEL_REGISTRY so they're cached
# before the GPU worker starts, avoiding download delays during jobs.

set -euo pipefail

GROUP="${1:-${SLURM_JOB_ACCOUNT:?Set SLURM_JOB_ACCOUNT or pass group as \$1}}"
BASE="/vscratch/${GROUP}/ir-eval-lab"
export HF_HOME="${BASE}/models/huggingface"
export TRANSFORMERS_CACHE="${HF_HOME}"

mkdir -p "${HF_HOME}"

echo "=== Downloading HuggingFace Models ==="
echo "Cache directory: ${HF_HOME}"
echo ""

# HPC embedding models
MODELS=(
    "Alibaba-NLP/qwen3-embedding-8b"
    "intfloat/e5-mistral-7b-instruct"
    "nvidia/NV-Embed-v2"
    "BAAI/bge-m3"
    "BAAI/bge-large-en-v1.5"
)

# HPC reranker models
MODELS+=(
    "BAAI/bge-reranker-v2-m3"
    "BAAI/bge-reranker-large"
)

# ColBERT + SPLADE
MODELS+=(
    "colbert-ir/colbertv2.0"
    "naver/splade-v3"
)

for MODEL in "${MODELS[@]}"; do
    echo "──────────────────────────────────────"
    echo "Downloading: ${MODEL}"
    echo "──────────────────────────────────────"
    python -c "
from huggingface_hub import snapshot_download
snapshot_download('${MODEL}', cache_dir='${HF_HOME}')
print('  Done: ${MODEL}')
" || echo "  WARNING: Failed to download ${MODEL}"
    echo ""
done

echo "=== Model Download Complete ==="
echo "Cache size: $(du -sh "${HF_HOME}" | cut -f1)"
echo ""
echo "Models cached in: ${HF_HOME}"
