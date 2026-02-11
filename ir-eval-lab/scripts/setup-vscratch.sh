#!/bin/bash
# scripts/setup-vscratch.sh — Create /vscratch directory structure for IR Eval Lab
#
# Usage:
#   export SLURM_JOB_ACCOUNT=mygroup   # or pass as $1
#   bash scripts/setup-vscratch.sh [group]

set -euo pipefail

GROUP="${1:-${SLURM_JOB_ACCOUNT:?Set SLURM_JOB_ACCOUNT or pass group as \$1}}"
BASE="/vscratch/${GROUP}/ir-eval-lab"

echo "Creating IR Eval Lab directory structure at: ${BASE}"

mkdir -p "${BASE}/data/msmarco"
mkdir -p "${BASE}/models/huggingface"
mkdir -p "${BASE}/models/torch"
mkdir -p "${BASE}/embeddings"
mkdir -p "${BASE}/indexes"
mkdir -p "${BASE}/results"
mkdir -p "${BASE}/containers"
mkdir -p "${BASE}/logs"

echo ""
echo "Directory structure created:"
find "${BASE}" -type d | sort | sed "s|${BASE}|  ${BASE}|"

echo ""
echo "Next steps:"
echo "  1. bash scripts/download-msmarco.sh ${GROUP}"
echo "  2. bash scripts/download-models.sh ${GROUP}"
echo "  3. Build docstore: python -c \"from gpu_worker.docstore import DocStore; DocStore.build_from_tsv('${BASE}/data/msmarco/collection.tsv', '${BASE}/data/msmarco/docstore.sqlite')\""
echo "  4. Build container: apptainer build ${BASE}/containers/ir-eval-worker.sif containers/ir-eval-worker.def"
echo ""
echo "Done."
