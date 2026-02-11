#!/bin/bash
# scripts/download-msmarco.sh — Download MS MARCO passage corpus
#
# Usage:
#   bash scripts/download-msmarco.sh [group]

set -euo pipefail

GROUP="${1:-${SLURM_JOB_ACCOUNT:?Set SLURM_JOB_ACCOUNT or pass group as \$1}}"
BASE="/vscratch/${GROUP}/ir-eval-lab"
DATA_DIR="${BASE}/data/msmarco"

mkdir -p "${DATA_DIR}"

COLLECTION_URL="https://msmarco.z22.web.core.windows.net/msmarcoranking/collection.tar.gz"
QUERIES_URL="https://msmarco.z22.web.core.windows.net/msmarcoranking/queries.tar.gz"
QRELS_URL="https://msmarco.z22.web.core.windows.net/msmarcoranking/qrels.dev.small.tsv"

echo "=== Downloading MS MARCO Passage Corpus ==="
echo "Destination: ${DATA_DIR}"
echo ""

# Download collection
if [ -f "${DATA_DIR}/collection.tsv" ]; then
    echo "collection.tsv already exists, skipping download."
else
    echo "Downloading collection.tar.gz..."
    wget -q --show-progress -O "${DATA_DIR}/collection.tar.gz" "${COLLECTION_URL}"
    echo "Extracting..."
    tar -xzf "${DATA_DIR}/collection.tar.gz" -C "${DATA_DIR}"
    rm -f "${DATA_DIR}/collection.tar.gz"
    echo "collection.tsv ready ($(wc -l < "${DATA_DIR}/collection.tsv") lines)"
fi

# Download queries
if [ -f "${DATA_DIR}/queries.dev.small.tsv" ]; then
    echo "queries already exist, skipping download."
else
    echo "Downloading queries.tar.gz..."
    wget -q --show-progress -O "${DATA_DIR}/queries.tar.gz" "${QUERIES_URL}"
    echo "Extracting..."
    tar -xzf "${DATA_DIR}/queries.tar.gz" -C "${DATA_DIR}"
    rm -f "${DATA_DIR}/queries.tar.gz"
    echo "Queries ready."
fi

# Download qrels
if [ -f "${DATA_DIR}/qrels.dev.small.tsv" ]; then
    echo "qrels.dev.small.tsv already exists, skipping download."
else
    echo "Downloading qrels.dev.small.tsv..."
    wget -q --show-progress -O "${DATA_DIR}/qrels.dev.small.tsv" "${QRELS_URL}"
    echo "qrels.dev.small.tsv ready."
fi

echo ""
echo "=== MS MARCO Download Complete ==="
echo "Files:"
ls -lh "${DATA_DIR}"/*.tsv 2>/dev/null || echo "(no TSV files found)"
echo ""
echo "Build docstore with:"
echo "  python -c \"from gpu_worker.docstore import DocStore; DocStore.build_from_tsv('${DATA_DIR}/collection.tsv', '${DATA_DIR}/docstore.sqlite')\""
