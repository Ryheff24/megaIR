"""Shared test fixtures for ir-eval-lab."""

import os
import sys
import tempfile
from pathlib import Path
from unittest.mock import MagicMock

import pytest

# Ensure project root is on sys.path for imports
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))


# ── Fixtures: Temp directories ──


@pytest.fixture
def tmp_dir(tmp_path):
    """Provides a temporary directory for test artifacts."""
    return tmp_path


@pytest.fixture
def vscratch_dir(tmp_path):
    """Simulates /vscratch layout for GPU worker tests."""
    base = tmp_path / "vscratch" / "test-group" / "ir-eval-lab"
    (base / "data" / "msmarco").mkdir(parents=True)
    (base / "results").mkdir(parents=True)
    (base / "embeddings").mkdir(parents=True)
    (base / "logs").mkdir(parents=True)
    return base


@pytest.fixture
def sample_corpus_tsv(vscratch_dir):
    """Creates a small TSV corpus for testing."""
    tsv_path = vscratch_dir / "data" / "msmarco" / "collection.tsv"
    lines = [
        "0\tThe quick brown fox jumps over the lazy dog.",
        "1\tMachine learning is a subset of artificial intelligence.",
        "2\tInformation retrieval systems help users find relevant documents.",
        "3\tNeural networks can learn complex representations.",
        "4\tThe BM25 algorithm is a popular ranking function.",
        "5\tVector databases store and search dense embeddings efficiently.",
        "6\tCross-encoder models provide accurate relevance scores.",
        "7\tHybrid retrieval combines sparse and dense methods.",
        "8\tEvaluation metrics include nDCG, MAP, and MRR.",
        "9\tThe MS MARCO dataset contains millions of passages.",
    ]
    tsv_path.write_text("\n".join(lines) + "\n")
    return str(tsv_path)


@pytest.fixture
def sample_qrels():
    """Sample relevance judgments for evaluation tests."""
    return {
        "q1": {"0": 2, "1": 1, "3": 0},
        "q2": {"2": 2, "4": 1, "5": 1},
        "q3": {"6": 2, "7": 1, "8": 0, "9": 1},
    }


@pytest.fixture
def sample_run():
    """Sample ranked results for evaluation tests."""
    return {
        "q1": [
            {"doc_id": "0", "score": 0.9, "rank": 1},
            {"doc_id": "1", "score": 0.8, "rank": 2},
            {"doc_id": "2", "score": 0.7, "rank": 3},
            {"doc_id": "3", "score": 0.6, "rank": 4},
        ],
        "q2": [
            {"doc_id": "4", "score": 0.95, "rank": 1},
            {"doc_id": "2", "score": 0.85, "rank": 2},
            {"doc_id": "5", "score": 0.75, "rank": 3},
        ],
        "q3": [
            {"doc_id": "7", "score": 0.92, "rank": 1},
            {"doc_id": "6", "score": 0.88, "rank": 2},
            {"doc_id": "9", "score": 0.78, "rank": 3},
            {"doc_id": "8", "score": 0.68, "rank": 4},
        ],
    }
