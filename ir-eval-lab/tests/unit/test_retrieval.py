"""Tests for retrieval (RRF)."""

import pytest

from backend.app.retrieval.rrf import rrf_score


@pytest.mark.unit
def test_rrf_two_lists():
    """Test RRF fusion of two ranked lists."""
    list1 = [
        {"doc_id": "d1", "score": 0.9, "rank": 1},
        {"doc_id": "d2", "score": 0.8, "rank": 2},
        {"doc_id": "d3", "score": 0.7, "rank": 3},
    ]
    list2 = [
        {"doc_id": "d2", "score": 0.95, "rank": 1},
        {"doc_id": "d3", "score": 0.85, "rank": 2},
        {"doc_id": "d4", "score": 0.75, "rank": 3},
    ]

    fused = rrf_score([list1, list2], k=60)

    # d2 appears in both lists at high positions -> should rank high
    doc_ids = [r["doc_id"] for r in fused]
    assert "d2" in doc_ids
    assert "d3" in doc_ids

    # d2 should be top since it appears in both at rank 1 and 2
    assert fused[0]["doc_id"] == "d2"

    # All results should have rank
    for r in fused:
        assert "rank" in r
        assert "score" in r


@pytest.mark.unit
def test_rrf_single_list():
    """Test RRF with only one list."""
    list1 = [
        {"doc_id": "d1", "score": 0.9, "rank": 1},
        {"doc_id": "d2", "score": 0.8, "rank": 2},
    ]

    fused = rrf_score([list1], k=60)
    assert len(fused) == 2
    assert fused[0]["doc_id"] == "d1"
    assert fused[1]["doc_id"] == "d2"


@pytest.mark.unit
def test_rrf_empty():
    """Test RRF with empty input."""
    fused = rrf_score([], k=60)
    assert fused == []

    fused = rrf_score([[]], k=60)
    assert fused == []
