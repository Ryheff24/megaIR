"""Tests for IR evaluation metrics."""

import math

import pytest

from backend.app.evaluation.metrics import (
    compute_all_metrics,
    map_score,
    mrr_at_k,
    ndcg_at_k,
    precision_at_k,
    recall_at_k,
)


# ── Fixtures ──

@pytest.fixture
def perfect_qrels():
    """Qrels where all docs are relevant."""
    return {"q1": {"d1": 2, "d2": 1}}


@pytest.fixture
def perfect_results():
    """Results in perfect ranking order."""
    return {
        "q1": [
            {"doc_id": "d1", "score": 0.9, "rank": 1},
            {"doc_id": "d2", "score": 0.8, "rank": 2},
        ]
    }


@pytest.fixture
def reversed_results():
    """Results in worst ranking order."""
    return {
        "q1": [
            {"doc_id": "d2", "score": 0.9, "rank": 1},
            {"doc_id": "d1", "score": 0.8, "rank": 2},
        ]
    }


# ── nDCG tests ──


@pytest.mark.unit
def test_ndcg_perfect_ranking(perfect_qrels, perfect_results):
    score = ndcg_at_k(perfect_qrels, perfect_results, k=2)
    assert score == pytest.approx(1.0, abs=1e-6)


@pytest.mark.unit
def test_ndcg_reversed_ranking(perfect_qrels, reversed_results):
    score = ndcg_at_k(perfect_qrels, reversed_results, k=2)
    # Reversed ranking should be < 1.0
    assert score < 1.0
    assert score > 0.0


@pytest.mark.unit
def test_ndcg_partial():
    qrels = {"q1": {"d1": 2, "d2": 1, "d3": 1}}
    results = {
        "q1": [
            {"doc_id": "d1", "score": 0.9, "rank": 1},
            {"doc_id": "d4", "score": 0.8, "rank": 2},  # not relevant
        ]
    }
    score = ndcg_at_k(qrels, results, k=2)
    assert 0.0 < score < 1.0


# ── MRR tests ──


@pytest.mark.unit
def test_mrr_first_hit():
    qrels = {"q1": {"d1": 1}}
    results = {
        "q1": [
            {"doc_id": "d1", "score": 0.9, "rank": 1},
            {"doc_id": "d2", "score": 0.8, "rank": 2},
        ]
    }
    score = mrr_at_k(qrels, results, k=10)
    assert score == pytest.approx(1.0)


@pytest.mark.unit
def test_mrr_second_hit():
    qrels = {"q1": {"d2": 1}}
    results = {
        "q1": [
            {"doc_id": "d1", "score": 0.9, "rank": 1},
            {"doc_id": "d2", "score": 0.8, "rank": 2},
        ]
    }
    score = mrr_at_k(qrels, results, k=10)
    assert score == pytest.approx(0.5)


# ── Recall tests ──


@pytest.mark.unit
def test_recall_at_k():
    qrels = {"q1": {"d1": 1, "d2": 1, "d3": 1}}
    results = {
        "q1": [
            {"doc_id": "d1", "score": 0.9, "rank": 1},
            {"doc_id": "d2", "score": 0.8, "rank": 2},
        ]
    }
    score = recall_at_k(qrels, results, k=2)
    assert score == pytest.approx(2 / 3, abs=1e-6)


# ── Precision tests ──


@pytest.mark.unit
def test_precision_at_k():
    qrels = {"q1": {"d1": 1}}
    results = {
        "q1": [
            {"doc_id": "d1", "score": 0.9, "rank": 1},
            {"doc_id": "d2", "score": 0.8, "rank": 2},
        ]
    }
    score = precision_at_k(qrels, results, k=2)
    assert score == pytest.approx(0.5)


# ── MAP tests ──


@pytest.mark.unit
def test_map_score():
    qrels = {"q1": {"d1": 1, "d3": 1}}
    results = {
        "q1": [
            {"doc_id": "d1", "score": 0.9, "rank": 1},
            {"doc_id": "d2", "score": 0.8, "rank": 2},
            {"doc_id": "d3", "score": 0.7, "rank": 3},
        ]
    }
    # AP = (1/1 + 2/3) / 2 = 0.8333...
    score = map_score(qrels, results)
    assert score == pytest.approx(5 / 6, abs=1e-6)


# ── compute_all_metrics tests ──


@pytest.mark.unit
def test_compute_all_metrics(sample_qrels, sample_run):
    metrics = compute_all_metrics(sample_qrels, sample_run, ks=[1, 5, 10])
    assert "ndcg@10" in metrics
    assert "mrr@10" in metrics
    assert "recall@10" in metrics
    assert "precision@10" in metrics
    assert "map" in metrics
    # All values should be between 0 and 1
    for name, value in metrics.items():
        assert 0.0 <= value <= 1.0, f"{name} = {value} out of range"


# ── Edge cases ──


@pytest.mark.unit
def test_empty_results():
    qrels = {"q1": {"d1": 1}}
    results = {}
    assert ndcg_at_k(qrels, results, k=10) == 0.0
    assert mrr_at_k(qrels, results, k=10) == 0.0
    assert recall_at_k(qrels, results, k=10) == 0.0
    assert precision_at_k(qrels, results, k=10) == 0.0
    assert map_score(qrels, results) == 0.0


@pytest.mark.unit
def test_no_relevant_docs():
    qrels = {"q1": {"d1": 0, "d2": 0}}  # all non-relevant
    results = {
        "q1": [
            {"doc_id": "d1", "score": 0.9, "rank": 1},
            {"doc_id": "d2", "score": 0.8, "rank": 2},
        ]
    }
    assert precision_at_k(qrels, results, k=2) == 0.0
    assert mrr_at_k(qrels, results, k=2) == 0.0
