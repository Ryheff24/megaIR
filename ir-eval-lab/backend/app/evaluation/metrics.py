"""IR evaluation metrics — pure Python, no external deps for core math."""

from __future__ import annotations

import math
from collections import defaultdict


def _get_relevant_docs(qrels_query: dict[str, int], min_rel: int = 1) -> set[str]:
    """Get doc IDs with relevance >= min_rel."""
    return {doc_id for doc_id, rel in qrels_query.items() if rel >= min_rel}


def precision_at_k(
    qrels: dict[str, dict[str, int]],
    results: dict[str, list[dict]],
    k: int = 10,
) -> float:
    """Compute mean Precision@k across all queries."""
    if not qrels or not results:
        return 0.0

    scores = []
    for qid, rels in qrels.items():
        relevant = _get_relevant_docs(rels)
        result_list = results.get(qid, [])
        retrieved = [r["doc_id"] for r in result_list[:k]]
        if not retrieved:
            scores.append(0.0)
            continue
        hits = sum(1 for doc_id in retrieved if doc_id in relevant)
        scores.append(hits / k)

    return sum(scores) / len(scores) if scores else 0.0


def recall_at_k(
    qrels: dict[str, dict[str, int]],
    results: dict[str, list[dict]],
    k: int = 10,
) -> float:
    """Compute mean Recall@k across all queries."""
    if not qrels or not results:
        return 0.0

    scores = []
    for qid, rels in qrels.items():
        relevant = _get_relevant_docs(rels)
        if not relevant:
            continue
        result_list = results.get(qid, [])
        retrieved = {r["doc_id"] for r in result_list[:k]}
        hits = len(retrieved & relevant)
        scores.append(hits / len(relevant))

    return sum(scores) / len(scores) if scores else 0.0


def mrr_at_k(
    qrels: dict[str, dict[str, int]],
    results: dict[str, list[dict]],
    k: int = 10,
) -> float:
    """Compute Mean Reciprocal Rank @ k."""
    if not qrels or not results:
        return 0.0

    rr_scores = []
    for qid, rels in qrels.items():
        relevant = _get_relevant_docs(rels)
        result_list = results.get(qid, [])
        rr = 0.0
        for i, r in enumerate(result_list[:k]):
            if r["doc_id"] in relevant:
                rr = 1.0 / (i + 1)
                break
        rr_scores.append(rr)

    return sum(rr_scores) / len(rr_scores) if rr_scores else 0.0


def _dcg_at_k(relevances: list[float], k: int) -> float:
    """Compute DCG@k."""
    dcg = 0.0
    for i, rel in enumerate(relevances[:k]):
        dcg += (2**rel - 1) / math.log2(i + 2)  # i+2 because rank starts at 1
    return dcg


def ndcg_at_k(
    qrels: dict[str, dict[str, int]],
    results: dict[str, list[dict]],
    k: int = 10,
) -> float:
    """Compute mean nDCG@k across all queries."""
    if not qrels or not results:
        return 0.0

    scores = []
    for qid, rels in qrels.items():
        result_list = results.get(qid, [])

        # Get actual relevances in retrieval order
        actual_rels = [float(rels.get(r["doc_id"], 0)) for r in result_list[:k]]

        # Ideal: sort all relevance values descending
        ideal_rels = sorted(rels.values(), reverse=True)[:k]
        ideal_rels = [float(r) for r in ideal_rels]

        dcg = _dcg_at_k(actual_rels, k)
        idcg = _dcg_at_k(ideal_rels, k)

        if idcg == 0:
            scores.append(0.0)
        else:
            scores.append(dcg / idcg)

    return sum(scores) / len(scores) if scores else 0.0


def map_score(
    qrels: dict[str, dict[str, int]],
    results: dict[str, list[dict]],
) -> float:
    """Compute Mean Average Precision (MAP)."""
    if not qrels or not results:
        return 0.0

    ap_scores = []
    for qid, rels in qrels.items():
        relevant = _get_relevant_docs(rels)
        if not relevant:
            continue

        result_list = results.get(qid, [])
        hits = 0
        sum_precision = 0.0
        for i, r in enumerate(result_list):
            if r["doc_id"] in relevant:
                hits += 1
                sum_precision += hits / (i + 1)

        ap = sum_precision / len(relevant)
        ap_scores.append(ap)

    return sum(ap_scores) / len(ap_scores) if ap_scores else 0.0


def compute_all_metrics(
    qrels: dict[str, dict[str, int]],
    results: dict[str, list[dict]],
    ks: list[int] | None = None,
) -> dict[str, float]:
    """Compute all IR metrics at specified cutoffs.

    Returns a flat dict like {"ndcg@10": 0.85, "mrr@10": 0.9, ...}.
    """
    if ks is None:
        ks = [1, 5, 10, 100]

    metrics: dict[str, float] = {}

    for k in ks:
        metrics[f"ndcg@{k}"] = ndcg_at_k(qrels, results, k)
        metrics[f"mrr@{k}"] = mrr_at_k(qrels, results, k)
        metrics[f"recall@{k}"] = recall_at_k(qrels, results, k)
        metrics[f"precision@{k}"] = precision_at_k(qrels, results, k)

    metrics["map"] = map_score(qrels, results)

    return metrics
