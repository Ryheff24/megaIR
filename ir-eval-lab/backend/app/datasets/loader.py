"""Dataset loader for MS MARCO format TSV files."""

from __future__ import annotations

import os
from pathlib import Path


class DatasetLoader:
    """Load datasets in MS MARCO TSV format.

    Expected directory structure:
        base_dir/<dataset_name>/queries.tsv
        base_dir/<dataset_name>/collection.tsv
        base_dir/<dataset_name>/qrels.tsv
    """

    def __init__(self, base_dir: str = ".") -> None:
        self.base_dir = Path(base_dir)

    def load_queries(self, dataset_name: str | None = None, path: str | None = None) -> dict[str, str]:
        """Load queries from TSV. Format: <query_id>\\t<query_text>

        Args:
            dataset_name: Name of the dataset subdirectory.
            path: Direct path to the queries file (overrides dataset_name).

        Returns:
            Dict mapping query_id -> query_text.
        """
        if path:
            file_path = Path(path)
        else:
            file_path = self.base_dir / dataset_name / "queries.tsv"

        queries: dict[str, str] = {}
        with open(file_path, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                parts = line.split("\t", 1)
                if len(parts) == 2:
                    queries[parts[0]] = parts[1]
        return queries

    def load_corpus(self, dataset_name: str | None = None, path: str | None = None) -> dict[str, str]:
        """Load corpus from TSV. Format: <doc_id>\\t<text>

        Args:
            dataset_name: Name of the dataset subdirectory.
            path: Direct path to the corpus file (overrides dataset_name).

        Returns:
            Dict mapping doc_id -> text.
        """
        if path:
            file_path = Path(path)
        else:
            file_path = self.base_dir / dataset_name / "collection.tsv"

        corpus: dict[str, str] = {}
        with open(file_path, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                parts = line.split("\t", 1)
                if len(parts) == 2:
                    corpus[parts[0]] = parts[1]
        return corpus

    def load_qrels(self, dataset_name: str | None = None, path: str | None = None) -> dict[str, dict[str, int]]:
        """Load relevance judgments from TSV.

        Supports both TREC format (qid 0 doc_id rel) and simple format (qid doc_id rel).

        Returns:
            Dict mapping query_id -> {doc_id: relevance}.
        """
        if path:
            file_path = Path(path)
        else:
            file_path = self.base_dir / dataset_name / "qrels.tsv"

        qrels: dict[str, dict[str, int]] = {}
        with open(file_path, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                parts = line.split("\t")
                if len(parts) == 4:
                    # TREC format: qid 0 doc_id relevance
                    qid, _, doc_id, rel = parts
                elif len(parts) == 3:
                    # Simple format: qid doc_id relevance
                    qid, doc_id, rel = parts
                else:
                    continue
                if qid not in qrels:
                    qrels[qid] = {}
                qrels[qid][doc_id] = int(rel)
        return qrels

    def list_datasets(self) -> list[str]:
        """List available datasets in the base directory."""
        if not self.base_dir.exists():
            return []
        return [
            d.name
            for d in self.base_dir.iterdir()
            if d.is_dir() and (d / "queries.tsv").exists()
        ]
