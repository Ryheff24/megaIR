"""Tests for dataset loader."""

import pytest

from backend.app.datasets.loader import DatasetLoader


@pytest.mark.unit
def test_load_corpus(sample_corpus_tsv):
    """Test loading corpus from TSV."""
    loader = DatasetLoader()
    corpus = loader.load_corpus(path=sample_corpus_tsv)

    assert len(corpus) == 10
    assert "0" in corpus
    assert "quick brown fox" in corpus["0"]
    assert "9" in corpus
    assert "MS MARCO" in corpus["9"]


@pytest.mark.unit
def test_load_queries(tmp_path):
    """Test loading queries from TSV."""
    queries_file = tmp_path / "queries.tsv"
    queries_file.write_text("q1\tWhat is machine learning?\nq2\tHow does BM25 work?\n")

    loader = DatasetLoader()
    queries = loader.load_queries(path=str(queries_file))

    assert len(queries) == 2
    assert queries["q1"] == "What is machine learning?"
    assert queries["q2"] == "How does BM25 work?"


@pytest.mark.unit
def test_load_qrels_trec_format(tmp_path):
    """Test loading qrels in TREC format (qid 0 doc_id rel)."""
    qrels_file = tmp_path / "qrels.tsv"
    qrels_file.write_text("q1\t0\td1\t2\nq1\t0\td2\t1\nq2\t0\td3\t1\n")

    loader = DatasetLoader()
    qrels = loader.load_qrels(path=str(qrels_file))

    assert len(qrels) == 2
    assert qrels["q1"]["d1"] == 2
    assert qrels["q1"]["d2"] == 1
    assert qrels["q2"]["d3"] == 1


@pytest.mark.unit
def test_load_qrels_simple_format(tmp_path):
    """Test loading qrels in simple format (qid doc_id rel)."""
    qrels_file = tmp_path / "qrels.tsv"
    qrels_file.write_text("q1\td1\t2\nq1\td2\t1\n")

    loader = DatasetLoader()
    qrels = loader.load_qrels(path=str(qrels_file))

    assert qrels["q1"]["d1"] == 2
    assert qrels["q1"]["d2"] == 1


@pytest.mark.unit
def test_list_datasets(tmp_path):
    """Test listing available datasets."""
    # Create a dataset directory structure
    ds_dir = tmp_path / "test_dataset"
    ds_dir.mkdir()
    (ds_dir / "queries.tsv").write_text("q1\ttest query\n")
    (ds_dir / "collection.tsv").write_text("d1\ttest doc\n")

    loader = DatasetLoader(base_dir=str(tmp_path))
    datasets = loader.list_datasets()

    assert "test_dataset" in datasets


@pytest.mark.unit
def test_list_datasets_empty(tmp_path):
    """Test listing datasets when none exist."""
    loader = DatasetLoader(base_dir=str(tmp_path))
    datasets = loader.list_datasets()
    assert datasets == []
