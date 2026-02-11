"""Unit tests for gpu_worker.docstore.DocStore."""

import os

import pytest

from gpu_worker.docstore import DocStore


pytestmark = pytest.mark.unit


class TestBuildFromTsv:
    def test_build_from_tsv_creates_db(self, sample_corpus_tsv, tmp_dir):
        db_path = str(tmp_dir / "test_docstore.sqlite")
        DocStore.build_from_tsv(sample_corpus_tsv, db_path)
        assert os.path.exists(db_path)
        # Verify we can open and query it
        ds = DocStore(db_path)
        texts, found, missing = ds.get_texts(["0"])
        assert len(found) == 1
        assert "quick brown fox" in texts[0]


class TestGetTexts:
    @pytest.fixture(autouse=True)
    def _build_db(self, sample_corpus_tsv, tmp_dir):
        self.db_path = str(tmp_dir / "docstore.sqlite")
        DocStore.build_from_tsv(sample_corpus_tsv, self.db_path)
        self.ds = DocStore(self.db_path)

    def test_get_texts_all_found(self):
        texts, found, missing = self.ds.get_texts(["0", "1", "2"])
        assert len(texts) == 3
        assert found == ["0", "1", "2"]
        assert missing == []
        assert "quick brown fox" in texts[0]
        assert "Machine learning" in texts[1]
        assert "Information retrieval" in texts[2]

    def test_get_texts_some_missing(self):
        texts, found, missing = self.ds.get_texts(["0", "999", "2", "888"])
        assert len(texts) == 2
        assert found == ["0", "2"]
        assert set(missing) == {"999", "888"}

    def test_get_texts_empty_input(self):
        texts, found, missing = self.ds.get_texts([])
        assert texts == []
        assert found == []
        assert missing == []

    def test_get_texts_chunked_large_batch(self, sample_corpus_tsv, tmp_dir):
        """Test that >500 IDs are properly chunked across multiple queries."""
        # Build a larger DB
        large_tsv = str(tmp_dir / "large_corpus.tsv")
        with open(large_tsv, "w") as f:
            for i in range(700):
                f.write(f"{i}\tDocument number {i} with some text.\n")

        large_db = str(tmp_dir / "large_docstore.sqlite")
        DocStore.build_from_tsv(large_tsv, large_db)
        ds = DocStore(large_db)

        # Request 600 IDs (exceeds the 500-param chunk limit)
        ids = [str(i) for i in range(600)]
        texts, found, missing = ds.get_texts(ids)
        assert len(found) == 600
        assert len(texts) == 600
        assert missing == []

        # Mix found and missing across chunk boundaries
        ids_mixed = [str(i) for i in range(400, 800)]  # 400-699 exist, 700-799 don't
        texts, found, missing = ds.get_texts(ids_mixed)
        assert len(found) == 300
        assert len(missing) == 100
