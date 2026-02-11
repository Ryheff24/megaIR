"""Tests for text chunkers."""

import pytest

from backend.app.chunking.fixed import FixedChunker
from backend.app.chunking.sentence import SentenceChunker
from backend.app.chunking.recursive import RecursiveChunker
from backend.app.chunking.sliding_window import SlidingWindowChunker


@pytest.mark.unit
def test_fixed_chunker():
    chunker = FixedChunker(chunk_size=10, overlap=3)
    text = "abcdefghijklmnopqrstuvwxyz"
    chunks = chunker.chunk(text)

    # First chunk: 0-10, second: 7-17, third: 14-24, fourth: 21-26
    assert len(chunks) >= 3
    assert chunks[0] == "abcdefghij"
    assert len(chunks[0]) == 10

    # Empty text
    assert chunker.chunk("") == []


@pytest.mark.unit
def test_sentence_chunker():
    chunker = SentenceChunker(max_sentences=2)
    text = "First sentence. Second sentence. Third sentence. Fourth sentence."
    chunks = chunker.chunk(text)

    assert len(chunks) == 2
    assert "First sentence." in chunks[0]
    assert "Second sentence." in chunks[0]
    assert "Third sentence." in chunks[1]

    # Empty text
    assert chunker.chunk("") == []


@pytest.mark.unit
def test_recursive_chunker():
    chunker = RecursiveChunker(chunk_size=50)
    text = "Short text that fits in one chunk."
    chunks = chunker.chunk(text)
    assert len(chunks) == 1
    assert chunks[0] == text

    # Longer text
    long_text = "A" * 120
    chunks = chunker.chunk(long_text)
    assert len(chunks) >= 2
    for chunk in chunks:
        assert len(chunk) <= 50

    # Empty text
    assert chunker.chunk("") == []


@pytest.mark.unit
def test_sliding_window_chunker():
    chunker = SlidingWindowChunker(window_size=10, stride=5)
    text = "abcdefghijklmnopqrst"  # 20 chars
    chunks = chunker.chunk(text)

    # Windows: 0-10, 5-15, 10-20
    assert len(chunks) == 3
    assert chunks[0] == "abcdefghij"
    assert chunks[1] == "fghijklmno"
    assert chunks[2] == "klmnopqrst"

    # Short text
    short = "hello"
    chunks = chunker.chunk(short)
    assert len(chunks) == 1
    assert chunks[0] == "hello"

    # Empty text
    assert chunker.chunk("") == []
