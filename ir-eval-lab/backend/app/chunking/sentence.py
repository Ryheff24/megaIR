"""Sentence-based text chunker."""

from __future__ import annotations

import re


class SentenceChunker:
    """Split text into chunks of up to `max_sentences` sentences."""

    def __init__(self, max_sentences: int = 5) -> None:
        self.max_sentences = max_sentences

    def chunk(self, text: str) -> list[str]:
        """Split text into sentence-based chunks."""
        if not text:
            return []

        # Split on sentence boundaries
        sentences = re.split(r"(?<=[.!?])\s+", text.strip())
        sentences = [s for s in sentences if s.strip()]

        if not sentences:
            return [text]

        chunks = []
        for i in range(0, len(sentences), self.max_sentences):
            chunk = " ".join(sentences[i : i + self.max_sentences])
            chunks.append(chunk)

        return chunks
