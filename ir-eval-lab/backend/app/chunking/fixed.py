"""Fixed-size text chunker."""

from __future__ import annotations


class FixedChunker:
    """Split text into fixed-size character chunks with optional overlap."""

    def __init__(self, chunk_size: int = 512, overlap: int = 50) -> None:
        self.chunk_size = chunk_size
        self.overlap = overlap

    def chunk(self, text: str) -> list[str]:
        """Split text into chunks of `chunk_size` characters with `overlap`."""
        if not text:
            return []

        chunks = []
        start = 0
        while start < len(text):
            end = start + self.chunk_size
            chunks.append(text[start:end])
            start += self.chunk_size - self.overlap
            if start <= 0:
                break  # safety: avoid infinite loop if overlap >= chunk_size
        return chunks
