"""Sliding window text chunker."""

from __future__ import annotations


class SlidingWindowChunker:
    """Split text into overlapping chunks using a sliding window."""

    def __init__(self, window_size: int = 512, stride: int = 256) -> None:
        self.window_size = window_size
        self.stride = stride

    def chunk(self, text: str) -> list[str]:
        """Split text into sliding window chunks."""
        if not text:
            return []

        if len(text) <= self.window_size:
            return [text]

        chunks = []
        start = 0
        while start < len(text):
            end = start + self.window_size
            chunk = text[start:end]
            if chunk.strip():
                chunks.append(chunk)
            if end >= len(text):
                break  # this chunk already covers the end
            start += self.stride

        return chunks
