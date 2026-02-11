"""Recursive text chunker."""

from __future__ import annotations


class RecursiveChunker:
    """Recursively split text using a hierarchy of separators."""

    DEFAULT_SEPARATORS = ["\n\n", "\n", ". ", " ", ""]

    def __init__(
        self,
        chunk_size: int = 512,
        separators: list[str] | None = None,
    ) -> None:
        self.chunk_size = chunk_size
        self.separators = separators or self.DEFAULT_SEPARATORS

    def chunk(self, text: str) -> list[str]:
        """Recursively split text into chunks no larger than chunk_size."""
        if not text:
            return []
        return self._split(text, self.separators)

    def _split(self, text: str, separators: list[str]) -> list[str]:
        if len(text) <= self.chunk_size:
            return [text] if text.strip() else []

        if not separators:
            # No more separators: hard-split
            return [text[i : i + self.chunk_size] for i in range(0, len(text), self.chunk_size)]

        sep = separators[0]
        remaining_seps = separators[1:]

        if sep == "":
            # Character-level split
            return [text[i : i + self.chunk_size] for i in range(0, len(text), self.chunk_size)]

        parts = text.split(sep)
        chunks: list[str] = []
        current = ""

        for part in parts:
            candidate = current + sep + part if current else part
            if len(candidate) <= self.chunk_size:
                current = candidate
            else:
                if current:
                    chunks.append(current)
                # If this single part is too large, recurse with next separator
                if len(part) > self.chunk_size:
                    chunks.extend(self._split(part, remaining_seps))
                    current = ""
                else:
                    current = part

        if current:
            chunks.append(current)

        return chunks
