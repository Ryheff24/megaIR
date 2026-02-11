"""Abstract base class for embedding models."""

from abc import ABC, abstractmethod

import numpy as np


class BaseEmbedder(ABC):
    """Interface for all embedder implementations."""

    @abstractmethod
    async def embed(self, texts: list[str], text_type: str = "query") -> np.ndarray:
        """Embed a list of texts. Returns shape (len(texts), dimension)."""
        ...

    @property
    @abstractmethod
    def dimension(self) -> int:
        """Embedding dimensionality."""
        ...

    @property
    @abstractmethod
    def model_name(self) -> str:
        """Canonical model name."""
        ...
