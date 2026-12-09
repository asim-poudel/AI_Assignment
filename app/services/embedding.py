"""Embedding providers."""

import asyncio
from collections.abc import Sequence
from typing import Protocol

from fastembed import TextEmbedding


class Embedder(Protocol):
    @property
    def dimension(self) -> int: ...

    async def embed_documents(self, texts: Sequence[str]) -> list[list[float]]: ...

    async def embed_query(self, text: str) -> list[float]: ...


class FastEmbedEmbedder:
    """Local ONNX embeddings via ``fastembed`` - no API key, no PyTorch.

    Inference is CPU-bound, so calls are pushed to a worker thread to keep the event loop free.
    """

    def __init__(self, model_name: str, batch_size: int = 64) -> None:
        self._model = TextEmbedding(model_name=model_name)
        self._batch_size = batch_size
        self._dimension = TextEmbedding.get_embedding_size(model_name)

    @property
    def dimension(self) -> int:
        return self._dimension

    def _embed_passages(self, texts: Sequence[str]) -> list[list[float]]:
        vectors = self._model.passage_embed(list(texts), batch_size=self._batch_size)
        return [vector.tolist() for vector in vectors]

    def _embed_query(self, text: str) -> list[float]:
        vector: list[float] = next(iter(self._model.query_embed(text))).tolist()
        return vector

    async def embed_documents(self, texts: Sequence[str]) -> list[list[float]]:
        if not texts:
            return []
        return await asyncio.to_thread(self._embed_passages, texts)

    async def embed_query(self, text: str) -> list[float]:
        return await asyncio.to_thread(self._embed_query, text)
