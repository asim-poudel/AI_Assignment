"""Deterministic test doubles for the external services (embeddings and LLM)."""

import hashlib
import math
import re
from collections import deque
from collections.abc import Sequence
from typing import TypeVar

from pydantic import BaseModel

from app.schemas.chat import ChatTurn

T = TypeVar("T", bound=BaseModel)


class FakeEmbedder:
    """Hashed bag-of-words vectors: texts sharing words get high cosine similarity."""

    dimension = 128

    def _embed(self, text: str) -> list[float]:
        vector = [0.0] * self.dimension
        for word in re.findall(r"[a-z0-9]+", text.lower()):
            bucket = int(hashlib.md5(word.encode()).hexdigest(), 16) % self.dimension
            vector[bucket] += 1.0
        norm = math.sqrt(sum(v * v for v in vector)) or 1.0
        return [v / norm for v in vector]

    async def embed_documents(self, texts: Sequence[str]) -> list[list[float]]:
        return [self._embed(t) for t in texts]

    async def embed_query(self, text: str) -> list[float]:
        return self._embed(text)


class FakeLLM:
    """Returns queued structured outputs and echoes a canned answer for free-text calls."""

    def __init__(self) -> None:
        self.structured_queue: deque[BaseModel] = deque()
        self.generate_calls: list[tuple[str, list[ChatTurn]]] = []

    def queue(self, *outputs: BaseModel) -> None:
        self.structured_queue.extend(outputs)

    async def generate(self, *, system: str, messages: Sequence[ChatTurn]) -> str:
        self.generate_calls.append((system, list(messages)))
        return f"ANSWER #{len(self.generate_calls)}"

    async def generate_structured(
        self, *, system: str, messages: Sequence[ChatTurn], output_type: type[T]
    ) -> T:
        output = self.structured_queue.popleft()
        assert isinstance(output, output_type)
        return output
