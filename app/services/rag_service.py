"""Custom retrieval-augmented generation: query routing/rewriting, retrieval, grounded answering.

No framework chains are used - each step is explicit so it can be inspected and tested.
"""

from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from datetime import date

from app.schemas.chat import ChatTurn, RouterDecision, Source
from app.services.embedding import Embedder
from app.services.llm import LLMClient
from app.services.prompts import (
    RAG_SYSTEM_PROMPT,
    SMALL_TALK_SYSTEM_PROMPT,
    build_rag_user_message,
    build_router_input,
    build_router_prompt,
)
from app.services.vector_store import QdrantVectorStore


class QueryRouter:
    """One structured LLM call per turn that classifies intent, rewrites the query into a
    standalone form (this is what makes follow-ups like "what about its pricing?" work), and
    extracts any booking fields."""

    def __init__(self, llm: LLMClient, *, today: Callable[[], date] = date.today) -> None:
        self._llm = llm
        self._today = today

    async def route(
        self, message: str, history: Sequence[ChatTurn], *, booking_in_progress: bool
    ) -> RouterDecision:
        return await self._llm.generate_structured(
            system=build_router_prompt(
                today=self._today(), booking_in_progress=booking_in_progress
            ),
            messages=[ChatTurn(role="user", content=build_router_input(history, message))],
            output_type=RouterDecision,
        )


@dataclass(frozen=True, slots=True)
class RAGAnswer:
    answer: str
    sources: list[Source] = field(default_factory=list)


class RAGService:
    def __init__(
        self,
        *,
        embedder: Embedder,
        vector_store: QdrantVectorStore,
        llm: LLMClient,
        top_k: int,
        score_threshold: float,
    ) -> None:
        self._embedder = embedder
        self._vector_store = vector_store
        self._llm = llm
        self._top_k = top_k
        self._score_threshold = score_threshold

    async def answer(
        self,
        *,
        question: str,
        search_query: str,
        history: Sequence[ChatTurn],
        document_ids: Sequence[str] | None = None,
    ) -> RAGAnswer:
        # Retrieve with the rewritten standalone query; answer the user's original wording
        # with the history attached so the reply reads naturally.
        query_vector = await self._embedder.embed_query(search_query)
        chunks = await self._vector_store.search(
            query_vector,
            top_k=self._top_k,
            score_threshold=self._score_threshold,
            document_ids=document_ids,
        )
        messages = [
            *history,
            ChatTurn(role="user", content=build_rag_user_message(question, chunks)),
        ]
        answer = await self._llm.generate(system=RAG_SYSTEM_PROMPT, messages=messages)
        sources = [
            Source(
                document_id=chunk.document_id,
                filename=chunk.filename,
                chunk_index=chunk.chunk_index,
                score=round(chunk.score, 4),
                text=chunk.text,
            )
            for chunk in chunks
        ]
        return RAGAnswer(answer=answer, sources=sources)

    async def small_talk(self, *, message: str, history: Sequence[ChatTurn]) -> str:
        return await self._llm.generate(
            system=SMALL_TALK_SYSTEM_PROMPT,
            messages=[*history, ChatTurn(role="user", content=message)],
        )
