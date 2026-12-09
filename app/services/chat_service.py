"""Conversation orchestrator: memory -> routing -> (RAG | booking | small talk) -> memory."""

import logging

from app.schemas.booking import BookingDraft, BookingRead
from app.schemas.chat import ChatHistory, ChatRequest, ChatResponse, Intent, Source
from app.services.booking_service import BookingOutcome, BookingService
from app.services.memory import ChatMemory
from app.services.rag_service import QueryRouter, RAGService

logger = logging.getLogger(__name__)


class ChatService:
    def __init__(
        self,
        *,
        memory: ChatMemory,
        router: QueryRouter,
        rag: RAGService,
        booking: BookingService,
    ) -> None:
        self._memory = memory
        self._router = router
        self._rag = rag
        self._booking = booking

    async def handle(self, request: ChatRequest) -> ChatResponse:
        session_id, message = request.session_id, request.message
        history = await self._memory.get_history(session_id)
        draft = await self._booking.get_draft(session_id)

        decision = await self._router.route(message, history, booking_in_progress=draft is not None)
        logger.info("session=%s intent=%s", session_id, decision.intent.value)

        sources: list[Source] = []
        outcome: BookingOutcome | None = None

        if decision.intent is Intent.CANCEL_BOOKING:
            outcome = await self._booking.cancel(session_id, draft)
            answer = outcome.reply
        elif decision.intent is Intent.BOOK_INTERVIEW:
            outcome = await self._booking.process(session_id, decision.booking_fields, draft)
            answer = outcome.reply
        else:
            # The user digressed. If they slipped booking details in alongside the question,
            # keep them; then answer, and remind them the booking is still open.
            if draft is not None and decision.booking_fields.has_any():
                outcome = await self._booking.process(session_id, decision.booking_fields, draft)

            if decision.intent is Intent.DOCUMENT_QUESTION:
                rag_answer = await self._rag.answer(
                    question=message,
                    search_query=decision.standalone_query,
                    history=history,
                    document_ids=request.document_ids,
                )
                answer, sources = rag_answer.answer, rag_answer.sources
            else:
                answer = await self._rag.small_talk(message=message, history=history)

            if outcome is not None:
                answer = f"{answer}\n\n{outcome.reply}"
            elif draft is not None:
                answer = f"{answer}\n\n{BookingService.reminder(draft)}"

        await self._memory.append_exchange(session_id, message, answer)

        pending: BookingDraft | None = outcome.pending if outcome is not None else draft
        booking = outcome.booking if outcome is not None else None
        return ChatResponse(
            session_id=session_id,
            answer=answer,
            intent=decision.intent,
            sources=sources,
            booking=BookingRead.model_validate(booking) if booking else None,
            pending_booking=pending,
        )

    async def history(self, session_id: str) -> ChatHistory:
        return ChatHistory(
            session_id=session_id, messages=await self._memory.get_history(session_id)
        )

    async def reset(self, session_id: str) -> None:
        await self._memory.clear(session_id)
        await self._booking.cancel(session_id, None)
