"""Models for the conversational API and for the internal routing decision."""

import uuid
from enum import StrEnum
from typing import Literal

from pydantic import BaseModel, Field

from app.schemas.booking import BookingDraft, BookingRead, ExtractedBookingFields


class ChatTurn(BaseModel):
    """A single message in a conversation."""

    role: Literal["user", "assistant"]
    content: str


class Intent(StrEnum):
    DOCUMENT_QUESTION = "document_question"
    BOOK_INTERVIEW = "book_interview"
    CANCEL_BOOKING = "cancel_booking"
    SMALL_TALK = "small_talk"


class RouterDecision(BaseModel):
    """Structured output of the per-turn routing LLM call."""

    intent: Intent = Field(description="What the user wants from this turn.")
    standalone_query: str = Field(
        description=(
            "The user's latest message rewritten as a self-contained search query, resolving "
            "pronouns and references using the conversation history."
        )
    )
    booking_fields: ExtractedBookingFields = Field(
        description="Any interview booking details present in the latest user message."
    )


class ChatRequest(BaseModel):
    session_id: str = Field(
        default_factory=lambda: str(uuid.uuid4()),
        min_length=1,
        max_length=100,
        pattern=r"^[A-Za-z0-9_\-:.]+$",
        description="Conversation id. Omit on the first turn to start a new session.",
    )
    message: str = Field(min_length=1, max_length=4000)
    document_ids: list[str] | None = Field(
        default=None, description="Optionally restrict retrieval to these documents."
    )


class Source(BaseModel):
    document_id: str
    filename: str
    chunk_index: int
    score: float
    text: str


class ChatResponse(BaseModel):
    session_id: str
    answer: str
    intent: Intent
    sources: list[Source] = Field(default_factory=list)
    booking: BookingRead | None = Field(
        default=None, description="Set on the turn a booking is confirmed."
    )
    pending_booking: BookingDraft | None = Field(
        default=None, description="Fields collected so far while a booking is in progress."
    )


class ChatHistory(BaseModel):
    session_id: str
    messages: list[ChatTurn]
