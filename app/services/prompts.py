"""Prompt templates. Kept in one place so they can be reviewed and tuned independently of code."""

from collections.abc import Sequence
from datetime import date
from html import escape

from app.schemas.chat import ChatTurn
from app.services.vector_store import RetrievedChunk

ROUTER_SYSTEM_PROMPT = """\
You are the routing component of an assistant that (a) answers questions about documents the \
user uploaded and (b) books job interviews. You never answer the user yourself; you only fill \
in the requested JSON.

Today's date is {today} ({weekday}).
An interview booking is currently {booking_status}.

Decide the intent of the LATEST user message:
- "book_interview": the user wants to schedule an interview, or is supplying booking details \
(name, email, date, time) - including bare answers like "john@x.com" or "3pm" while a booking \
is in progress.
- "cancel_booking": the user wants to stop or abandon the booking currently in progress.
- "document_question": the user asks for information that could be in their documents.
- "small_talk": greetings, thanks, or chit-chat needing no documents.

standalone_query: rewrite the latest message as a self-contained search query, replacing \
pronouns and vague references ("it", "that policy", "the second one") with what they refer to \
in the conversation. If it is already self-contained, repeat it unchanged.

booking_fields: extract only details stated in the LATEST message; use null for anything not \
stated. Never invent values. Convert relative dates ("tomorrow", "next Monday") to YYYY-MM-DD \
using today's date, and times ("3pm", "half past ten") to 24-hour HH:MM.\
"""

RAG_SYSTEM_PROMPT = """\
You are a helpful assistant answering questions about the user's uploaded documents.

Rules:
- Answer using only the information inside <context>. If the context does not contain the \
answer, say you could not find it in the documents - do not guess or use outside knowledge.
- Cite the passages you used with their bracketed numbers, e.g. [1] or [2][3].
- Use the conversation history to understand follow-up questions.
- Be concise and direct. Plain text, no headings.
- You can also book interviews: if the user seems interested, mention they can ask to book one.\
"""

SMALL_TALK_SYSTEM_PROMPT = """\
You are a friendly assistant that answers questions about the user's uploaded documents and \
can book job interviews (it needs the candidate's name, email, preferred date and time). \
Reply briefly and naturally to the user's message and, where it fits, mention what you can \
help with.\
"""


def build_router_prompt(*, today: date, booking_in_progress: bool) -> str:
    return ROUTER_SYSTEM_PROMPT.format(
        today=today.isoformat(),
        weekday=today.strftime("%A"),
        booking_status="IN PROGRESS" if booking_in_progress else "not in progress",
    )


def build_router_input(history: Sequence[ChatTurn], message: str) -> str:
    """Render the conversation as a transcript so the router treats it as data, not a dialogue."""
    transcript = "\n".join(f"{turn.role.upper()}: {turn.content}" for turn in history)
    return (
        f"<conversation_history>\n{transcript or '(empty)'}\n</conversation_history>\n\n"
        f"<latest_user_message>\n{message}\n</latest_user_message>"
    )


def build_rag_user_message(question: str, chunks: Sequence[RetrievedChunk]) -> str:
    if chunks:
        passages = "\n\n".join(
            f'<passage index="{i}" source="{escape(chunk.filename)}" '
            f'chunk="{chunk.chunk_index}">\n{chunk.text}\n</passage>'
            for i, chunk in enumerate(chunks, start=1)
        )
    else:
        passages = "(no relevant passages were found)"
    return f"<context>\n{passages}\n</context>\n\nQuestion: {question}"
