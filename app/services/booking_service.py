"""Interview booking: slot filling across turns with validation of LLM-extracted fields."""

import logging
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from datetime import date, datetime, time

from pydantic import EmailStr, TypeAdapter, ValidationError
from sqlalchemy.exc import IntegrityError

from app.core.exceptions import NotFoundError
from app.db.models import Booking
from app.db.repositories import BookingRepository
from app.schemas.booking import BookingDraft, ExtractedBookingFields
from app.services.memory import BookingStateStore

logger = logging.getLogger(__name__)

_email_adapter: TypeAdapter[str] = TypeAdapter(EmailStr)


@dataclass(frozen=True, slots=True)
class BookingOutcome:
    reply: str
    booking: Booking | None = None
    pending: BookingDraft | None = None


def _human_join(items: Sequence[str]) -> str:
    if len(items) <= 1:
        return "".join(items)
    return f"{', '.join(items[:-1])} and {items[-1]}"


class BookingService:
    def __init__(
        self,
        *,
        repository: BookingRepository,
        state: BookingStateStore,
        now: Callable[[], datetime] = datetime.now,
    ) -> None:
        self._repository = repository
        self._state = state
        self._now = now

    async def get_draft(self, session_id: str) -> BookingDraft | None:
        return await self._state.get(session_id)

    async def cancel(self, session_id: str, draft: BookingDraft | None) -> BookingOutcome:
        await self._state.clear(session_id)
        if draft is None:
            return BookingOutcome(reply="There's no booking in progress to cancel.")
        return BookingOutcome(reply="No problem - I've cancelled the interview booking.")

    async def process(
        self, session_id: str, fields: ExtractedBookingFields, draft: BookingDraft | None
    ) -> BookingOutcome:
        """Merge newly extracted fields into the draft; book once everything is valid."""
        draft = draft.model_copy() if draft else BookingDraft()
        errors = self._merge(draft, fields)

        if not draft.missing_fields():
            booking = await self._try_book(session_id, draft)
            if booking is not None:
                await self._state.clear(session_id)
                return BookingOutcome(reply=self._confirmation(booking), booking=booking)
            errors.append(
                f"Sorry, {draft.interview_date} at {draft.interview_time:%H:%M} is already taken."
            )
            draft.interview_time = None

        await self._state.save(session_id, draft)
        return BookingOutcome(reply=self._ask_for_missing(draft, errors), pending=draft)

    @staticmethod
    def reminder(draft: BookingDraft) -> str:
        return (
            "(We're still booking your interview - I just need your "
            f"{_human_join(draft.missing_fields())}.)"
        )

    def _merge(self, draft: BookingDraft, fields: ExtractedBookingFields) -> list[str]:
        """Validate extracted values: valid ones overwrite the draft, invalid ones are reported."""
        errors: list[str] = []
        now = self._now()

        if fields.name and (name := " ".join(fields.name.split())):
            draft.name = name[:200]

        if fields.email:
            try:
                draft.email = _email_adapter.validate_python(fields.email.strip())
            except ValidationError:
                errors.append(f"'{fields.email}' doesn't look like a valid email address.")

        if fields.date:
            try:
                parsed_date = date.fromisoformat(fields.date.strip())
            except ValueError:
                errors.append(f"I couldn't understand the date '{fields.date}'.")
            else:
                if parsed_date < now.date():
                    errors.append(f"{parsed_date:%d %B %Y} is in the past.")
                else:
                    draft.interview_date = parsed_date

        if fields.time:
            try:
                parsed_time = time.fromisoformat(fields.time.strip()).replace(
                    second=0, microsecond=0
                )
            except ValueError:
                errors.append(f"I couldn't understand the time '{fields.time}'.")
            else:
                draft.interview_time = parsed_time

        if (
            draft.interview_date == now.date()
            and draft.interview_time is not None
            and draft.interview_time <= now.time()
        ):
            errors.append(f"{draft.interview_time:%H:%M} today has already passed.")
            draft.interview_time = None
        return errors

    async def _try_book(self, session_id: str, draft: BookingDraft) -> Booking | None:
        assert draft.name and draft.email and draft.interview_date and draft.interview_time
        if await self._repository.is_slot_taken(draft.interview_date, draft.interview_time):
            return None
        try:
            return await self._repository.add(
                Booking(
                    session_id=session_id,
                    name=draft.name,
                    email=str(draft.email),
                    interview_date=draft.interview_date,
                    interview_time=draft.interview_time,
                )
            )
        except IntegrityError:  # lost a race for the same slot
            await self._repository.rollback()
            return None

    @staticmethod
    def _ask_for_missing(draft: BookingDraft, errors: Sequence[str]) -> str:
        greeting = f"Thanks, {draft.name}! " if draft.name and not errors else ""
        problems = " ".join(errors) + (" " if errors else "")
        return (
            f"{problems}{greeting}To book your interview I still need your "
            f"{_human_join(draft.missing_fields())}."
        )

    @staticmethod
    def _confirmation(booking: Booking) -> str:
        return (
            f"You're all set, {booking.name}! Your interview is booked for "
            f"{booking.interview_date:%A, %d %B %Y} at {booking.interview_time:%H:%M}. "
            f"We'll contact you at {booking.email}. Booking reference: {booking.id}."
        )

    async def list_bookings(self, *, limit: int, offset: int) -> Sequence[Booking]:
        return await self._repository.list(limit=limit, offset=offset)

    async def get_booking(self, booking_id: str) -> Booking:
        booking = await self._repository.get(booking_id)
        if booking is None:
            raise NotFoundError(f"Booking '{booking_id}' not found.")
        return booking
