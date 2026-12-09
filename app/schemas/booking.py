"""Booking models: the LLM extraction shape, the in-progress draft, and the API read model."""

from datetime import date, time

from pydantic import BaseModel, ConfigDict, EmailStr, Field

from app.schemas.common import UTCDateTime


class ExtractedBookingFields(BaseModel):
    """Raw fields the LLM pulled out of the latest user message.

    Values are kept as strings on purpose: the LLM output is untrusted, so the booking service
    validates and normalises each one itself and can tell the user exactly what was wrong.
    """

    name: str | None = Field(default=None, description="Candidate's full name, if stated.")
    email: str | None = Field(default=None, description="Candidate's email address, if stated.")
    date: str | None = Field(
        default=None, description="Interview date as YYYY-MM-DD (resolve relative dates)."
    )
    time: str | None = Field(default=None, description="Interview time as 24h HH:MM.")

    def has_any(self) -> bool:
        return any(v is not None for v in (self.name, self.email, self.date, self.time))


class BookingDraft(BaseModel):
    """Partially collected booking, persisted in Redis between turns."""

    name: str | None = None
    email: EmailStr | None = None
    interview_date: date | None = None
    interview_time: time | None = None

    def missing_fields(self) -> list[str]:
        """Human-readable names of the fields still needed, in the order we ask for them."""
        labels = {
            "name": "full name",
            "email": "email address",
            "interview_date": "preferred date",
            "interview_time": "preferred time",
        }
        return [label for field, label in labels.items() if getattr(self, field) is None]


class BookingRead(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: str
    session_id: str
    name: str
    email: EmailStr
    interview_date: date
    interview_time: time
    created_at: UTCDateTime
