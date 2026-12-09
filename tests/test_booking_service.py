from collections.abc import AsyncIterator
from datetime import date, datetime, time
from pathlib import Path

import pytest
from fakeredis import FakeAsyncRedis

from app.db.repositories import BookingRepository
from app.db.session import create_engine, create_session_factory, init_db
from app.schemas.booking import ExtractedBookingFields
from app.services.booking_service import BookingService
from app.services.memory import BookingStateStore

NOW = datetime(2026, 12, 9, 10, 0)


@pytest.fixture
async def service(tmp_path: Path) -> AsyncIterator[BookingService]:
    engine = create_engine(f"sqlite+aiosqlite:///{tmp_path.as_posix()}/b.db")
    await init_db(engine)
    async with create_session_factory(engine)() as session:
        yield BookingService(
            repository=BookingRepository(session),
            state=BookingStateStore(FakeAsyncRedis(decode_responses=True), ttl_seconds=60),
            now=lambda: NOW,
        )
    await engine.dispose()


async def test_slots_are_filled_across_turns(service: BookingService) -> None:
    first = await service.process("s1", ExtractedBookingFields(name="Ada Lovelace"), None)
    assert first.booking is None
    assert first.pending is not None and first.pending.name == "Ada Lovelace"
    assert "email address, preferred date and preferred time" in first.reply

    draft = await service.get_draft("s1")
    second = await service.process(
        "s1",
        ExtractedBookingFields(email="ada@example.com", date="2026-12-15", time="14:30"),
        draft,
    )
    assert second.booking is not None
    assert second.booking.interview_date == date(2026, 12, 15)
    assert second.booking.interview_time == time(14, 30)
    assert await service.get_draft("s1") is None  # state cleared after booking


async def test_invalid_values_are_rejected_with_feedback(service: BookingService) -> None:
    outcome = await service.process(
        "s2",
        ExtractedBookingFields(name="Bob", email="not-an-email", date="2020-01-01", time="25:99"),
        None,
    )
    assert outcome.booking is None
    assert "valid email" in outcome.reply
    assert "in the past" in outcome.reply
    assert "couldn't understand the time" in outcome.reply
    assert outcome.pending is not None
    assert outcome.pending.missing_fields() == ["email address", "preferred date", "preferred time"]


async def test_double_booking_same_slot_is_prevented(service: BookingService) -> None:
    fields = dict(email="a@example.com", date="2026-12-20", time="09:00")
    first = await service.process("a", ExtractedBookingFields(name="A", **fields), None)
    assert first.booking is not None

    second = await service.process("b", ExtractedBookingFields(name="B", **fields), None)
    assert second.booking is None
    assert "already taken" in second.reply
    assert second.pending is not None and second.pending.interview_time is None
