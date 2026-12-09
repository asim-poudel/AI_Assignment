"""Data-access layer. Services talk to repositories, never to the ORM session directly."""

from collections.abc import Sequence
from datetime import date, time

from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from app.db.models import Booking, Document


class DocumentRepository:
    def __init__(self, session: AsyncSession) -> None:
        self._session = session

    async def add(self, document: Document) -> Document:
        self._session.add(document)
        await self._session.commit()
        await self._session.refresh(document)
        return document

    async def get(self, document_id: str) -> Document | None:
        return await self._session.get(Document, document_id)

    async def list(self, *, limit: int = 100, offset: int = 0) -> Sequence[Document]:
        stmt = select(Document).order_by(Document.created_at.desc()).limit(limit).offset(offset)
        return (await self._session.scalars(stmt)).all()

    async def delete(self, document: Document) -> None:
        await self._session.delete(document)
        await self._session.commit()


class BookingRepository:
    def __init__(self, session: AsyncSession) -> None:
        self._session = session

    async def add(self, booking: Booking) -> Booking:
        self._session.add(booking)
        await self._session.commit()
        await self._session.refresh(booking)
        return booking

    async def rollback(self) -> None:
        await self._session.rollback()

    async def get(self, booking_id: str) -> Booking | None:
        return await self._session.get(Booking, booking_id)

    async def list(self, *, limit: int = 100, offset: int = 0) -> Sequence[Booking]:
        stmt = select(Booking).order_by(Booking.created_at.desc()).limit(limit).offset(offset)
        return (await self._session.scalars(stmt)).all()

    async def is_slot_taken(self, interview_date: date, interview_time: time) -> bool:
        stmt = select(Booking.id).where(
            Booking.interview_date == interview_date, Booking.interview_time == interview_time
        )
        return (await self._session.scalar(stmt)) is not None
