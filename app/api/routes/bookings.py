"""Read access to stored interview bookings (bookings are created through the chat API)."""

from typing import Annotated

from fastapi import APIRouter, Query

from app.api.deps import BookingServiceDep
from app.schemas.booking import BookingRead

router = APIRouter(prefix="/bookings", tags=["bookings"])


@router.get("", response_model=list[BookingRead], summary="List interview bookings")
async def list_bookings(
    service: BookingServiceDep,
    limit: Annotated[int, Query(ge=1, le=500)] = 100,
    offset: Annotated[int, Query(ge=0)] = 0,
) -> list[BookingRead]:
    bookings = await service.list_bookings(limit=limit, offset=offset)
    return [BookingRead.model_validate(b) for b in bookings]


@router.get("/{booking_id}", response_model=BookingRead, summary="Get a booking")
async def get_booking(booking_id: str, service: BookingServiceDep) -> BookingRead:
    return BookingRead.model_validate(await service.get_booking(booking_id))
