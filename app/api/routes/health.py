"""Liveness / dependency health check."""

from typing import Literal

from fastapi import APIRouter, Response, status
from pydantic import BaseModel

from app.api.deps import ContainerDep

router = APIRouter(tags=["health"])


class HealthResponse(BaseModel):
    status: Literal["ok", "degraded"]
    redis: bool
    qdrant: bool


@router.get("/health", response_model=HealthResponse)
async def health(container: ContainerDep, response: Response) -> HealthResponse:
    try:
        redis_ok = bool(await container.redis.ping())
    except Exception:  # noqa: BLE001 - health check must never raise
        redis_ok = False
    qdrant_ok = await container.vector_store.ping()
    healthy = redis_ok and qdrant_ok
    if not healthy:
        response.status_code = status.HTTP_503_SERVICE_UNAVAILABLE
    return HealthResponse(status="ok" if healthy else "degraded", redis=redis_ok, qdrant=qdrant_ok)
