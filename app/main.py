"""FastAPI application factory."""

import logging
from collections.abc import AsyncIterator, Awaitable, Callable
from contextlib import asynccontextmanager

from fastapi import FastAPI

from app.api.routes import bookings, chat, documents, health
from app.container import Container
from app.core.config import Settings, get_settings
from app.core.exceptions import register_exception_handlers
from app.core.logging import configure_logging

logger = logging.getLogger(__name__)

ContainerFactory = Callable[[Settings], Awaitable[Container]]


def create_app(
    settings: Settings | None = None, container_factory: ContainerFactory | None = None
) -> FastAPI:
    settings = settings or get_settings()
    configure_logging(settings.log_level)
    factory = container_factory or Container.create

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        app.state.container = await factory(settings)
        logger.info("%s started", settings.app_name)
        try:
            yield
        finally:
            await app.state.container.close()

    app = FastAPI(
        title=settings.app_name,
        version="1.0.0",
        description=(
            "Document ingestion + conversational RAG with Redis-backed memory and "
            "LLM-driven interview booking."
        ),
        lifespan=lifespan,
    )
    register_exception_handlers(app)

    app.include_router(health.router)
    for module in (documents, chat, bookings):
        app.include_router(module.router, prefix=settings.api_prefix)
    return app


app = create_app()
