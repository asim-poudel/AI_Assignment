"""FastAPI dependency providers wiring request-scoped services from the app container."""

from collections.abc import AsyncIterator
from typing import Annotated

from fastapi import Depends, Request
from sqlalchemy.ext.asyncio import AsyncSession

from app.container import Container
from app.db.repositories import BookingRepository, DocumentRepository
from app.services.booking_service import BookingService
from app.services.chat_service import ChatService
from app.services.ingestion_service import IngestionService
from app.services.rag_service import QueryRouter, RAGService


def get_container(request: Request) -> Container:
    container: Container = request.app.state.container
    return container


ContainerDep = Annotated[Container, Depends(get_container)]


async def get_db_session(container: ContainerDep) -> AsyncIterator[AsyncSession]:
    async with container.session_factory() as session:
        yield session


SessionDep = Annotated[AsyncSession, Depends(get_db_session)]


def get_ingestion_service(container: ContainerDep, session: SessionDep) -> IngestionService:
    settings = container.settings
    return IngestionService(
        repository=DocumentRepository(session),
        embedder=container.embedder,
        vector_store=container.vector_store,
        chunk_size=settings.chunk_size,
        chunk_overlap=settings.chunk_overlap,
        max_upload_bytes=settings.max_upload_size_bytes,
    )


def get_booking_service(container: ContainerDep, session: SessionDep) -> BookingService:
    return BookingService(repository=BookingRepository(session), state=container.booking_state)


def get_chat_service(
    container: ContainerDep,
    booking: Annotated[BookingService, Depends(get_booking_service)],
) -> ChatService:
    settings = container.settings
    return ChatService(
        memory=container.chat_memory,
        router=QueryRouter(container.llm),
        rag=RAGService(
            embedder=container.embedder,
            vector_store=container.vector_store,
            llm=container.llm,
            top_k=settings.retrieval_top_k,
            score_threshold=settings.retrieval_score_threshold,
        ),
        booking=booking,
    )


IngestionServiceDep = Annotated[IngestionService, Depends(get_ingestion_service)]
BookingServiceDep = Annotated[BookingService, Depends(get_booking_service)]
ChatServiceDep = Annotated[ChatService, Depends(get_chat_service)]
