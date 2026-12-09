"""Conversational RAG API."""

from fastapi import APIRouter, Response, status

from app.api.deps import ChatServiceDep
from app.schemas.chat import ChatHistory, ChatRequest, ChatResponse

router = APIRouter(prefix="/chat", tags=["chat"])


@router.post(
    "",
    response_model=ChatResponse,
    summary="Send a message: answers document questions and books interviews",
)
async def chat(request: ChatRequest, service: ChatServiceDep) -> ChatResponse:
    return await service.handle(request)


@router.get("/{session_id}/history", response_model=ChatHistory, summary="Get session history")
async def get_history(session_id: str, service: ChatServiceDep) -> ChatHistory:
    return await service.history(session_id)


@router.delete(
    "/{session_id}",
    status_code=status.HTTP_204_NO_CONTENT,
    summary="Clear a session's memory and any in-progress booking",
)
async def reset_session(session_id: str, service: ChatServiceDep) -> Response:
    await service.reset(session_id)
    return Response(status_code=status.HTTP_204_NO_CONTENT)
