"""LLM client abstraction and the Google Gemini implementation."""

import logging
from collections.abc import Sequence
from typing import Protocol, TypeVar

from google import genai
from google.genai import errors, types
from pydantic import BaseModel, ValidationError

from app.core.exceptions import LLMError
from app.schemas.chat import ChatTurn

logger = logging.getLogger(__name__)

T = TypeVar("T", bound=BaseModel)


class LLMClient(Protocol):
    """Minimal LLM surface the application depends on. Swap providers by implementing this."""

    async def generate(self, *, system: str, messages: Sequence[ChatTurn]) -> str: ...

    async def generate_structured(
        self, *, system: str, messages: Sequence[ChatTurn], output_type: type[T]
    ) -> T: ...


class GeminiLLMClient:
    """Gemini via the official ``google-genai`` SDK.

    Structured calls send the Pydantic model's JSON schema as ``response_json_schema`` so Gemini
    returns JSON constrained to it; the reply is then validated by Pydantic.
    Sampling parameters are left at their defaults, as recommended for Gemini 3.x models.
    """

    def __init__(self, *, api_key: str | None, model: str, max_output_tokens: int) -> None:
        # Fail lazily so the rest of the API (e.g. ingestion) works without a key.
        self._client = genai.Client(api_key=api_key) if api_key else None
        self._model = model
        self._max_output_tokens = max_output_tokens

    @staticmethod
    def _to_contents(messages: Sequence[ChatTurn]) -> list[types.Content]:
        # Gemini calls the assistant role "model".
        return [
            types.Content(
                role="model" if turn.role == "assistant" else "user",
                parts=[types.Part(text=turn.content)],
            )
            for turn in messages
        ]

    async def _call(
        self, system: str, messages: Sequence[ChatTurn], config: types.GenerateContentConfig
    ) -> types.GenerateContentResponse:
        if self._client is None:
            raise LLMError("GEMINI_API_KEY is not configured.")
        config.system_instruction = system
        config.max_output_tokens = self._max_output_tokens
        try:
            response = await self._client.aio.models.generate_content(
                model=self._model, contents=self._to_contents(messages), config=config
            )
        except errors.APIError as exc:
            raise self._translate_error(exc) from exc
        if response.prompt_feedback and response.prompt_feedback.block_reason:
            raise LLMError("The model declined to answer this request.")
        return response

    async def generate(self, *, system: str, messages: Sequence[ChatTurn]) -> str:
        response = await self._call(system, messages, types.GenerateContentConfig())
        text = (response.text or "").strip()
        if not text:
            raise LLMError("The model returned an empty response.")
        return text

    async def generate_structured(
        self, *, system: str, messages: Sequence[ChatTurn], output_type: type[T]
    ) -> T:
        config = types.GenerateContentConfig(
            response_mime_type="application/json",
            response_json_schema=output_type.model_json_schema(),
        )
        response = await self._call(system, messages, config)
        try:
            return output_type.model_validate_json(response.text or "")
        except ValidationError as exc:
            logger.error("Invalid structured output: %s", exc)
            raise LLMError("The model returned malformed structured output.") from exc

    @staticmethod
    def _translate_error(exc: errors.APIError) -> LLMError:
        if exc.code in (401, 403) or "API key" in (exc.message or ""):
            message = "LLM authentication failed - check GEMINI_API_KEY."
        elif exc.code == 429:
            message = "LLM rate limit reached, please retry shortly."
        elif isinstance(exc, errors.ServerError):
            message = "The LLM provider is temporarily unavailable."
        else:
            message = f"LLM request failed with status {exc.code}."
        logger.error("%s (%s)", message, exc)
        return LLMError(message)
