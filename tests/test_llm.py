"""GeminiLLMClient tests with the network call stubbed out."""

from types import SimpleNamespace
from typing import Any

import pytest
from google.genai import errors

from app.core.exceptions import LLMError
from app.schemas.chat import ChatTurn, Intent, RouterDecision
from app.services.llm import GeminiLLMClient

ROUTER_JSON = '{"intent": "small_talk", "standalone_query": "hi", "booking_fields": {}}'


def make_client(
    monkeypatch: pytest.MonkeyPatch, result: Any
) -> tuple[GeminiLLMClient, dict[str, Any]]:
    llm = GeminiLLMClient(api_key="test-key", model="gemini-test", max_output_tokens=100)
    calls: dict[str, Any] = {}

    async def fake_generate_content(**kwargs: Any) -> Any:
        calls.update(kwargs)
        if isinstance(result, Exception):
            raise result
        return result

    assert llm._client is not None
    monkeypatch.setattr(llm._client.aio.models, "generate_content", fake_generate_content)
    return llm, calls


async def test_structured_output_is_parsed_and_roles_mapped(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    llm, calls = make_client(monkeypatch, SimpleNamespace(prompt_feedback=None, text=ROUTER_JSON))
    history = [ChatTurn(role="user", content="a"), ChatTurn(role="assistant", content="b")]

    decision = await llm.generate_structured(
        system="sys", messages=history, output_type=RouterDecision
    )

    assert decision.intent is Intent.SMALL_TALK
    assert [c.role for c in calls["contents"]] == ["user", "model"]
    assert calls["config"].system_instruction == "sys"
    assert calls["config"].response_json_schema["title"] == "RouterDecision"


async def test_malformed_json_raises_llm_error(monkeypatch: pytest.MonkeyPatch) -> None:
    llm, _ = make_client(monkeypatch, SimpleNamespace(prompt_feedback=None, text="not json"))
    with pytest.raises(LLMError, match="malformed"):
        await llm.generate_structured(system="s", messages=[], output_type=RouterDecision)


async def test_invalid_api_key_is_reported_clearly(monkeypatch: pytest.MonkeyPatch) -> None:
    error = errors.ClientError(
        400, {"error": {"message": "API key not valid.", "status": "INVALID_ARGUMENT"}}
    )
    llm, _ = make_client(monkeypatch, error)
    with pytest.raises(LLMError, match="GEMINI_API_KEY"):
        await llm.generate(system="s", messages=[ChatTurn(role="user", content="hi")])


async def test_missing_api_key_fails_lazily() -> None:
    llm = GeminiLLMClient(api_key=None, model="m", max_output_tokens=10)
    with pytest.raises(LLMError, match="not configured"):
        await llm.generate(system="s", messages=[ChatTurn(role="user", content="hi")])
