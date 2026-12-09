"""End-to-end API tests with in-memory Qdrant, fake Redis, fake embeddings and a scripted LLM."""

from datetime import date, timedelta

from httpx import AsyncClient

from app.schemas.booking import ExtractedBookingFields
from app.schemas.chat import Intent, RouterDecision
from tests.fakes import FakeLLM

HANDBOOK = (
    "Remote work policy. Employees may work remotely up to three days per week.\n\n"
    "Vacation policy. Every employee receives 25 days of paid vacation per year.\n\n"
    "Pricing. The premium plan costs 49 dollars per month and includes priority support."
)


def decision(intent: Intent, query: str = "", **fields: str) -> RouterDecision:
    return RouterDecision(
        intent=intent,
        standalone_query=query,
        booking_fields=ExtractedBookingFields(**fields),
    )


async def upload(client: AsyncClient, strategy: str = "recursive") -> dict[str, object]:
    response = await client.post(
        "/api/v1/documents",
        files={"file": ("handbook.txt", HANDBOOK.encode(), "text/plain")},
        data={"chunk_strategy": strategy},
    )
    assert response.status_code == 201, response.text
    body: dict[str, object] = response.json()
    return body


async def test_upload_with_each_strategy_and_list(client: AsyncClient) -> None:
    fixed = await upload(client, "fixed")
    recursive = await upload(client, "recursive")
    assert fixed["chunk_strategy"] == "fixed"
    assert recursive["chunk_strategy"] == "recursive"
    assert isinstance(fixed["chunk_count"], int) and fixed["chunk_count"] > 1

    listed = (await client.get("/api/v1/documents")).json()
    assert {d["id"] for d in listed} == {fixed["id"], recursive["id"]}


async def test_upload_rejects_unsupported_type(client: AsyncClient) -> None:
    response = await client.post(
        "/api/v1/documents", files={"file": ("notes.docx", b"data", "application/octet-stream")}
    )
    assert response.status_code == 415
    assert response.json()["error"]["code"] == "unsupported_file_type"


async def test_delete_document(client: AsyncClient) -> None:
    doc = await upload(client)
    assert (await client.delete(f"/api/v1/documents/{doc['id']}")).status_code == 204
    assert (await client.get(f"/api/v1/documents/{doc['id']}")).status_code == 404


async def test_multi_turn_rag_uses_rewritten_query_and_history(
    client: AsyncClient, fake_llm: FakeLLM
) -> None:
    await upload(client)
    fake_llm.queue(
        decision(Intent.DOCUMENT_QUESTION, "What is the vacation policy?"),
        # Follow-up "how many days is that?" rewritten by the router into a standalone query.
        decision(Intent.DOCUMENT_QUESTION, "How many days of paid vacation per year?"),
    )

    first = await client.post(
        "/api/v1/chat", json={"session_id": "rag", "message": "Tell me about vacation"}
    )
    second = await client.post(
        "/api/v1/chat", json={"session_id": "rag", "message": "How many days is that?"}
    )
    assert first.status_code == second.status_code == 200
    body = second.json()
    assert body["intent"] == "document_question"
    assert "25 days of paid vacation" in body["sources"][0]["text"]

    # The answer call received the earlier exchange as history plus retrieved context.
    _, messages = fake_llm.generate_calls[-1]
    assert [m.role for m in messages] == ["user", "assistant", "user"]
    assert messages[0].content == "Tell me about vacation"
    assert "<context>" in messages[-1].content and "How many days is that?" in messages[-1].content

    history = (await client.get("/api/v1/chat/rag/history")).json()
    assert len(history["messages"]) == 4


async def test_booking_flow_with_interruption(client: AsyncClient, fake_llm: FakeLLM) -> None:
    await upload(client)
    day = (date.today() + timedelta(days=3)).isoformat()
    fake_llm.queue(
        decision(Intent.BOOK_INTERVIEW, "book interview", name="Grace Hopper"),
        decision(Intent.DOCUMENT_QUESTION, "premium plan price"),
        decision(Intent.BOOK_INTERVIEW, "", email="grace@example.com", date=day, time="11:00"),
    )
    session = {"session_id": "booking"}

    r1 = (
        await client.post("/api/v1/chat", json={**session, "message": "Book me, I'm Grace"})
    ).json()
    assert r1["intent"] == "book_interview"
    assert r1["pending_booking"]["name"] == "Grace Hopper"
    assert "email address" in r1["answer"]

    # Off-topic question mid-booking: answered, then reminded.
    r2 = (await client.post("/api/v1/chat", json={**session, "message": "Premium price?"})).json()
    assert r2["intent"] == "document_question"
    assert "still booking your interview" in r2["answer"]
    assert r2["pending_booking"]["name"] == "Grace Hopper"

    r3 = (
        await client.post(
            "/api/v1/chat", json={**session, "message": "grace@example.com, 11am that day"}
        )
    ).json()
    assert r3["booking"]["email"] == "grace@example.com"
    assert r3["pending_booking"] is None
    assert "booked" in r3["answer"]

    bookings = (await client.get("/api/v1/bookings")).json()
    assert len(bookings) == 1 and bookings[0]["name"] == "Grace Hopper"


async def test_cancel_booking(client: AsyncClient, fake_llm: FakeLLM) -> None:
    fake_llm.queue(
        decision(Intent.BOOK_INTERVIEW, "", name="Alan"),
        decision(Intent.CANCEL_BOOKING, ""),
    )
    await client.post("/api/v1/chat", json={"session_id": "c", "message": "book, I'm Alan"})
    r = (
        await client.post("/api/v1/chat", json={"session_id": "c", "message": "never mind"})
    ).json()
    assert "cancelled" in r["answer"]
    assert r["pending_booking"] is None
