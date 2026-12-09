"""Redis-backed conversation memory and booking state."""

from redis.asyncio import Redis

from app.schemas.booking import BookingDraft
from app.schemas.chat import ChatTurn


class ChatMemory:
    """Stores each session's messages in a capped Redis list with a sliding TTL.

    Key: ``chat:{session_id}:messages`` -> list of JSON-encoded :class:`ChatTurn`.
    """

    def __init__(self, redis: "Redis", *, max_turns: int, ttl_seconds: int) -> None:
        self._redis = redis
        self._max_messages = max_turns * 2  # one turn = user message + assistant reply
        self._ttl = ttl_seconds

    @staticmethod
    def _key(session_id: str) -> str:
        return f"chat:{session_id}:messages"

    async def get_history(self, session_id: str) -> list[ChatTurn]:
        raw = await self._redis.lrange(self._key(session_id), -self._max_messages, -1)
        return [ChatTurn.model_validate_json(item) for item in raw]

    async def append_exchange(self, session_id: str, user_message: str, reply: str) -> None:
        key = self._key(session_id)
        user = ChatTurn(role="user", content=user_message).model_dump_json()
        assistant = ChatTurn(role="assistant", content=reply).model_dump_json()
        async with self._redis.pipeline(transaction=True) as pipe:
            pipe.rpush(key, user, assistant)
            pipe.ltrim(key, -self._max_messages, -1)
            pipe.expire(key, self._ttl)
            await pipe.execute()

    async def clear(self, session_id: str) -> None:
        await self._redis.delete(self._key(session_id))


class BookingStateStore:
    """Holds the in-progress booking draft for a session. Key: ``booking:{session_id}``."""

    def __init__(self, redis: "Redis", *, ttl_seconds: int) -> None:
        self._redis = redis
        self._ttl = ttl_seconds

    @staticmethod
    def _key(session_id: str) -> str:
        return f"booking:{session_id}"

    async def get(self, session_id: str) -> BookingDraft | None:
        raw = await self._redis.get(self._key(session_id))
        return BookingDraft.model_validate_json(raw) if raw else None

    async def save(self, session_id: str, draft: BookingDraft) -> None:
        await self._redis.set(self._key(session_id), draft.model_dump_json(), ex=self._ttl)

    async def clear(self, session_id: str) -> None:
        await self._redis.delete(self._key(session_id))
