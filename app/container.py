"""Application-scoped resources (connection pools, models, clients), built once at startup."""

from dataclasses import dataclass

from qdrant_client import AsyncQdrantClient
from redis.asyncio import Redis
from sqlalchemy.ext.asyncio import AsyncEngine, AsyncSession, async_sessionmaker

from app.core.config import Settings
from app.db.session import create_engine, create_session_factory, init_db
from app.services.embedding import Embedder, FastEmbedEmbedder
from app.services.llm import GeminiLLMClient, LLMClient
from app.services.memory import BookingStateStore, ChatMemory
from app.services.vector_store import QdrantVectorStore


@dataclass
class Container:
    settings: Settings
    engine: AsyncEngine
    session_factory: async_sessionmaker[AsyncSession]
    redis: "Redis"
    qdrant: AsyncQdrantClient
    embedder: Embedder
    vector_store: QdrantVectorStore
    llm: LLMClient
    chat_memory: ChatMemory
    booking_state: BookingStateStore

    @classmethod
    async def create(
        cls,
        settings: Settings,
        *,
        redis: "Redis | None" = None,
        qdrant: AsyncQdrantClient | None = None,
        embedder: Embedder | None = None,
        llm: LLMClient | None = None,
    ) -> "Container":
        """Build real dependencies; any of them can be injected (e.g. fakes in tests)."""
        engine = create_engine(settings.database_url)
        await init_db(engine)

        redis = redis or Redis.from_url(settings.redis_url, decode_responses=True)
        qdrant = qdrant or AsyncQdrantClient(
            url=settings.qdrant_url,
            api_key=settings.qdrant_api_key.get_secret_value() if settings.qdrant_api_key else None,
        )
        embedder = embedder or FastEmbedEmbedder(
            settings.embedding_model, batch_size=settings.embedding_batch_size
        )
        vector_store = QdrantVectorStore(qdrant, settings.qdrant_collection, embedder.dimension)
        await vector_store.ensure_collection()

        llm = llm or GeminiLLMClient(
            api_key=settings.gemini_api_key.get_secret_value() if settings.gemini_api_key else None,
            model=settings.llm_model,
            max_output_tokens=settings.llm_max_output_tokens,
        )
        return cls(
            settings=settings,
            engine=engine,
            session_factory=create_session_factory(engine),
            redis=redis,
            qdrant=qdrant,
            embedder=embedder,
            vector_store=vector_store,
            llm=llm,
            chat_memory=ChatMemory(
                redis,
                max_turns=settings.chat_history_max_turns,
                ttl_seconds=settings.chat_ttl_seconds,
            ),
            booking_state=BookingStateStore(redis, ttl_seconds=settings.chat_ttl_seconds),
        )

    async def close(self) -> None:
        await self.redis.aclose()
        await self.qdrant.close()
        await self.engine.dispose()
