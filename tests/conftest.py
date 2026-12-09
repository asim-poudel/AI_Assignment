from collections.abc import AsyncIterator
from pathlib import Path

import pytest
from fakeredis import FakeAsyncRedis
from httpx import ASGITransport, AsyncClient
from qdrant_client import AsyncQdrantClient

from app.container import Container
from app.core.config import Settings
from app.main import create_app
from tests.fakes import FakeEmbedder, FakeLLM


@pytest.fixture
def settings(tmp_path: Path) -> Settings:
    return Settings(
        _env_file=None,
        database_url=f"sqlite+aiosqlite:///{tmp_path.as_posix()}/test.db",
        chunk_size=200,
        chunk_overlap=20,
        retrieval_score_threshold=0.1,
    )


@pytest.fixture
def fake_llm() -> FakeLLM:
    return FakeLLM()


@pytest.fixture
async def client(settings: Settings, fake_llm: FakeLLM) -> AsyncIterator[AsyncClient]:
    async def factory(s: Settings) -> Container:
        return await Container.create(
            s,
            redis=FakeAsyncRedis(decode_responses=True),
            qdrant=AsyncQdrantClient(location=":memory:"),
            embedder=FakeEmbedder(),
            llm=fake_llm,
        )

    app = create_app(settings, container_factory=factory)
    async with (
        app.router.lifespan_context(app),
        AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as http,
    ):
        yield http
