"""Application settings loaded from environment variables (and an optional ``.env`` file)."""

from functools import lru_cache
from typing import Self

from pydantic import Field, SecretStr, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Typed runtime configuration. Every field can be overridden by an env var of the same name."""

    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8", extra="ignore")

    # --- Application -------------------------------------------------------------------------
    app_name: str = "RAG Interview Assistant"
    api_prefix: str = "/api/v1"
    log_level: str = "INFO"

    # --- Storage -----------------------------------------------------------------------------
    database_url: str = "sqlite+aiosqlite:///./data/app.db"
    redis_url: str = "redis://localhost:6379/0"
    qdrant_url: str = "http://localhost:6333"
    qdrant_api_key: SecretStr | None = None
    qdrant_collection: str = "documents"

    # --- Embeddings --------------------------------------------------------------------------
    embedding_model: str = "BAAI/bge-small-en-v1.5"
    embedding_batch_size: int = Field(default=64, gt=0)

    # --- LLM (Google Gemini) ------------------------------------------------------------------
    gemini_api_key: SecretStr | None = None
    llm_model: str = "gemini-3.6-flash"
    # Gemini's thinking tokens count against this limit, so keep it generous.
    llm_max_output_tokens: int = Field(default=8192, gt=0)

    # --- Ingestion ---------------------------------------------------------------------------
    max_upload_size_mb: int = Field(default=10, gt=0)
    chunk_size: int = Field(default=800, gt=50)
    chunk_overlap: int = Field(default=120, ge=0)

    # --- Retrieval & memory ------------------------------------------------------------------
    retrieval_top_k: int = Field(default=5, gt=0)
    retrieval_score_threshold: float = Field(default=0.3, ge=0.0, le=1.0)
    chat_history_max_turns: int = Field(default=10, gt=0)
    chat_ttl_seconds: int = Field(default=60 * 60 * 24, gt=0)

    @model_validator(mode="after")
    def _check_chunking(self) -> Self:
        if self.chunk_overlap >= self.chunk_size:
            raise ValueError("CHUNK_OVERLAP must be smaller than CHUNK_SIZE")
        return self

    @property
    def max_upload_size_bytes(self) -> int:
        return self.max_upload_size_mb * 1024 * 1024


@lru_cache
def get_settings() -> Settings:
    """Return a process-wide cached ``Settings`` instance."""
    return Settings()
