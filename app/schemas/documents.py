"""Request/response models for the document ingestion API."""

from enum import StrEnum

from pydantic import BaseModel, ConfigDict

from app.schemas.common import UTCDateTime


class ChunkStrategy(StrEnum):
    """Selectable chunking strategies."""

    FIXED = "fixed"
    """Fixed-size character windows with overlap."""
    RECURSIVE = "recursive"
    """Structure-aware: splits on paragraphs, then lines, then sentences, then words."""


class DocumentRead(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: str
    filename: str
    file_type: str
    size_bytes: int
    chunk_strategy: ChunkStrategy
    chunk_count: int
    char_count: int
    created_at: UTCDateTime
