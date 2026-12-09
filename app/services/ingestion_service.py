"""Document ingestion pipeline: extract -> chunk -> embed -> index -> record metadata."""

import asyncio
import logging
import uuid
from collections.abc import Sequence

from app.core.exceptions import EmptyDocumentError, FileTooLargeError, NotFoundError
from app.db.models import Document
from app.db.repositories import DocumentRepository
from app.schemas.documents import ChunkStrategy
from app.services.chunking import get_chunker
from app.services.embedding import Embedder
from app.services.text_extraction import extract_text, get_file_type
from app.services.vector_store import QdrantVectorStore

logger = logging.getLogger(__name__)


class IngestionService:
    def __init__(
        self,
        *,
        repository: DocumentRepository,
        embedder: Embedder,
        vector_store: QdrantVectorStore,
        chunk_size: int,
        chunk_overlap: int,
        max_upload_bytes: int,
    ) -> None:
        self._repository = repository
        self._embedder = embedder
        self._vector_store = vector_store
        self._chunk_size = chunk_size
        self._chunk_overlap = chunk_overlap
        self._max_upload_bytes = max_upload_bytes

    async def ingest(self, *, filename: str, content: bytes, strategy: ChunkStrategy) -> Document:
        file_type = get_file_type(filename)
        if len(content) > self._max_upload_bytes:
            raise FileTooLargeError(
                f"File exceeds the {self._max_upload_bytes // (1024 * 1024)} MB limit."
            )

        # PDF parsing is CPU-bound; keep it off the event loop.
        text = await asyncio.to_thread(extract_text, file_type, content)
        chunks = get_chunker(strategy, self._chunk_size, self._chunk_overlap).split(text)
        if not chunks:
            raise EmptyDocumentError("Document produced no chunks.")

        document_id = str(uuid.uuid4())
        vectors = await self._embedder.embed_documents(chunks)
        await self._vector_store.upsert_chunks(
            document_id=document_id, filename=filename, chunks=chunks, vectors=vectors
        )
        try:
            document = await self._repository.add(
                Document(
                    id=document_id,
                    filename=filename,
                    file_type=file_type,
                    size_bytes=len(content),
                    chunk_strategy=strategy.value,
                    chunk_count=len(chunks),
                    char_count=len(text),
                )
            )
        except Exception:
            # Keep the vector store and the metadata DB consistent.
            await self._vector_store.delete_document(document_id)
            raise

        logger.info(
            "Ingested %s (id=%s, strategy=%s, chunks=%d)",
            filename,
            document_id,
            strategy.value,
            len(chunks),
        )
        return document

    async def list_documents(self, *, limit: int, offset: int) -> Sequence[Document]:
        return await self._repository.list(limit=limit, offset=offset)

    async def get_document(self, document_id: str) -> Document:
        document = await self._repository.get(document_id)
        if document is None:
            raise NotFoundError(f"Document '{document_id}' not found.")
        return document

    async def delete_document(self, document_id: str) -> None:
        document = await self.get_document(document_id)
        await self._vector_store.delete_document(document_id)
        await self._repository.delete(document)
