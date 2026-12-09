"""Document Ingestion API."""

from typing import Annotated

from fastapi import APIRouter, File, Form, Query, Response, UploadFile, status

from app.api.deps import IngestionServiceDep
from app.core.exceptions import UnsupportedFileTypeError
from app.schemas.documents import ChunkStrategy, DocumentRead

router = APIRouter(prefix="/documents", tags=["documents"])


@router.post(
    "",
    response_model=DocumentRead,
    status_code=status.HTTP_201_CREATED,
    summary="Upload a .pdf or .txt file and index it for retrieval",
)
async def upload_document(
    service: IngestionServiceDep,
    file: Annotated[UploadFile, File(description="A .pdf or .txt file.")],
    chunk_strategy: Annotated[
        ChunkStrategy, Form(description="'fixed' (size+overlap) or 'recursive' (structure-aware).")
    ] = ChunkStrategy.RECURSIVE,
) -> DocumentRead:
    if not file.filename:
        raise UnsupportedFileTypeError("Uploaded file has no filename.")
    content = await file.read()
    document = await service.ingest(
        filename=file.filename, content=content, strategy=chunk_strategy
    )
    return DocumentRead.model_validate(document)


@router.get("", response_model=list[DocumentRead], summary="List ingested documents")
async def list_documents(
    service: IngestionServiceDep,
    limit: Annotated[int, Query(ge=1, le=500)] = 100,
    offset: Annotated[int, Query(ge=0)] = 0,
) -> list[DocumentRead]:
    documents = await service.list_documents(limit=limit, offset=offset)
    return [DocumentRead.model_validate(d) for d in documents]


@router.get("/{document_id}", response_model=DocumentRead, summary="Get document metadata")
async def get_document(document_id: str, service: IngestionServiceDep) -> DocumentRead:
    return DocumentRead.model_validate(await service.get_document(document_id))


@router.delete(
    "/{document_id}",
    status_code=status.HTTP_204_NO_CONTENT,
    summary="Delete a document and its vectors",
)
async def delete_document(document_id: str, service: IngestionServiceDep) -> Response:
    await service.delete_document(document_id)
    return Response(status_code=status.HTTP_204_NO_CONTENT)
