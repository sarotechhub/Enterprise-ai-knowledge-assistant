"""REST API routes for ingestion, querying, document lifecycle, health, and metrics."""

from __future__ import annotations

import json
from typing import Any

from fastapi import (
    APIRouter,
    Depends,
    File,
    Form,
    HTTPException,
    Query,
    Request,
    UploadFile,
    status,
)

from enterprise_ai_knowledge_assistant import __version__
from enterprise_ai_knowledge_assistant.api.dependencies import (
    AppContainer,
    get_container,
    verify_api_key,
)
from enterprise_ai_knowledge_assistant.ingestion.loaders import DocumentLoadError
from enterprise_ai_knowledge_assistant.schemas import (
    DeleteDocumentResponse,
    DocumentListResponse,
    HealthResponse,
    IngestionResponse,
    MetricsResponse,
    QueryRequest,
    QueryResponse,
)
from enterprise_ai_knowledge_assistant.security import SecurityValidationError

router = APIRouter()


def _build_health(container: AppContainer) -> HealthResponse:
    chroma_status = container.vector_store.health_check()
    overall = "healthy" if chroma_status == "ok" else "degraded"
    return HealthResponse(
        status=overall,
        app_name=container.settings.app_name,
        version=__version__,
        environment=container.settings.app_env,
        embedding_provider=container.vector_store.embedding_provider_name,
        embedding_model=container.vector_store.embedding_model_name,
        llm_provider=container.llm_provider.provider_name,
        llm_model=container.llm_provider.model_name,
        indexed_documents=container.registry.count(),
        indexed_chunks=container.vector_store.count(),
        chroma_status=chroma_status,
    )


@router.get("/health", response_model=HealthResponse, tags=["health"])
def health_root(container: AppContainer = Depends(get_container)) -> HealthResponse:
    """Liveness and readiness check (root path for container orchestrators)."""
    return _build_health(container)


@router.get("/api/v1/health", response_model=HealthResponse, tags=["health"])
def health_v1(container: AppContainer = Depends(get_container)) -> HealthResponse:
    """Versioned health check endpoint."""
    return _build_health(container)


@router.post(
    "/api/v1/documents/ingest",
    response_model=IngestionResponse,
    status_code=status.HTTP_200_OK,
    dependencies=[Depends(verify_api_key)],
    tags=["documents"],
)
async def ingest_document(
    file: UploadFile = File(...),
    metadata_json: str = Form(default="{}"),
    force_reindex: bool = Form(default=False),
    container: AppContainer = Depends(get_container),
) -> IngestionResponse:
    """Upload and index a PDF, DOCX, TXT, or Markdown document with SHA256 deduplication."""
    try:
        metadata: dict[str, Any] = json.loads(metadata_json) if metadata_json.strip() else {}
        if not isinstance(metadata, dict):
            raise ValueError("metadata_json must decode to a JSON object.")
    except (json.JSONDecodeError, ValueError) as exc:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"Invalid metadata_json: {exc}",
        ) from exc

    content = await file.read()
    try:
        return container.ingestion_service.ingest_bytes(
            filename=file.filename or "upload.txt",
            content=content,
            metadata=metadata,
            force_reindex=force_reindex,
        )
    except SecurityValidationError as exc:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)) from exc
    except DocumentLoadError as exc:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY, detail=str(exc)
        ) from exc


@router.get(
    "/api/v1/documents",
    response_model=DocumentListResponse,
    dependencies=[Depends(verify_api_key)],
    tags=["documents"],
)
def list_documents(container: AppContainer = Depends(get_container)) -> DocumentListResponse:
    """List all indexed documents and their metadata."""
    docs = container.ingestion_service.list_documents()
    return DocumentListResponse(total=len(docs), documents=docs)


@router.post(
    "/api/v1/documents/{doc_id}/reindex",
    response_model=IngestionResponse,
    dependencies=[Depends(verify_api_key)],
    tags=["documents"],
)
def reindex_document(
    doc_id: str,
    chunk_size: int | None = Query(default=None, ge=100, le=4000),
    chunk_overlap: int | None = Query(default=None, ge=0, le=1000),
    container: AppContainer = Depends(get_container),
) -> IngestionResponse:
    """Re-chunk and re-embed an existing stored document."""
    try:
        return container.ingestion_service.reindex_document(
            doc_id,
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
        )
    except KeyError as exc:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=str(exc)) from exc
    except FileNotFoundError as exc:
        raise HTTPException(status_code=status.HTTP_409_CONFLICT, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)) from exc


@router.delete(
    "/api/v1/documents/{doc_id}",
    response_model=DeleteDocumentResponse,
    dependencies=[Depends(verify_api_key)],
    tags=["documents"],
)
def delete_document(
    doc_id: str,
    container: AppContainer = Depends(get_container),
) -> DeleteDocumentResponse:
    """Delete a document from both the registry and the persistent ChromaDB collection."""
    try:
        return container.ingestion_service.delete_document(doc_id)
    except KeyError as exc:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=str(exc)) from exc


@router.post(
    "/api/v1/query",
    response_model=QueryResponse,
    dependencies=[Depends(verify_api_key)],
    tags=["rag"],
)
def query_knowledge_base(
    payload: QueryRequest,
    request: Request,
    container: AppContainer = Depends(get_container),
) -> QueryResponse:
    """Run guarded semantic search and grounded RAG answer synthesis with citations."""
    req_id = getattr(request.state, "request_id", None)
    try:
        return container.rag_service.answer(payload, request_id=req_id)
    except SecurityValidationError as exc:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)) from exc


@router.delete(
    "/api/v1/conversations/{conversation_id}",
    dependencies=[Depends(verify_api_key)],
    tags=["rag"],
)
def clear_conversation(
    conversation_id: str,
    container: AppContainer = Depends(get_container),
) -> dict[str, Any]:
    """Clear conversational memory for a given ``conversation_id``."""
    cleared = container.memory.clear(conversation_id)
    return {"conversation_id": conversation_id, "cleared": cleared}


@router.get(
    "/api/v1/metrics",
    response_model=MetricsResponse,
    dependencies=[Depends(verify_api_key)],
    tags=["observability"],
)
def get_metrics(container: AppContainer = Depends(get_container)) -> MetricsResponse:
    """Return operational latency, token consumption, and safety metrics."""
    return MetricsResponse(
        metrics=container.metrics.snapshot(),
        indexed_documents=container.registry.count(),
        indexed_chunks=container.vector_store.count(),
        active_conversations=container.memory.active_count(),
    )
