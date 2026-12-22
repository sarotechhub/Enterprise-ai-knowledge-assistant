"""Pydantic v2 domain models and API request/response schemas."""

from __future__ import annotations

from datetime import UTC, datetime
from typing import Any, Literal

from pydantic import BaseModel, Field


def utc_now_iso() -> str:
    return datetime.now(UTC).isoformat()


class DocumentMetadata(BaseModel):
    """Structured metadata attached to ingested documents and chunks."""

    source: str
    doc_id: str
    sha256: str
    file_type: str
    department: str = "general"
    category: str = "knowledge"
    author: str | None = None
    version: str = "1.0"
    tags: list[str] = Field(default_factory=list)
    extra: dict[str, Any] = Field(default_factory=dict)


class DocumentRecord(BaseModel):
    """Persistent registry entry for an indexed document."""

    doc_id: str
    filename: str
    sha256: str
    file_type: str
    size_bytes: int
    chunk_count: int
    embedding_provider: str
    embedding_model: str
    metadata: dict[str, Any] = Field(default_factory=dict)
    indexed_at: str = Field(default_factory=utc_now_iso)
    updated_at: str = Field(default_factory=utc_now_iso)
    stored_path: str | None = None


class IngestionResponse(BaseModel):
    """API response for document ingestion or re-indexing."""

    status: Literal["indexed", "reindexed", "skipped_duplicate"]
    doc_id: str
    filename: str
    sha256: str
    chunk_count: int
    message: str
    latency_ms: float
    metadata: dict[str, Any] = Field(default_factory=dict)


class DocumentListResponse(BaseModel):
    """API response listing indexed documents."""

    total: int
    documents: list[DocumentRecord]


class DeleteDocumentResponse(BaseModel):
    """API response after deleting a document and its vectors."""

    status: Literal["deleted"]
    doc_id: str
    deleted_chunks: int


class SourceCitation(BaseModel):
    """Source attribution returned with every grounded RAG answer."""

    citation_id: int
    doc_id: str
    chunk_id: str
    filename: str
    page: int | None = None
    section: str | None = None
    score: float
    snippet: str
    metadata: dict[str, Any] = Field(default_factory=dict)


class TokenUsage(BaseModel):
    """Token consumption for an LLM generation call."""

    prompt_tokens: int = 0
    completion_tokens: int = 0
    total_tokens: int = 0
    estimated: bool = False


class QueryRequest(BaseModel):
    """API request payload for RAG question answering."""

    question: str = Field(..., min_length=2, max_length=4000)
    conversation_id: str | None = Field(default=None, max_length=128)
    filters: dict[str, str | int | float | bool] = Field(default_factory=dict)
    top_k: int | None = Field(default=None, ge=1, le=20)
    min_score: float | None = Field(default=None, ge=0.0, le=1.0)


class QueryResponse(BaseModel):
    """API response payload for RAG question answering."""

    answer: str
    conversation_id: str
    citations: list[SourceCitation] = Field(default_factory=list)
    grounded: bool
    refused: bool
    refusal_reason: str | None = None
    injection_detected: bool = False
    injection_signals: list[str] = Field(default_factory=list)
    token_usage: TokenUsage = Field(default_factory=TokenUsage)
    retrieval_latency_ms: float = 0.0
    generation_latency_ms: float = 0.0
    total_latency_ms: float = 0.0
    llm_provider: str
    llm_model: str
    embedding_provider: str
    embedding_model: str
    request_id: str


class HealthResponse(BaseModel):
    """API health check response."""

    status: Literal["healthy", "degraded"]
    app_name: str
    version: str
    environment: str
    embedding_provider: str
    embedding_model: str
    llm_provider: str
    llm_model: str
    indexed_documents: int
    indexed_chunks: int
    chroma_status: str
    timestamp: str = Field(default_factory=utc_now_iso)


class MetricsResponse(BaseModel):
    """Operational telemetry snapshot."""

    metrics: dict[str, Any]
    indexed_documents: int
    indexed_chunks: int
    active_conversations: int
