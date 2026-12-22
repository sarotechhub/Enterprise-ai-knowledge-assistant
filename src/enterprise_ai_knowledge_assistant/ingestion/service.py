"""End-to-end ingestion orchestration with SHA256 dedup, incremental indexing, and re-index."""

from __future__ import annotations

import hashlib
import time
import uuid
from pathlib import Path
from typing import Any

from enterprise_ai_knowledge_assistant.config import Settings
from enterprise_ai_knowledge_assistant.ingestion.chunker import DocumentChunker
from enterprise_ai_knowledge_assistant.ingestion.loaders import load_document_bytes
from enterprise_ai_knowledge_assistant.ingestion.registry import DocumentRegistry
from enterprise_ai_knowledge_assistant.logging_config import get_logger
from enterprise_ai_knowledge_assistant.metrics import MetricsCollector
from enterprise_ai_knowledge_assistant.schemas import (
    DeleteDocumentResponse,
    DocumentRecord,
    IngestionResponse,
    utc_now_iso,
)
from enterprise_ai_knowledge_assistant.security import validate_upload
from enterprise_ai_knowledge_assistant.vectorstore.chroma_store import ChromaVectorStore

logger = get_logger(__name__)


def compute_sha256(content: bytes) -> str:
    """Compute hex SHA256 digest for exact content deduplication."""
    return hashlib.sha256(content).hexdigest()


def make_doc_id(filename: str) -> str:
    """Generate a stable-format document ID safe for paths and ChromaDB filters."""
    stem = Path(filename).stem.lower().replace(" ", "-")[:32]
    return f"doc-{stem}-{uuid.uuid4().hex[:8]}"


class IngestionService:
    """Manages ingestion, deduplication, incremental updates, deletion, and re-indexing."""

    def __init__(
        self,
        *,
        settings: Settings,
        registry: DocumentRegistry,
        vector_store: ChromaVectorStore,
        metrics: MetricsCollector,
    ) -> None:
        self._settings = settings
        self._registry = registry
        self._vector_store = vector_store
        self._metrics = metrics
        self._chunker = DocumentChunker(
            chunk_size=settings.chunk_size,
            chunk_overlap=settings.chunk_overlap,
        )
        self._settings.uploads_dir.mkdir(parents=True, exist_ok=True)

    def ingest_bytes(
        self,
        *,
        filename: str,
        content: bytes,
        metadata: dict[str, Any] | None = None,
        force_reindex: bool = False,
    ) -> IngestionResponse:
        """Ingest a document with validation, SHA256 deduplication, and incremental indexing."""
        start = time.perf_counter()
        safe_name, ext = validate_upload(
            filename=filename,
            content=content,
            allowed_extensions=self._settings.allowed_extension_set,
            max_size_bytes=self._settings.max_upload_size_bytes,
        )
        digest = compute_sha256(content)
        user_meta = dict(metadata or {})

        # 1. Exact SHA256 duplicate check (only skip if indexed with the same embedding model)
        existing_hash = self._registry.find_by_sha256(digest)
        same_embedding = existing_hash is not None and (
            existing_hash.embedding_provider == self._vector_store.embedding_provider_name
            and existing_hash.embedding_model == self._vector_store.embedding_model_name
        )
        if existing_hash and same_embedding and not force_reindex:
            elapsed = (time.perf_counter() - start) * 1000
            self._metrics.record_ingestion(latency_ms=elapsed, status="skipped_duplicate")
            logger.info(
                "ingestion_skipped_duplicate",
                filename=safe_name,
                existing_doc_id=existing_hash.doc_id,
                sha256=digest[:12],
                latency_ms=round(elapsed, 2),
            )
            return IngestionResponse(
                status="skipped_duplicate",
                doc_id=existing_hash.doc_id,
                filename=existing_hash.filename,
                sha256=digest,
                chunk_count=existing_hash.chunk_count,
                message="Identical document content (SHA256 match) is already indexed.",
                latency_ms=round(elapsed, 2),
                metadata=existing_hash.metadata,
            )

        # 2. Incremental update if same filename exists with new content (or force_reindex)
        existing_by_name = existing_hash or self._registry.find_by_filename(safe_name)
        is_reindex = existing_by_name is not None
        doc_id = existing_by_name.doc_id if existing_by_name else make_doc_id(safe_name)

        if existing_by_name:
            self._vector_store.delete_document(existing_by_name.doc_id)

        # 3. Parse, chunk, and persist copy for future re-indexing
        raw_docs = load_document_bytes(safe_name, content, ext)
        base_meta = {
            "department": str(user_meta.get("department", "general")),
            "category": str(user_meta.get("category", "knowledge")),
            "author": str(user_meta.get("author", "unknown")),
            "version": str(user_meta.get("version", "1.0")),
            **{k: v for k, v in user_meta.items() if k not in {"doc_id", "sha256", "filename"}},
        }
        chunks = self._chunker.split_documents(
            raw_docs,
            doc_id=doc_id,
            sha256=digest,
            filename=safe_name,
            file_type=ext,
            base_metadata=base_meta,
        )

        # Store raw file so `/documents/{doc_id}/reindex` works even after config changes
        stored_path = self._settings.uploads_dir / f"{doc_id}{ext}"
        stored_path.write_bytes(content)

        # 4. Index chunks into ChromaDB
        self._vector_store.add_documents(chunks)

        # 5. Update document registry
        now = utc_now_iso()
        record = DocumentRecord(
            doc_id=doc_id,
            filename=safe_name,
            sha256=digest,
            file_type=ext,
            size_bytes=len(content),
            chunk_count=len(chunks),
            embedding_provider=self._vector_store.embedding_provider_name,
            embedding_model=self._vector_store.embedding_model_name,
            metadata=base_meta,
            indexed_at=existing_by_name.indexed_at if existing_by_name else now,
            updated_at=now,
            stored_path=str(stored_path),
        )
        self._registry.upsert(record)

        status = "reindexed" if is_reindex else "indexed"
        elapsed = (time.perf_counter() - start) * 1000
        self._metrics.record_ingestion(latency_ms=elapsed, status=status)
        logger.info(
            "ingestion_completed",
            status=status,
            doc_id=doc_id,
            filename=safe_name,
            sha256=digest[:12],
            chunk_count=len(chunks),
            latency_ms=round(elapsed, 2),
        )
        return IngestionResponse(
            status=status,
            doc_id=doc_id,
            filename=safe_name,
            sha256=digest,
            chunk_count=len(chunks),
            message=(
                f"Document {status} successfully with {len(chunks)} chunks."
            ),
            latency_ms=round(elapsed, 2),
            metadata=base_meta,
        )

    def reindex_document(
        self,
        doc_id: str,
        *,
        chunk_size: int | None = None,
        chunk_overlap: int | None = None,
    ) -> IngestionResponse:
        """Re-chunk and re-embed an already stored document by ``doc_id``."""
        record = self._registry.get(doc_id)
        if record is None:
            raise KeyError(f"Document '{doc_id}' not found.")
        if not record.stored_path or not Path(record.stored_path).exists():
            raise FileNotFoundError(
                f"Stored source file for document '{doc_id}' is unavailable for re-indexing."
            )

        start = time.perf_counter()
        content = Path(record.stored_path).read_bytes()
        self._vector_store.delete_document(doc_id)

        chunker = (
            DocumentChunker(
                chunk_size=chunk_size or self._settings.chunk_size,
                chunk_overlap=chunk_overlap
                if chunk_overlap is not None
                else self._settings.chunk_overlap,
            )
            if (chunk_size is not None or chunk_overlap is not None)
            else self._chunker
        )
        raw_docs = load_document_bytes(record.filename, content, record.file_type)
        chunks = chunker.split_documents(
            raw_docs,
            doc_id=doc_id,
            sha256=record.sha256,
            filename=record.filename,
            file_type=record.file_type,
            base_metadata=record.metadata,
        )
        self._vector_store.add_documents(chunks)

        updated = record.model_copy(
            update={
                "chunk_count": len(chunks),
                "embedding_provider": self._vector_store.embedding_provider_name,
                "embedding_model": self._vector_store.embedding_model_name,
                "updated_at": utc_now_iso(),
            }
        )
        self._registry.upsert(updated)

        elapsed = (time.perf_counter() - start) * 1000
        self._metrics.record_ingestion(latency_ms=elapsed, status="reindexed")
        return IngestionResponse(
            status="reindexed",
            doc_id=doc_id,
            filename=record.filename,
            sha256=record.sha256,
            chunk_count=len(chunks),
            message=f"Document '{doc_id}' re-indexed with {len(chunks)} chunks.",
            latency_ms=round(elapsed, 2),
            metadata=record.metadata,
        )

    def list_documents(self) -> list[DocumentRecord]:
        return self._registry.list_all()

    def delete_document(self, doc_id: str) -> DeleteDocumentResponse:
        record = self._registry.delete(doc_id)
        if record is None:
            raise KeyError(f"Document '{doc_id}' not found.")
        deleted_chunks = self._vector_store.delete_document(doc_id)
        if record.stored_path:
            path = Path(record.stored_path)
            if path.exists():
                path.unlink()
        self._metrics.record_deletion()
        logger.info("document_deleted", doc_id=doc_id, deleted_chunks=deleted_chunks)
        return DeleteDocumentResponse(
            status="deleted",
            doc_id=doc_id,
            deleted_chunks=deleted_chunks,
        )
