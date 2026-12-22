"""In-process client matching ``KnowledgeAPIClient`` for single-process Streamlit Cloud deploys."""

from __future__ import annotations

from typing import Any

from enterprise_ai_knowledge_assistant import __version__
from enterprise_ai_knowledge_assistant.api.dependencies import AppContainer
from enterprise_ai_knowledge_assistant.schemas import QueryRequest


class InProcessKnowledgeClient:
    """Calls ``AppContainer`` directly inside Streamlit without an HTTP hop to FastAPI."""

    def __init__(self, container: AppContainer) -> None:
        self._container = container

    def health(self) -> dict[str, Any]:
        chroma_status = self._container.vector_store.health_check()
        overall = "healthy" if chroma_status == "ok" else "degraded"
        return {
            "status": overall,
            "app_name": self._container.settings.app_name,
            "version": __version__,
            "environment": self._container.settings.app_env,
            "embedding_provider": self._container.vector_store.embedding_provider_name,
            "embedding_model": self._container.vector_store.embedding_model_name,
            "llm_provider": self._container.llm_provider.provider_name,
            "llm_model": self._container.llm_provider.model_name,
            "indexed_documents": self._container.registry.count(),
            "indexed_chunks": self._container.vector_store.count(),
            "chroma_status": chroma_status,
        }

    def list_documents(self) -> dict[str, Any]:
        docs = self._container.ingestion_service.list_documents()
        return {
            "total": len(docs),
            "documents": [doc.model_dump(mode="json") for doc in docs],
        }

    def ingest_document(
        self,
        *,
        filename: str,
        content: bytes,
        metadata: dict[str, Any],
        force_reindex: bool = False,
    ) -> dict[str, Any]:
        res = self._container.ingestion_service.ingest_bytes(
            filename=filename,
            content=content,
            metadata=metadata,
            force_reindex=force_reindex,
        )
        return res.model_dump(mode="json")

    def delete_document(self, doc_id: str) -> dict[str, Any]:
        res = self._container.ingestion_service.delete_document(doc_id)
        return res.model_dump(mode="json")

    def reindex_document(self, doc_id: str) -> dict[str, Any]:
        res = self._container.ingestion_service.reindex_document(doc_id)
        return res.model_dump(mode="json")

    def query(
        self,
        *,
        question: str,
        conversation_id: str,
        filters: dict[str, Any] | None = None,
        top_k: int | None = None,
    ) -> dict[str, Any]:
        req = QueryRequest(
            question=question,
            conversation_id=conversation_id,
            filters=filters or {},
            top_k=top_k,
        )
        res = self._container.rag_service.answer(req)
        return res.model_dump(mode="json")

    def clear_conversation(self, conversation_id: str) -> dict[str, Any]:
        cleared = self._container.memory.clear(conversation_id)
        return {"conversation_id": conversation_id, "cleared": cleared}

    def metrics(self) -> dict[str, Any]:
        return {
            "metrics": self._container.metrics.snapshot(),
            "indexed_documents": self._container.registry.count(),
            "indexed_chunks": self._container.vector_store.count(),
            "active_conversations": self._container.memory.active_count(),
        }
