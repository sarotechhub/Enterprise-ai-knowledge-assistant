"""Dependency container and optional API key guard for FastAPI."""

from __future__ import annotations

import secrets
from dataclasses import dataclass

from fastapi import Depends, Header, HTTPException, Request, status

from enterprise_ai_knowledge_assistant.config import Settings
from enterprise_ai_knowledge_assistant.ingestion.registry import DocumentRegistry
from enterprise_ai_knowledge_assistant.ingestion.service import IngestionService
from enterprise_ai_knowledge_assistant.metrics import MetricsCollector
from enterprise_ai_knowledge_assistant.providers.base import BaseLLMProvider
from enterprise_ai_knowledge_assistant.providers.embeddings import create_embedding_backend
from enterprise_ai_knowledge_assistant.providers.llm import create_llm_provider
from enterprise_ai_knowledge_assistant.rag.memory import ConversationMemoryStore
from enterprise_ai_knowledge_assistant.rag.service import RAGService
from enterprise_ai_knowledge_assistant.vectorstore.chroma_store import ChromaVectorStore


@dataclass
class AppContainer:
    """Holds singleton service instances wired to the active ``Settings``."""

    settings: Settings
    metrics: MetricsCollector
    registry: DocumentRegistry
    vector_store: ChromaVectorStore
    llm_provider: BaseLLMProvider
    memory: ConversationMemoryStore
    ingestion_service: IngestionService
    rag_service: RAGService


def build_container(settings: Settings) -> AppContainer:
    """Compose the full application dependency graph from typed settings."""
    settings.validate_provider_requirements()
    settings.ensure_directories()

    metrics = MetricsCollector()
    registry = DocumentRegistry(settings.registry_path)
    embedding_backend = create_embedding_backend(settings)
    vector_store = ChromaVectorStore(
        persist_dir=settings.chroma_persist_dir,
        collection_name=settings.chroma_collection_name,
        embedding_backend=embedding_backend,
    )
    llm_provider = create_llm_provider(settings)
    memory = ConversationMemoryStore(max_turns=settings.conversation_max_turns)
    ingestion_service = IngestionService(
        settings=settings,
        registry=registry,
        vector_store=vector_store,
        metrics=metrics,
    )
    rag_service = RAGService(
        settings=settings,
        vector_store=vector_store,
        llm_provider=llm_provider,
        memory=memory,
        metrics=metrics,
    )
    return AppContainer(
        settings=settings,
        metrics=metrics,
        registry=registry,
        vector_store=vector_store,
        llm_provider=llm_provider,
        memory=memory,
        ingestion_service=ingestion_service,
        rag_service=rag_service,
    )


def get_container(request: Request) -> AppContainer:
    return request.app.state.container


def verify_api_key(
    container: AppContainer = Depends(get_container),
    x_api_key: str | None = Header(default=None),
) -> None:
    """Enforce constant-time ``X-API-Key`` check when ``API_KEY`` is configured."""
    expected = container.settings.api_key
    if not expected:
        return
    if not x_api_key or not secrets.compare_digest(x_api_key, expected):
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid or missing X-API-Key header.",
        )
