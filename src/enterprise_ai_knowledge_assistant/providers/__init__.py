"""Interchangeable embedding and LLM provider abstractions."""

from enterprise_ai_knowledge_assistant.providers.base import (
    BaseLLMProvider,
    EmbeddingBackend,
    LLMResult,
)
from enterprise_ai_knowledge_assistant.providers.embeddings import create_embedding_backend
from enterprise_ai_knowledge_assistant.providers.llm import create_llm_provider

__all__ = [
    "BaseLLMProvider",
    "EmbeddingBackend",
    "LLMResult",
    "create_embedding_backend",
    "create_llm_provider",
]
