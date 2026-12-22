"""Base interfaces and data containers for LLM and embedding providers."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field

from langchain_core.embeddings import Embeddings

from enterprise_ai_knowledge_assistant.schemas import TokenUsage


@dataclass
class EmbeddingBackend:
    """Bundles a LangChain ``Embeddings`` implementation with provider metadata."""

    provider_name: str
    model_name: str
    embeddings: Embeddings


@dataclass
class LLMResult:
    """Standardized response returned by every interchangeable LLM provider."""

    text: str
    provider_name: str
    model_name: str
    token_usage: TokenUsage = field(default_factory=TokenUsage)


def estimate_tokens(text: str) -> int:
    """Lightweight token estimator (~4 chars/token) used when a provider omits usage."""
    if not text:
        return 0
    return max(1, (len(text) + 3) // 4)


class BaseLLMProvider(ABC):
    """Contract implemented by Bedrock, Ollama, and Local LLM providers."""

    provider_name: str
    model_name: str

    @abstractmethod
    def generate(
        self,
        *,
        system_prompt: str,
        user_prompt: str,
        history: list[dict[str, str]] | None = None,
    ) -> LLMResult:
        """Generate an assistant completion from system/user prompts and chat history."""
