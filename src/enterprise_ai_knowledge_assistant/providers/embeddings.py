"""Embedding provider factory supporting AWS Bedrock Titan, Ollama, HuggingFace, and Local."""

from __future__ import annotations

import hashlib
import math
import re
from typing import Any

import boto3
import httpx
from botocore.config import Config as BotoConfig
from langchain_core.embeddings import Embeddings

from enterprise_ai_knowledge_assistant.config import Settings
from enterprise_ai_knowledge_assistant.providers.base import EmbeddingBackend

_TOKEN_RE = re.compile(r"[a-z0-9]+")
_STOPWORDS = frozenset(
    {
        "the",
        "a",
        "an",
        "is",
        "are",
        "was",
        "were",
        "be",
        "been",
        "to",
        "of",
        "in",
        "on",
        "at",
        "for",
        "with",
        "by",
        "from",
        "and",
        "or",
        "not",
        "that",
        "this",
        "it",
        "as",
        "we",
        "our",
        "you",
        "your",
        "what",
        "how",
        "when",
        "where",
        "who",
        "which",
        "do",
        "does",
        "can",
        "should",
    }
)


def _tokenize_with_ngrams(text: str) -> list[str]:
    words = [w for w in _TOKEN_RE.findall(text.lower()) if w not in _STOPWORDS and len(w) > 1]
    if not words:
        words = _TOKEN_RE.findall(text.lower())
    features = list(words)
    # Lightweight prefix stems improve recall on morphological variants (encrypt/encryption)
    features.extend(w[:5] for w in words if len(w) > 5)
    # Word bigrams capture short domain phrases ("incident response", "access control")
    features.extend(f"{words[i]}_{words[i + 1]}" for i in range(len(words) - 1))
    return features


class LocalHashEmbeddings(Embeddings):
    """Deterministic L2-normalized feature-hashing embeddings for offline dev & CI tests."""

    def __init__(self, dimensions: int = 384) -> None:
        self.dimensions = dimensions

    def _embed_single(self, text: str) -> list[float]:
        vec = [0.0] * self.dimensions
        tokens = _tokenize_with_ngrams(text)
        if not tokens:
            return vec

        for token in tokens:
            digest = hashlib.blake2b(token.encode("utf-8"), digest_size=8).digest()
            idx = int.from_bytes(digest[:4], "big") % self.dimensions
            sign = 1.0 if (digest[4] & 1) == 0 else -1.0
            weight = 1.5 if "_" in token else 1.0
            vec[idx] += sign * weight

        norm = math.sqrt(sum(v * v for v in vec))
        if norm > 0.0:
            vec = [v / norm for v in vec]
        return vec

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [self._embed_single(t) for t in texts]

    def embed_query(self, text: str) -> list[float]:
        return self._embed_single(text)


class OllamaEmbeddings(Embeddings):
    """Local Ollama embedding client using the ``/api/embed`` endpoint."""

    def __init__(self, base_url: str, model: str, timeout: float = 60.0) -> None:
        self.base_url = base_url.rstrip("/")
        self.model = model
        self.timeout = timeout

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        if not texts:
            return []
        response = httpx.post(
            f"{self.base_url}/api/embed",
            json={"model": self.model, "input": texts},
            timeout=self.timeout,
        )
        response.raise_for_status()
        payload = response.json()
        return payload["embeddings"]

    def embed_query(self, text: str) -> list[float]:
        return self.embed_documents([text])[0]


class HuggingFaceLocalEmbeddings(Embeddings):
    """Optional local sentence-transformers wrapper (requires ``local-hf`` extra)."""

    def __init__(self, model_name: str) -> None:
        try:
            from sentence_transformers import SentenceTransformer
        except ImportError as exc:
            raise RuntimeError(
                "sentence-transformers is not installed. Run: uv sync --extra local-hf"
            ) from exc
        self._model = SentenceTransformer(model_name)

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        vectors = self._model.encode(texts, normalize_embeddings=True)
        return [vec.tolist() for vec in vectors]

    def embed_query(self, text: str) -> list[float]:
        vector = self._model.encode(text, normalize_embeddings=True)
        return vector.tolist()


def create_bedrock_runtime_client(settings: Settings) -> Any:
    """Create a configured ``bedrock-runtime`` boto3 client using the AWS credential chain."""
    boto_config = BotoConfig(
        region_name=settings.aws_region,
        connect_timeout=10,
        read_timeout=settings.bedrock_timeout_seconds,
        retries={"max_attempts": min(settings.bedrock_max_retries, 3), "mode": "standard"},
        tcp_keepalive=True,
    )
    return boto3.client(
        service_name="bedrock-runtime",
        region_name=settings.aws_region,
        config=boto_config,
    )


def create_embedding_backend(
    settings: Settings,
    *,
    boto_client: Any | None = None,
) -> EmbeddingBackend:
    """Instantiate the configured embedding backend with zero hardcoded model IDs."""
    provider = settings.embedding_provider

    if provider == "bedrock":
        if not settings.bedrock_embedding_model_id:
            raise ValueError(
                "BEDROCK_EMBEDDING_MODEL_ID must be set when EMBEDDING_PROVIDER=bedrock."
            )
        from langchain_aws import BedrockEmbeddings

        client = boto_client or create_bedrock_runtime_client(settings)
        model_kwargs: dict[str, Any] = {}
        # Titan Text Embeddings v2 supports configurable dimensions and normalization
        if "titan-embed-text-v2" in settings.bedrock_embedding_model_id:
            model_kwargs["dimensions"] = settings.bedrock_embedding_dimensions
            model_kwargs["normalize"] = settings.bedrock_embedding_normalize

        embeddings = BedrockEmbeddings(
            model_id=settings.bedrock_embedding_model_id,
            client=client,
            model_kwargs=model_kwargs or None,
        )
        return EmbeddingBackend(
            provider_name="bedrock",
            model_name=settings.bedrock_embedding_model_id,
            embeddings=embeddings,
        )

    if provider == "ollama":
        if not settings.ollama_embedding_model:
            raise ValueError(
                "OLLAMA_EMBEDDING_MODEL must be set when EMBEDDING_PROVIDER=ollama."
            )
        return EmbeddingBackend(
            provider_name="ollama",
            model_name=settings.ollama_embedding_model,
            embeddings=OllamaEmbeddings(
                base_url=settings.ollama_base_url,
                model=settings.ollama_embedding_model,
            ),
        )

    if provider == "huggingface":
        if not settings.huggingface_embedding_model:
            raise ValueError(
                "HUGGINGFACE_EMBEDDING_MODEL must be set when EMBEDDING_PROVIDER=huggingface."
            )
        return EmbeddingBackend(
            provider_name="huggingface",
            model_name=settings.huggingface_embedding_model,
            embeddings=HuggingFaceLocalEmbeddings(settings.huggingface_embedding_model),
        )

    return EmbeddingBackend(
        provider_name="local",
        model_name=f"local-hash-{settings.local_embedding_dimensions}d",
        embeddings=LocalHashEmbeddings(dimensions=settings.local_embedding_dimensions),
    )
