"""Typed, fail-fast application configuration powered by pydantic-settings."""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import Literal

from pydantic import Field, field_validator, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

EmbeddingProviderType = Literal["bedrock", "ollama", "huggingface", "local"]
LLMProviderType = Literal["bedrock", "ollama", "local"]
InjectionAction = Literal["block", "sanitize", "warn"]


class Settings(BaseSettings):
    """Central configuration loaded from environment variables and `.env`.

    No credentials or foundation model IDs are hardcoded. Operators must supply
    provider-specific model identifiers through environment variables.
    """

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
        case_sensitive=False,
    )

    # Application
    app_name: str = "enterprise-ai-knowledge-assistant"
    app_env: Literal["development", "staging", "production", "test"] = "development"
    log_level: str = "INFO"
    log_format: Literal["json", "console"] = "json"

    # Networking & optional API authentication
    api_host: str = "0.0.0.0"  # noqa: S104
    api_port: int = 8000
    api_base_url: str = "http://127.0.0.1:8000"
    cors_origins: str = "http://localhost:8501,http://127.0.0.1:8501"
    api_key: str | None = Field(default=None, description="Optional X-API-Key header value.")

    # Provider switches
    embedding_provider: EmbeddingProviderType = "local"
    llm_provider: LLMProviderType = "local"

    # AWS Bedrock (uses standard boto3 credential chain; no hardcoded keys or model IDs)
    aws_region: str = "us-east-1"
    bedrock_embedding_model_id: str | None = None
    bedrock_embedding_dimensions: int = Field(default=512, ge=128, le=4096)
    bedrock_embedding_normalize: bool = True
    bedrock_llm_model_id: str | None = None
    bedrock_llm_temperature: float = Field(default=0.1, ge=0.0, le=1.0)
    bedrock_llm_max_tokens: int = Field(default=1024, ge=64, le=8192)
    bedrock_timeout_seconds: int = Field(default=60, ge=5, le=300)
    bedrock_max_retries: int = Field(default=3, ge=0, le=10)

    # Ollama (local server)
    ollama_base_url: str = "http://localhost:11434"
    ollama_embedding_model: str | None = None
    ollama_llm_model: str | None = None

    # HuggingFace local embeddings (optional extra)
    huggingface_embedding_model: str | None = None

    # Deterministic offline embedding settings (used when embedding_provider=local)
    local_embedding_dimensions: int = Field(default=384, ge=64, le=2048)

    # Persistence
    data_dir: Path = Path("data")
    chroma_persist_dir: Path = Path("data/chroma_db")
    chroma_collection_name: str = "enterprise_knowledge"
    registry_path: Path = Path("data/registry/document_registry.json")
    uploads_dir: Path = Path("data/uploads")
    s3_bucket_name: str | None = None

    # Ingestion & chunking
    chunk_size: int = Field(default=800, ge=100, le=4000)
    chunk_overlap: int = Field(default=120, ge=0, le=1000)
    max_upload_size_mb: int = Field(default=25, ge=1, le=200)
    allowed_extensions: str = ".pdf,.docx,.txt,.md"

    # Retrieval, memory & guardrails
    retrieval_top_k: int = Field(default=4, ge=1, le=20)
    min_similarity_score: float = Field(default=0.20, ge=0.0, le=1.0)
    conversation_max_turns: int = Field(default=6, ge=1, le=30)
    strict_grounding: bool = True
    enable_prompt_injection_guard: bool = True
    prompt_injection_action: InjectionAction = "block"

    @field_validator("log_level")
    @classmethod
    def _validate_log_level(cls, value: str) -> str:
        upper = value.upper()
        allowed = {"DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"}
        if upper not in allowed:
            raise ValueError(f"LOG_LEVEL must be one of {sorted(allowed)}, got {value!r}")
        return upper

    @model_validator(mode="after")
    def _validate_chunking(self) -> Settings:
        if self.chunk_overlap >= self.chunk_size:
            raise ValueError("CHUNK_OVERLAP must be strictly smaller than CHUNK_SIZE.")
        return self

    @property
    def cors_origin_list(self) -> list[str]:
        return [origin.strip() for origin in self.cors_origins.split(",") if origin.strip()]

    @property
    def allowed_extension_set(self) -> set[str]:
        exts = set()
        for raw in self.allowed_extensions.split(","):
            item = raw.strip().lower()
            if not item:
                continue
            exts.add(item if item.startswith(".") else f".{item}")
        return exts

    @property
    def max_upload_size_bytes(self) -> int:
        return self.max_upload_size_mb * 1024 * 1024

    def validate_provider_requirements(self) -> None:
        """Fail fast if a configured external provider is missing its model ID."""
        errors: list[str] = []
        if self.embedding_provider == "bedrock" and not self.bedrock_embedding_model_id:
            errors.append(
                "BEDROCK_EMBEDDING_MODEL_ID is required when EMBEDDING_PROVIDER=bedrock."
            )
        if self.llm_provider == "bedrock" and not self.bedrock_llm_model_id:
            errors.append("BEDROCK_LLM_MODEL_ID is required when LLM_PROVIDER=bedrock.")
        if self.embedding_provider == "ollama" and not self.ollama_embedding_model:
            errors.append("OLLAMA_EMBEDDING_MODEL is required when EMBEDDING_PROVIDER=ollama.")
        if self.llm_provider == "ollama" and not self.ollama_llm_model:
            errors.append("OLLAMA_LLM_MODEL is required when LLM_PROVIDER=ollama.")
        if self.embedding_provider == "huggingface" and not self.huggingface_embedding_model:
            errors.append(
                "HUGGINGFACE_EMBEDDING_MODEL is required when EMBEDDING_PROVIDER=huggingface."
            )
        if errors:
            raise ValueError("Invalid provider configuration: " + " ".join(errors))

    def ensure_directories(self) -> None:
        """Create required local runtime directories."""
        self.data_dir.mkdir(parents=True, exist_ok=True)
        self.chroma_persist_dir.mkdir(parents=True, exist_ok=True)
        self.registry_path.parent.mkdir(parents=True, exist_ok=True)
        self.uploads_dir.mkdir(parents=True, exist_ok=True)


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Return cached singleton settings instance."""
    return Settings()
