"""Unit tests for Settings validation and fail-fast provider checks."""

from __future__ import annotations

import pytest

from enterprise_ai_knowledge_assistant.config import Settings


@pytest.mark.unit
def test_default_settings_have_no_hardcoded_model_ids() -> None:
    cfg = Settings(_env_file=None)
    assert cfg.bedrock_embedding_model_id is None
    assert cfg.bedrock_llm_model_id is None
    assert cfg.ollama_embedding_model is None
    assert cfg.ollama_llm_model is None
    assert cfg.api_key is None


@pytest.mark.unit
def test_chunk_overlap_must_be_smaller_than_chunk_size() -> None:
    with pytest.raises(ValueError, match="CHUNK_OVERLAP"):
        Settings(_env_file=None, chunk_size=300, chunk_overlap=300)


@pytest.mark.unit
def test_bedrock_provider_requires_model_ids() -> None:
    cfg = Settings(_env_file=None, embedding_provider="bedrock", llm_provider="bedrock")
    with pytest.raises(ValueError, match="BEDROCK_EMBEDDING_MODEL_ID"):
        cfg.validate_provider_requirements()


@pytest.mark.unit
def test_bedrock_provider_passes_when_model_ids_configured() -> None:
    cfg = Settings(
        _env_file=None,
        embedding_provider="bedrock",
        llm_provider="bedrock",
        bedrock_embedding_model_id="test.embed-model:0",
        bedrock_llm_model_id="us.test.llm-model:0",
    )
    cfg.validate_provider_requirements()
