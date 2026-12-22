"""Shared pytest fixtures using isolated temporary ChromaDB and local providers."""

from __future__ import annotations

from pathlib import Path

import pytest

from enterprise_ai_knowledge_assistant.api.dependencies import AppContainer, build_container
from enterprise_ai_knowledge_assistant.config import Settings


@pytest.fixture
def test_settings(tmp_path: Path) -> Settings:
    return Settings(
        app_env="test",
        log_level="WARNING",
        log_format="console",
        embedding_provider="local",
        llm_provider="local",
        data_dir=tmp_path,
        chroma_persist_dir=tmp_path / "chroma_db",
        chroma_collection_name="test_enterprise_knowledge",
        registry_path=tmp_path / "registry" / "docs.json",
        uploads_dir=tmp_path / "uploads",
        chunk_size=400,
        chunk_overlap=60,
        min_similarity_score=0.15,
        strict_grounding=True,
        enable_prompt_injection_guard=True,
        prompt_injection_action="block",
    )


@pytest.fixture
def app_container(test_settings: Settings) -> AppContainer:
    return build_container(test_settings)
