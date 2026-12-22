"""Unit tests for InProcessKnowledgeClient used by Streamlit Community Cloud."""

from __future__ import annotations

import pytest

from enterprise_ai_knowledge_assistant.api.dependencies import AppContainer
from enterprise_ai_knowledge_assistant.ui.local_client import InProcessKnowledgeClient


@pytest.mark.unit
def test_inprocess_client_end_to_end(app_container: AppContainer) -> None:
    client = InProcessKnowledgeClient(app_container)

    health = client.health()
    assert health["status"] == "healthy"
    assert health["indexed_documents"] == 0

    ingested = client.ingest_document(
        filename="cloud_guide.md",
        content=b"# Cloud Policy\n\nAll S3 buckets must enforce TLS 1.3 and AES-256 encryption.",
        metadata={"department": "security", "category": "policy"},
    )
    assert ingested["status"] == "indexed"
    doc_id = ingested["doc_id"]

    listing = client.list_documents()
    assert listing["total"] == 1

    answer = client.query(
        question="What encryption must S3 buckets enforce?",
        conversation_id="cloud-conv-1",
        filters={"department": "security"},
    )
    assert answer["grounded"] is True
    assert "aes-256" in answer["answer"].lower()
    assert len(answer["citations"]) >= 1

    metrics = client.metrics()
    assert metrics["metrics"]["total_queries"] == 1
    assert metrics["indexed_documents"] == 1

    reindexed = client.reindex_document(doc_id)
    assert reindexed["status"] == "reindexed"

    cleared = client.clear_conversation("cloud-conv-1")
    assert cleared["cleared"] is True

    deleted = client.delete_document(doc_id)
    assert deleted["status"] == "deleted"
    assert client.list_documents()["total"] == 0
