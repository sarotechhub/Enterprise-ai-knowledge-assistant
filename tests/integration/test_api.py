"""Integration tests exercising every FastAPI endpoint end-to-end."""

from __future__ import annotations

import json

import pytest
from fastapi.testclient import TestClient

from enterprise_ai_knowledge_assistant.api.dependencies import AppContainer
from enterprise_ai_knowledge_assistant.api.main import create_app
from enterprise_ai_knowledge_assistant.config import Settings


@pytest.mark.integration
def test_full_api_lifecycle(test_settings: Settings, app_container: AppContainer) -> None:
    app = create_app(settings=test_settings, container=app_container)
    with TestClient(app) as client:
        # 1. Health check
        health = client.get("/health")
        assert health.status_code == 200
        assert health.json()["status"] == "healthy"
        assert "X-Request-ID" in health.headers

        # 2. Ingest markdown document
        doc_bytes = (
            b"# Incident SLA\n\n"
            b"Primary on-call must acknowledge SEV-1 alerts within 5 minutes."
        )
        ingest = client.post(
            "/api/v1/documents/ingest",
            files={"file": ("sla.md", doc_bytes, "text/markdown")},
            data={"metadata_json": json.dumps({"department": "sre", "category": "playbook"})},
        )
        assert ingest.status_code == 200
        payload = ingest.json()
        assert payload["status"] == "indexed"
        doc_id = payload["doc_id"]

        # 3. Duplicate upload is skipped
        dup = client.post(
            "/api/v1/documents/ingest",
            files={"file": ("sla_dup.md", doc_bytes, "text/markdown")},
            data={"metadata_json": "{}"},
        )
        assert dup.status_code == 200
        assert dup.json()["status"] == "skipped_duplicate"

        # 4. List documents
        listing = client.get("/api/v1/documents")
        assert listing.status_code == 200
        assert listing.json()["total"] == 1

        # 5. Query with metadata filter
        query = client.post(
            "/api/v1/query",
            json={
                "question": "What is the acknowledgement SLA for SEV-1 alerts?",
                "conversation_id": "api-conv-1",
                "filters": {"department": "sre"},
            },
        )
        assert query.status_code == 200
        q_json = query.json()
        assert q_json["grounded"] is True
        assert "5 minutes" in q_json["answer"]
        assert q_json["citations"][0]["filename"] == "sla.md"

        # 6. Metrics endpoint
        metrics = client.get("/api/v1/metrics")
        assert metrics.status_code == 200
        assert metrics.json()["metrics"]["total_queries"] == 1
        assert metrics.json()["metrics"]["duplicate_skips"] == 1

        # 7. Re-index endpoint
        reindex = client.post(f"/api/v1/documents/{doc_id}/reindex")
        assert reindex.status_code == 200
        assert reindex.json()["status"] == "reindexed"

        # 8. Clear conversation
        clr = client.delete("/api/v1/conversations/api-conv-1")
        assert clr.status_code == 200
        assert clr.json()["cleared"] is True

        # 9. Delete document
        deleted = client.delete(f"/api/v1/documents/{doc_id}")
        assert deleted.status_code == 200
        assert deleted.json()["status"] == "deleted"

        # 10. Deleting missing doc returns 404
        missing = client.delete(f"/api/v1/documents/{doc_id}")
        assert missing.status_code == 404


@pytest.mark.integration
def test_api_key_auth_enforced_when_configured(
    test_settings: Settings,
    app_container: AppContainer,
) -> None:
    secured_settings = test_settings.model_copy(update={"api_key": "super-secret-key"})
    app_container.settings = secured_settings
    app = create_app(settings=secured_settings, container=app_container)
    with TestClient(app) as client:
        assert client.get("/health").status_code == 200
        assert client.get("/api/v1/documents").status_code == 401
        ok = client.get("/api/v1/documents", headers={"X-API-Key": "super-secret-key"})
        assert ok.status_code == 200
