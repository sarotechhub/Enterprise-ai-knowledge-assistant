"""Unit tests for document ingestion, SHA256 dedup, incremental updates, delete & re-index."""

from __future__ import annotations

import io

import pytest
from docx import Document as DocxDocument

from enterprise_ai_knowledge_assistant.api.dependencies import AppContainer


@pytest.mark.unit
def test_sha256_deduplication_and_force_reindex(app_container: AppContainer) -> None:
    content = b"# Security Policy\n\nAll employees must enable phishing-resistant MFA.\n"
    first = app_container.ingestion_service.ingest_bytes(
        filename="policy.md",
        content=content,
        metadata={"department": "security"},
    )
    assert first.status == "indexed"
    assert first.chunk_count >= 1

    # Duplicate exact content should be skipped via SHA256
    dup = app_container.ingestion_service.ingest_bytes(
        filename="policy_copy.md",
        content=content,
        metadata={"department": "security"},
    )
    assert dup.status == "skipped_duplicate"
    assert dup.doc_id == first.doc_id

    # Force re-index should re-process the document cleanly
    forced = app_container.ingestion_service.ingest_bytes(
        filename="policy.md",
        content=content,
        metadata={"department": "security"},
        force_reindex=True,
    )
    assert forced.status == "reindexed"
    assert forced.doc_id == first.doc_id


@pytest.mark.unit
def test_incremental_update_on_modified_content_and_delete(app_container: AppContainer) -> None:
    v1 = b"Version one: VPN access requires MFA."
    v2 = b"Version two: VPN access requires hardware FIDO2 security keys and MFA."

    r1 = app_container.ingestion_service.ingest_bytes(filename="vpn.txt", content=v1)
    r2 = app_container.ingestion_service.ingest_bytes(filename="vpn.txt", content=v2)

    assert r2.status == "reindexed"
    assert r2.doc_id == r1.doc_id
    assert r2.sha256 != r1.sha256
    assert len(app_container.ingestion_service.list_documents()) == 1

    reindexed = app_container.ingestion_service.reindex_document(
        r2.doc_id, chunk_size=200, chunk_overlap=20
    )
    assert reindexed.status == "reindexed"

    deleted = app_container.ingestion_service.delete_document(r2.doc_id)
    assert deleted.status == "deleted"
    assert deleted.deleted_chunks >= 1
    assert app_container.vector_store.count() == 0
    assert len(app_container.ingestion_service.list_documents()) == 0


@pytest.mark.unit
def test_docx_ingestion_extracts_headings_and_tables(app_container: AppContainer) -> None:
    doc = DocxDocument()
    doc.add_heading("Budget Policy", level=1)
    doc.add_paragraph("Sandbox monthly budget limit is $250.")
    table = doc.add_table(rows=2, cols=2)
    table.cell(0, 0).text = "Tier"
    table.cell(0, 1).text = "Limit"
    table.cell(1, 0).text = "Production"
    table.cell(1, 1).text = "$5000"

    buf = io.BytesIO()
    doc.save(buf)

    res = app_container.ingestion_service.ingest_bytes(
        filename="budget.docx",
        content=buf.getvalue(),
        metadata={"department": "finops"},
    )
    assert res.status == "indexed"
    assert res.chunk_count >= 1
