"""Unit tests for persistent ChromaDB storage and metadata filtering."""

from __future__ import annotations

import pytest
from langchain_core.documents import Document

from enterprise_ai_knowledge_assistant.api.dependencies import AppContainer


@pytest.mark.unit
def test_vectorstore_similarity_and_metadata_filter(app_container: AppContainer) -> None:
    chunks = [
        Document(
            page_content="Encryption at rest must use AES-256 managed by AWS KMS.",
            metadata={
                "doc_id": "doc-sec",
                "chunk_id": "doc-sec::0",
                "filename": "sec.md",
                "department": "security",
            },
        ),
        Document(
            page_content="Remote engineers receive a $1200 home office equipment stipend.",
            metadata={
                "doc_id": "doc-hr",
                "chunk_id": "doc-hr::0",
                "filename": "hr.txt",
                "department": "hr",
            },
        ),
    ]
    inserted = app_container.vector_store.add_documents(chunks)
    assert inserted == 2
    assert app_container.vector_store.count() == 2

    hits = app_container.vector_store.similarity_search_with_score(
        "AES-256 encryption",
        top_k=2,
        where={"department": "security"},
    )
    assert len(hits) == 1
    assert hits[0][0].metadata["doc_id"] == "doc-sec"
    assert 0.0 <= hits[0][1] <= 1.0

    removed = app_container.vector_store.delete_document("doc-sec")
    assert removed == 1
    assert app_container.vector_store.count() == 1
