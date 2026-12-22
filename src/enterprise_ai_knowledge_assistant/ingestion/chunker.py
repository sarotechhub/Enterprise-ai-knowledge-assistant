"""Configurable text chunking with deterministic chunk IDs and metadata enrichment."""

from __future__ import annotations

from typing import Any

from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter


def _normalize_chroma_metadata(metadata: dict[str, Any]) -> dict[str, str | int | float | bool]:
    """Ensure metadata values are strictly ChromaDB-compatible scalar types."""
    normalized: dict[str, str | int | float | bool] = {}
    for key, value in metadata.items():
        if value is None:
            continue
        if isinstance(value, (str, int, float, bool)):
            normalized[key] = value
        elif isinstance(value, list):
            normalized[key] = ", ".join(str(item) for item in value)
        else:
            normalized[key] = str(value)
    return normalized


class DocumentChunker:
    """Splits LangChain documents into overlapping chunks with rich metadata."""

    def __init__(self, chunk_size: int = 800, chunk_overlap: int = 120) -> None:
        if chunk_overlap >= chunk_size:
            raise ValueError("chunk_overlap must be strictly smaller than chunk_size.")
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
        self._splitter = RecursiveCharacterTextSplitter(
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
            length_function=len,
            separators=["\n\n", "\n", ". ", " ", ""],
            is_separator_regex=False,
        )

    def split_documents(
        self,
        documents: list[Document],
        *,
        doc_id: str,
        sha256: str,
        filename: str,
        file_type: str,
        base_metadata: dict[str, Any] | None = None,
    ) -> list[Document]:
        """Split loaded pages/sections into indexed chunks with deterministic IDs."""
        raw_chunks = self._splitter.split_documents(documents)
        base = base_metadata or {}
        enriched: list[Document] = []

        for idx, chunk in enumerate(raw_chunks):
            text = chunk.page_content.strip()
            if not text:
                continue
            chunk_id = f"{doc_id}::chunk_{idx:04d}"
            merged: dict[str, Any] = {
                **base,
                **chunk.metadata,
                "doc_id": doc_id,
                "chunk_id": chunk_id,
                "chunk_index": idx,
                "sha256": sha256,
                "filename": filename,
                "file_type": file_type,
                "char_count": len(text),
            }
            enriched.append(
                Document(
                    page_content=text,
                    metadata=_normalize_chroma_metadata(merged),
                )
            )
        return enriched
