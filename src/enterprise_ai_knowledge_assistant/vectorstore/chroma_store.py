"""Persistent ChromaDB vector store wrapper with cosine similarity and metadata filtering."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import chromadb
from langchain_core.documents import Document

from enterprise_ai_knowledge_assistant.logging_config import get_logger
from enterprise_ai_knowledge_assistant.providers.base import EmbeddingBackend

logger = get_logger(__name__)


class ChromaVectorStore:
    """Manages persistent vector indexing, cosine search, filtering, and deletion."""

    def __init__(
        self,
        *,
        persist_dir: Path,
        collection_name: str,
        embedding_backend: EmbeddingBackend,
        chroma_client: Any | None = None,
    ) -> None:
        self._persist_dir = persist_dir
        self._collection_name = collection_name
        self._embedding_backend = embedding_backend
        self.embedding_provider_name = embedding_backend.provider_name
        self.embedding_model_name = embedding_backend.model_name

        if chroma_client is not None:
            self._client = chroma_client
        else:
            self._persist_dir.mkdir(parents=True, exist_ok=True)
            self._client = chromadb.PersistentClient(path=str(self._persist_dir))

        self._collection = self._client.get_or_create_collection(
            name=collection_name,
            metadata={"hnsw:space": "cosine"},
        )

    def add_documents(self, chunks: list[Document], batch_size: int = 64) -> int:
        """Embed and upsert document chunks in batches."""
        if not chunks:
            return 0

        total = 0
        for start in range(0, len(chunks), batch_size):
            batch = chunks[start : start + batch_size]
            texts = [doc.page_content for doc in batch]
            ids = [str(doc.metadata["chunk_id"]) for doc in batch]
            metadatas = [dict(doc.metadata) for doc in batch]
            vectors = self._embedding_backend.embeddings.embed_documents(texts)

            try:
                self._collection.upsert(
                    ids=ids,
                    documents=texts,
                    embeddings=vectors,
                    metadatas=metadatas,
                )
            except Exception as exc:
                if "dimension" in str(exc).lower():
                    raise RuntimeError(
                        "Embedding dimension mismatch with existing ChromaDB collection "
                        f"'{self._collection_name}'. Re-index all documents or use a new "
                        "CHROMA_COLLECTION_NAME when switching embedding models."
                    ) from exc
                raise
            total += len(batch)
        return total

    def similarity_search_with_score(
        self,
        query: str,
        *,
        top_k: int = 4,
        where: dict[str, Any] | None = None,
    ) -> list[tuple[Document, float]]:
        """Run semantic search returning ``(Document, cosine_similarity)`` sorted desc."""
        doc_count = self.count()
        if doc_count == 0:
            return []

        query_vec = self._embedding_backend.embeddings.embed_query(query)
        n_results = min(top_k, doc_count)
        kwargs: dict[str, Any] = {
            "query_embeddings": [query_vec],
            "n_results": n_results,
            "include": ["documents", "metadatas", "distances"],
        }
        if where:
            kwargs["where"] = where

        result = self._collection.query(**kwargs)
        docs = (result.get("documents") or [[]])[0]
        metas = (result.get("metadatas") or [[]])[0]
        dists = (result.get("distances") or [[]])[0]

        hits: list[tuple[Document, float]] = []
        for text, meta, dist in zip(docs, metas, dists, strict=False):
            # Chroma cosine distance is in [0, 2]; convert to similarity in [0, 1]
            similarity = max(0.0, min(1.0, 1.0 - float(dist)))
            hits.append(
                (Document(page_content=text, metadata=dict(meta or {})), round(similarity, 4))
            )

        hits.sort(key=lambda pair: pair[1], reverse=True)
        return hits

    def delete_document(self, doc_id: str) -> int:
        """Delete every chunk belonging to ``doc_id`` and return the count removed."""
        existing = self._collection.get(where={"doc_id": doc_id}, include=[])
        ids = existing.get("ids") or []
        if ids:
            self._collection.delete(ids=ids)
        return len(ids)

    def count(self) -> int:
        return int(self._collection.count())

    def health_check(self) -> str:
        try:
            _ = self._collection.count()
            return "ok"
        except Exception as exc:
            logger.error("chroma_health_check_failed", error=str(exc))
            return f"error: {exc}"
