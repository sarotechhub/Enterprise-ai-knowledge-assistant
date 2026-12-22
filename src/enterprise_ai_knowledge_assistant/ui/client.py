"""HTTP client used by the Streamlit UI to communicate with the FastAPI backend."""

from __future__ import annotations

import json
from typing import Any

import httpx


class KnowledgeAPIClient:
    """Thin wrapper over the Enterprise AI Knowledge Assistant REST API."""

    def __init__(self, base_url: str, api_key: str | None = None, timeout: float = 120.0) -> None:
        self.base_url = base_url.rstrip("/")
        self.timeout = httpx.Timeout(connect=10.0, read=timeout, write=30.0, pool=10.0)
        self._health_timeout = httpx.Timeout(connect=5.0, read=20.0, write=10.0, pool=5.0)
        self._headers: dict[str, str] = {}
        if api_key:
            self._headers["X-API-Key"] = api_key

    def health(self) -> dict[str, Any]:
        last_exc: httpx.HTTPError | None = None
        for _ in range(2):
            try:
                resp = httpx.get(
                    f"{self.base_url}/api/v1/health",
                    headers=self._headers,
                    timeout=self._health_timeout,
                )
                resp.raise_for_status()
                return resp.json()
            except (httpx.ReadTimeout, httpx.ConnectTimeout) as exc:
                last_exc = exc
        assert last_exc is not None
        raise last_exc

    def list_documents(self) -> dict[str, Any]:
        resp = httpx.get(
            f"{self.base_url}/api/v1/documents",
            headers=self._headers,
            timeout=self.timeout,
        )
        resp.raise_for_status()
        return resp.json()

    def ingest_document(
        self,
        *,
        filename: str,
        content: bytes,
        metadata: dict[str, Any],
        force_reindex: bool = False,
    ) -> dict[str, Any]:
        resp = httpx.post(
            f"{self.base_url}/api/v1/documents/ingest",
            headers=self._headers,
            files={"file": (filename, content)},
            data={
                "metadata_json": json.dumps(metadata),
                "force_reindex": str(force_reindex).lower(),
            },
            timeout=self.timeout,
        )
        resp.raise_for_status()
        return resp.json()

    def delete_document(self, doc_id: str) -> dict[str, Any]:
        resp = httpx.delete(
            f"{self.base_url}/api/v1/documents/{doc_id}",
            headers=self._headers,
            timeout=self.timeout,
        )
        resp.raise_for_status()
        return resp.json()

    def reindex_document(self, doc_id: str) -> dict[str, Any]:
        resp = httpx.post(
            f"{self.base_url}/api/v1/documents/{doc_id}/reindex",
            headers=self._headers,
            timeout=self.timeout,
        )
        resp.raise_for_status()
        return resp.json()

    def query(
        self,
        *,
        question: str,
        conversation_id: str,
        filters: dict[str, Any] | None = None,
        top_k: int | None = None,
    ) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "question": question,
            "conversation_id": conversation_id,
            "filters": filters or {},
        }
        if top_k is not None:
            payload["top_k"] = top_k
        resp = httpx.post(
            f"{self.base_url}/api/v1/query",
            headers=self._headers,
            json=payload,
            timeout=self.timeout,
        )
        resp.raise_for_status()
        return resp.json()

    def clear_conversation(self, conversation_id: str) -> dict[str, Any]:
        resp = httpx.delete(
            f"{self.base_url}/api/v1/conversations/{conversation_id}",
            headers=self._headers,
            timeout=10.0,
        )
        resp.raise_for_status()
        return resp.json()

    def metrics(self) -> dict[str, Any]:
        resp = httpx.get(
            f"{self.base_url}/api/v1/metrics",
            headers=self._headers,
            timeout=10.0,
        )
        resp.raise_for_status()
        return resp.json()
