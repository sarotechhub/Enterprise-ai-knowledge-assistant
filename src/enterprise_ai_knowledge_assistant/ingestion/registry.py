"""Thread-safe JSON registry tracking ingested documents and SHA256 hashes."""

from __future__ import annotations

import json
import os
import tempfile
from pathlib import Path
from threading import Lock

from enterprise_ai_knowledge_assistant.schemas import DocumentRecord


class DocumentRegistry:
    """Stores document metadata and SHA256 hashes for deduplication and re-indexing."""

    def __init__(self, registry_path: Path) -> None:
        self._path = registry_path
        self._lock = Lock()
        self._records: dict[str, DocumentRecord] = {}
        self._path.parent.mkdir(parents=True, exist_ok=True)
        self._load()

    def _load(self) -> None:
        if not self._path.exists():
            return
        try:
            raw = json.loads(self._path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            raw = {}
        if isinstance(raw, dict):
            self._records = {
                doc_id: DocumentRecord.model_validate(payload)
                for doc_id, payload in raw.items()
            }

    def _persist(self) -> None:
        payload = {
            doc_id: record.model_dump(mode="json") for doc_id, record in self._records.items()
        }
        serialized = json.dumps(payload, indent=2, sort_keys=True)
        fd, tmp_path = tempfile.mkstemp(dir=self._path.parent, suffix=".tmp")
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as handle:
                handle.write(serialized)
            os.replace(tmp_path, self._path)
        except Exception:
            if os.path.exists(tmp_path):
                os.unlink(tmp_path)
            raise

    def get(self, doc_id: str) -> DocumentRecord | None:
        with self._lock:
            return self._records.get(doc_id)

    def find_by_sha256(self, sha256: str) -> DocumentRecord | None:
        with self._lock:
            for record in self._records.values():
                if record.sha256 == sha256:
                    return record
            return None

    def find_by_filename(self, filename: str) -> DocumentRecord | None:
        target = filename.lower()
        with self._lock:
            for record in self._records.values():
                if record.filename.lower() == target:
                    return record
            return None

    def list_all(self) -> list[DocumentRecord]:
        with self._lock:
            return sorted(self._records.values(), key=lambda r: r.indexed_at, reverse=True)

    def upsert(self, record: DocumentRecord) -> None:
        with self._lock:
            self._records[record.doc_id] = record
            self._persist()

    def delete(self, doc_id: str) -> DocumentRecord | None:
        with self._lock:
            removed = self._records.pop(doc_id, None)
            if removed is not None:
                self._persist()
            return removed

    def count(self) -> int:
        with self._lock:
            return len(self._records)
