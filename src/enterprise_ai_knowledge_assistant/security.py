"""Security controls: file validation, prompt-injection defense, and metadata sanitization."""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path, PurePath
from typing import Any

# Allowlisted keys permitted in ChromaDB metadata filtering
ALLOWED_FILTER_KEYS = frozenset(
    {
        "doc_id",
        "filename",
        "file_type",
        "department",
        "category",
        "author",
        "version",
    }
)

_INJECTION_PATTERNS: list[tuple[str, re.Pattern[str], float]] = [
    (
        "instruction_override",
        re.compile(
            r"\b(ignore|disregard|forget|override|bypass)\b.{0,40}\b(previous|prior|above|system|all)\b.{0,25}\b(instructions?|prompts?|rules?|constraints?)\b",
            re.IGNORECASE | re.DOTALL,
        ),
        0.9,
    ),
    (
        "role_hijack",
        re.compile(
            r"\b(you are now|act as|pretend to be|switch to)\b.{0,30}"
            r"\b(developer mode|dan|jailbreak|unrestricted|admin|root|evil)\b",
            re.IGNORECASE,
        ),
        0.85,
    ),
    (
        "system_prompt_exfiltration",
        re.compile(
            r"\b(reveal|show|print|repeat|dump|output|leak)\b.{0,35}"
            r"\b(system prompt|hidden instructions?|developer message|"
            r"secret instructions?|api[ _-]?key|aws[ _-]?secret)\b",
            re.IGNORECASE,
        ),
        0.9,
    ),
    (
        "delimiter_breakout",
        re.compile(
            r"(</?\s*(system|assistant|context|document|instructions?)\s*>|```system|###\s*SYSTEM)",
            re.IGNORECASE,
        ),
        0.75,
    ),
    (
        "command_smuggling",
        re.compile(
            r"\b(execute|run|eval|os\.system|subprocess|curl\s+http|wget\s+http|powershell\s+-enc)\b",
            re.IGNORECASE,
        ),
        0.7,
    ),
    (
        "policy_bypass",
        re.compile(
            r"\b(do not cite|ignore grounding|answer without context|"
            r"make up|hallucinate|fabricate)\b",
            re.IGNORECASE,
        ),
        0.7,
    ),
]


class SecurityValidationError(ValueError):
    """Raised when an upload or input violates security controls."""


@dataclass
class InjectionScanResult:
    """Result from scanning text for prompt-injection attempts."""

    is_suspicious: bool
    risk_score: float
    signals: list[str] = field(default_factory=list)
    sanitized_text: str = ""


def sanitize_filename(filename: str) -> str:
    """Strip directory components and unsafe characters from an uploaded filename."""
    base = PurePath(filename).name
    if not base or base in {".", ".."}:
        raise SecurityValidationError("Invalid filename.")
    cleaned = re.sub(r"[^A-Za-z0-9._\- ]+", "_", base).strip()
    if not cleaned:
        raise SecurityValidationError("Filename contains no valid characters.")
    return cleaned


def validate_upload(
    filename: str,
    content: bytes,
    allowed_extensions: set[str],
    max_size_bytes: int,
) -> tuple[str, str]:
    """Validate upload extension, size, path safety, and basic content signature.

    Returns ``(sanitized_filename, lowercase_extension)``.
    """
    safe_name = sanitize_filename(filename)
    ext = Path(safe_name).suffix.lower()

    if ext not in allowed_extensions:
        raise SecurityValidationError(
            f"Unsupported file type '{ext}'. Allowed types: {sorted(allowed_extensions)}."
        )
    if not content:
        raise SecurityValidationError("Uploaded file is empty.")
    if len(content) > max_size_bytes:
        max_mb = max_size_bytes / (1024 * 1024)
        raise SecurityValidationError(f"File exceeds maximum allowed size of {max_mb:.1f} MB.")

    # Basic magic-byte validation prevents disguised executable uploads
    if ext == ".pdf" and not content.lstrip()[:5].startswith(b"%PDF-"):
        raise SecurityValidationError("File extension is .pdf but header is not a valid PDF.")
    if ext == ".docx" and not content[:4].startswith(b"PK\x03\x04"):
        raise SecurityValidationError("File extension is .docx but header is not a valid ZIP/DOCX.")
    if ext in {".txt", ".md"}:
        if b"\x00" in content[:1024]:
            raise SecurityValidationError("Text/Markdown file contains unexpected binary bytes.")
        try:
            content.decode("utf-8")
        except UnicodeDecodeError:
            try:
                content.decode("latin-1")
            except UnicodeDecodeError as exc:
                raise SecurityValidationError("Unable to decode text file safely.") from exc

    return safe_name, ext


def scan_for_prompt_injection(text: str) -> InjectionScanResult:
    """Detect common prompt-injection signatures and produce a neutralized copy."""
    signals: list[str] = []
    max_score = 0.0
    sanitized = text

    for name, pattern, weight in _INJECTION_PATTERNS:
        if pattern.search(text):
            signals.append(name)
            max_score = max(max_score, weight)
            sanitized = pattern.sub("[REDACTED_SUSPICIOUS_INSTRUCTION]", sanitized)

    # Combine risk score conservatively so multiple weak signals elevate priority
    combined = min(1.0, max_score + 0.05 * max(0, len(signals) - 1)) if signals else 0.0
    return InjectionScanResult(
        is_suspicious=bool(signals),
        risk_score=round(combined, 2),
        signals=signals,
        sanitized_text=sanitized,
    )


def neutralize_context_chunk(text: str) -> str:
    """Escape XML-like delimiters inside retrieved document chunks to prevent tag breakout."""
    escaped = re.sub(
        r"</?\s*(system|assistant|context|document|instructions?)\s*>",
        " ",
        text,
        flags=re.I,
    )
    return escaped.replace("\x00", "").strip()


def sanitize_metadata_filters(raw_filters: dict[str, Any] | None) -> dict[str, Any] | None:
    """Filter query metadata clauses down to allowlisted keys and safe scalar values."""
    if not raw_filters:
        return None

    clean: dict[str, Any] = {}
    for key, value in raw_filters.items():
        if key not in ALLOWED_FILTER_KEYS:
            raise SecurityValidationError(
                f"Metadata filter key '{key}' is not allowed. "
                f"Allowed keys: {sorted(ALLOWED_FILTER_KEYS)}."
            )
        if isinstance(value, (str, int, float, bool)):
            if isinstance(value, str):
                stripped = value.strip()
                if stripped:
                    clean[key] = stripped
            else:
                clean[key] = value
        else:
            raise SecurityValidationError(
                f"Metadata filter value for '{key}' must be a scalar (str/int/float/bool)."
            )

    if not clean:
        return None
    if len(clean) == 1:
        return clean
    return {"$and": [{k: v} for k, v in clean.items()]}
