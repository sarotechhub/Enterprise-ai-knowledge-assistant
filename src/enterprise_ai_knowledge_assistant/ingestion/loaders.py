"""Document loaders for PDF, DOCX, TXT, and Markdown files."""

from __future__ import annotations

import io
import re
from pathlib import Path

from docx import Document as DocxDocument
from langchain_core.documents import Document
from pypdf import PdfReader

_MD_HEADING_RE = re.compile(r"^(#{1,6})\s+(.+?)\s*$", re.MULTILINE)


class DocumentLoadError(RuntimeError):
    """Raised when a supported file cannot be parsed into text."""


def load_document_bytes(filename: str, content: bytes, file_type: str) -> list[Document]:
    """Parse raw file bytes into LangChain ``Document`` objects with page/section metadata."""
    ext = file_type.lower()
    if ext == ".pdf":
        return _load_pdf(filename, content)
    if ext == ".docx":
        return _load_docx(filename, content)
    if ext == ".md":
        return _load_markdown(filename, content)
    if ext == ".txt":
        return _load_text(filename, content)
    raise DocumentLoadError(f"Unsupported file extension: {ext}")


def load_document_path(path: Path) -> list[Document]:
    """Load a document directly from disk."""
    content = path.read_bytes()
    return load_document_bytes(path.name, content, path.suffix.lower())


def _decode_text(content: bytes) -> str:
    try:
        return content.decode("utf-8-sig")
    except UnicodeDecodeError:
        return content.decode("latin-1", errors="replace")


def _load_pdf(filename: str, content: bytes) -> list[Document]:
    try:
        reader = PdfReader(io.BytesIO(content))
    except Exception as exc:
        raise DocumentLoadError(f"Failed to read PDF '{filename}': {exc}") from exc

    documents: list[Document] = []
    for index, page in enumerate(reader.pages, start=1):
        text = (page.extract_text() or "").strip()
        if not text:
            continue
        documents.append(
            Document(
                page_content=text,
                metadata={
                    "filename": filename,
                    "file_type": ".pdf",
                    "page": index,
                    "section": f"Page {index}",
                },
            )
        )
    if not documents:
        raise DocumentLoadError(f"No extractable text found in PDF '{filename}'.")
    return documents


def _load_docx(filename: str, content: bytes) -> list[Document]:
    try:
        doc = DocxDocument(io.BytesIO(content))
    except Exception as exc:
        raise DocumentLoadError(f"Failed to read DOCX '{filename}': {exc}") from exc

    sections: list[tuple[str, list[str]]] = []
    current_heading = "Overview"
    current_lines: list[str] = []

    for para in doc.paragraphs:
        text = para.text.strip()
        if not text:
            continue
        style_name = (para.style.name or "").lower() if para.style else ""
        if style_name.startswith("heading"):
            if current_lines:
                sections.append((current_heading, current_lines))
                current_lines = []
            current_heading = text
        else:
            current_lines.append(text)

    if current_lines:
        sections.append((current_heading, current_lines))

    # Extract table rows as readable pipe-delimited lines
    table_lines: list[str] = []
    for table in doc.tables:
        for row in table.rows:
            cells = [cell.text.strip().replace("\n", " ") for cell in row.cells]
            if any(cells):
                table_lines.append(" | ".join(cells))
    if table_lines:
        sections.append(("Tables", table_lines))

    documents = [
        Document(
            page_content="\n".join(lines),
            metadata={
                "filename": filename,
                "file_type": ".docx",
                "section": heading,
            },
        )
        for heading, lines in sections
        if lines
    ]
    if not documents:
        raise DocumentLoadError(f"No extractable text found in DOCX '{filename}'.")
    return documents


def _load_markdown(filename: str, content: bytes) -> list[Document]:
    text = _decode_text(content).strip()
    if not text:
        raise DocumentLoadError(f"Markdown file '{filename}' is empty.")

    matches = list(_MD_HEADING_RE.finditer(text))
    if not matches:
        return [
            Document(
                page_content=text,
                metadata={"filename": filename, "file_type": ".md", "section": "Document"},
            )
        ]

    documents: list[Document] = []
    preamble = text[: matches[0].start()].strip()
    if preamble:
        documents.append(
            Document(
                page_content=preamble,
                metadata={"filename": filename, "file_type": ".md", "section": "Introduction"},
            )
        )

    for idx, match in enumerate(matches):
        heading = match.group(2).strip()
        start = match.start()
        end = matches[idx + 1].start() if idx + 1 < len(matches) else len(text)
        block = text[start:end].strip()
        if block:
            documents.append(
                Document(
                    page_content=block,
                    metadata={"filename": filename, "file_type": ".md", "section": heading},
                )
            )
    return documents


def _load_text(filename: str, content: bytes) -> list[Document]:
    text = _decode_text(content).strip()
    if not text:
        raise DocumentLoadError(f"Text file '{filename}' is empty.")
    return [
        Document(
            page_content=text,
            metadata={"filename": filename, "file_type": ".txt", "section": "Document"},
        )
    ]
