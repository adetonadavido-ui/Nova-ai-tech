"""Document extraction and chunking primitives for NOVA's future RAG pipeline.

Persistence, authentication, embeddings and retrieval are separate concerns.
These helpers are not a secure document store.
"""
from io import BytesIO
from pathlib import PurePosixPath

SUPPORTED_EXTENSIONS = {".txt", ".md", ".pdf", ".docx"}
MAX_DOCUMENT_BYTES = 5 * 1024 * 1024


class UnsupportedDocument(ValueError):
    pass


def extract_document_text(filename: str, content: bytes) -> str:
    if not content:
        raise ValueError("The uploaded document is empty.")
    if len(content) > MAX_DOCUMENT_BYTES:
        raise ValueError("The document exceeds the 5 MB preview limit.")
    suffix = PurePosixPath(filename.lower()).suffix
    if suffix not in SUPPORTED_EXTENSIONS:
        raise UnsupportedDocument("Supported formats are TXT, Markdown, PDF and DOCX.")
    if suffix in {".txt", ".md"}:
        text = content.decode("utf-8-sig", errors="replace")
    elif suffix == ".pdf":
        from pypdf import PdfReader
        reader = PdfReader(BytesIO(content))
        text = "\n".join(page.extract_text() or "" for page in reader.pages)
    else:
        from docx import Document
        document = Document(BytesIO(content))
        text = "\n".join(paragraph.text for paragraph in document.paragraphs)
    cleaned = "\n".join(line.strip() for line in text.splitlines() if line.strip())
    if not cleaned:
        raise ValueError("No readable text was found in this document.")
    return cleaned


def chunk_text(text: str, chunk_size: int = 1200, overlap: int = 180) -> list[str]:
    if chunk_size < 100 or overlap < 0 or overlap >= chunk_size:
        raise ValueError("Use chunk_size >= 100 and 0 <= overlap < chunk_size.")
    normalized = " ".join(text.split())
    if not normalized:
        return []
    chunks = []
    start = 0
    while start < len(normalized):
        end = min(start + chunk_size, len(normalized))
        if end < len(normalized):
            boundary = normalized.rfind(" ", start + chunk_size // 2, end)
            if boundary > start:
                end = boundary
        piece = normalized[start:end].strip()
        if piece:
            chunks.append(piece)
        if end >= len(normalized):
            break
        start = max(end - overlap, start + 1)
    return chunks
