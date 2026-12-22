"""Load files into LangChain Documents and split them into chunks."""

import hashlib
from pathlib import Path

from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter

SUPPORTED = {".pdf", ".txt", ".md"}


class UnsupportedFileType(ValueError):
    pass


def load_file(path: Path, display_name: str | None = None) -> list[Document]:
    """Return one Document per PDF page (or one for text files)."""
    suffix = path.suffix.lower()
    name = display_name or path.name
    if suffix not in SUPPORTED:
        raise UnsupportedFileType(f"Unsupported file type '{suffix}'. Use: {sorted(SUPPORTED)}")

    if suffix == ".pdf":
        from pypdf import PdfReader

        reader = PdfReader(str(path))
        return [
            Document(page_content=text, metadata={"source": name, "page": i + 1})
            for i, page in enumerate(reader.pages)
            if (text := (page.extract_text() or "").strip())
        ]

    text = path.read_text(encoding="utf-8", errors="ignore").strip()
    return [Document(page_content=text, metadata={"source": name, "page": 1})] if text else []


def split_documents(docs: list[Document], chunk_size: int, chunk_overlap: int) -> list[Document]:
    splitter = RecursiveCharacterTextSplitter(chunk_size=chunk_size, chunk_overlap=chunk_overlap)
    chunks = splitter.split_documents(docs)
    return chunks


def chunk_ids(chunks: list[Document]) -> list[str]:
    """Deterministic IDs -> re-uploading the same file is idempotent (no duplicates)."""
    ids = []
    for i, c in enumerate(chunks):
        key = f"{c.metadata.get('source')}|{c.metadata.get('page')}|{i}|{c.page_content}"
        ids.append(hashlib.sha256(key.encode()).hexdigest()[:32])
    return ids
