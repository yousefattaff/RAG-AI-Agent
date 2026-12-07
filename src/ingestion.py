"""PDF loading, chunking, idempotent Chroma indexing, and collection metadata."""

from __future__ import annotations

import hashlib
import logging
import re
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import chromadb
from langchain_chroma import Chroma
from langchain_community.document_loaders import PyPDFLoader
from langchain_core.documents import Document
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter

from config import VECTORSTORE_DIR, settings
from src.rag_utils import add_contextual_header, display_page

logger = logging.getLogger(__name__)

_INVALID_COLLECTION_CHARS = re.compile(r"[^a-z0-9._-]+")
_MULTI_UNDERSCORE = re.compile(r"_+")
_MULTI_DOT = re.compile(r"\.{2,}")


@dataclass(frozen=True)
class IngestReport:
    """Summary of a single PDF ingestion run."""

    filename: str
    pages_loaded: int
    pages_skipped: int
    chunks: int


@lru_cache(maxsize=1)
def get_embeddings() -> HuggingFaceEmbeddings:
    """Return the cached local HuggingFace embedding model."""
    import torch

    device = "cuda" if torch.cuda.is_available() else "cpu"
    return HuggingFaceEmbeddings(
        model_name=settings.embedding_model,
        model_kwargs={"device": device},
        encode_kwargs={"normalize_embeddings": True},
    )


def slugify_collection_name(display_name: str) -> str:
    """Convert any human-friendly expert name into a valid Chroma collection name."""
    slug = display_name.strip().lower()
    slug = _INVALID_COLLECTION_CHARS.sub("_", slug)
    slug = _MULTI_UNDERSCORE.sub("_", slug)
    slug = _MULTI_DOT.sub(".", slug)
    slug = slug.strip("._-")

    if len(slug) < 3:
        slug = f"expert_{slug}" if slug else "expert_kb"

    slug = slug[:63].strip("._-")
    if len(slug) < 3:
        slug = f"expert_{slug}".strip("._-") or "expert_kb"
    return slug


def _load_pdf_with_stats(pdf_path: Path) -> tuple[list[Document], int]:
    """Load non-empty pages from a PDF and return `(usable_pages, skipped_count)`."""
    logger.info("Loading PDF: %s", pdf_path.name)
    loader = PyPDFLoader(str(pdf_path))
    documents = loader.load()

    usable = [doc for doc in documents if doc.page_content.strip()]
    skipped = len(documents) - len(usable)
    if skipped:
        logger.warning(
            "Skipped %d of %d empty pages in %s (likely scanned/image-only)",
            skipped,
            len(documents),
            pdf_path.name,
        )
    if not usable:
        logger.error("No extractable text in %s; skipping ingestion", pdf_path.name)
        return [], skipped

    logger.info("Loaded %d pages from %s", len(usable), pdf_path.name)
    return usable, skipped


def load_pdf(pdf_path: Path) -> list[Document]:
    """Load extractable text pages from a PDF."""
    usable, _ = _load_pdf_with_stats(pdf_path)
    return usable


def chunk_documents(documents: list[Document]) -> list[Document]:
    """Split pages into overlapping chunks with 1-based page metadata and headers."""
    if not documents:
        return []

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=settings.chunk_size,
        chunk_overlap=settings.chunk_overlap,
        length_function=len,
        separators=["\n\n", "\n", " ", ""],
    )
    chunks = splitter.split_documents(documents)

    per_page: dict[tuple[object, object], int] = {}
    for seq_index, chunk in enumerate(chunks):
        source = str(chunk.metadata.get("source", "unknown"))
        page = chunk.metadata.get("page")
        page_str = display_page(chunk.metadata)
        if page_str.isdigit():
            chunk.metadata["page_number"] = int(page_str)

        key = (source, page)
        per_page[key] = per_page.get(key, -1) + 1
        chunk.metadata["source"] = source
        chunk.metadata["chunk_index"] = per_page[key]
        chunk.metadata["seq_index"] = seq_index
        chunk.metadata["filename"] = Path(source).name

        headed = add_contextual_header(chunk)
        chunk.page_content = headed.page_content

    logger.info("Split documents into %d chunks", len(chunks))
    return chunks


def compute_chunk_id(doc: Document) -> str:
    """Build a deterministic, collision-resistant ID for a chunk."""
    source = str(doc.metadata.get("source", "unknown"))
    page = doc.metadata.get("page", "?")
    seq_index = doc.metadata.get("seq_index", "?")
    page_label = display_page(doc.metadata)
    normalized = " ".join(doc.page_content.split())
    payload = f"{source}|{page}|{seq_index}|{normalized}".encode()
    digest = hashlib.sha256(payload).hexdigest()
    return f"{Path(source).name}:{page_label}:{digest[:16]}"


def index_documents(chunks: list[Document], collection_name: str = "medmind") -> int:
    """Replace stale chunks for the same source files and add new chunks to Chroma."""
    if not chunks:
        return 0

    logger.info("Indexing %d chunks into collection '%s'", len(chunks), collection_name)
    embeddings = get_embeddings()
    vectorstore = Chroma(
        collection_name=collection_name,
        embedding_function=embeddings,
        persist_directory=str(VECTORSTORE_DIR),
    )

    sources = {str(chunk.metadata.get("source", "")) for chunk in chunks}
    for source in sources:
        if not source:
            continue
        existing = vectorstore.get(where={"source": source}, include=[])
        existing_ids = existing.get("ids") or []
        if existing_ids:
            vectorstore.delete(ids=existing_ids)

    ids = [compute_chunk_id(chunk) for chunk in chunks]
    vectorstore.add_documents(documents=chunks, ids=ids)
    load_vectorstore.cache_clear()

    logger.info("Stored %d chunks in ChromaDB at %s", len(chunks), VECTORSTORE_DIR)
    return len(chunks)


def ingest_pdf(pdf_path: Path, collection_name: str = "medmind") -> IngestReport:
    """Run the full PDF ingestion pipeline and return a structured report."""
    pages, skipped = _load_pdf_with_stats(pdf_path)
    chunks = chunk_documents(pages)
    indexed = index_documents(chunks, collection_name)
    return IngestReport(
        filename=pdf_path.name,
        pages_loaded=len(pages),
        pages_skipped=skipped,
        chunks=indexed,
    )


@lru_cache(maxsize=16)
def load_vectorstore(collection_name: str = "medmind") -> Chroma:
    """Load an existing Chroma collection from disk (cached)."""
    return Chroma(
        collection_name=collection_name,
        embedding_function=get_embeddings(),
        persist_directory=str(VECTORSTORE_DIR),
    )


def set_collection_info(name: str, display_name: str, domain: str) -> None:
    """Persist display name, domain, and schema version on a Chroma collection."""
    try:
        client = chromadb.PersistentClient(path=str(VECTORSTORE_DIR))
        collection = client.get_collection(name)
        existing = collection.metadata or {}
        merged = {k: v for k, v in existing.items() if not str(k).startswith("hnsw:")}
        merged.update(
            {
                "display_name": display_name,
                "domain": domain,
                "schema_version": settings.ingestion_schema_version,
            }
        )
        collection.modify(metadata=merged)
    except Exception as exc:
        logger.warning("Could not persist metadata for collection '%s': %s", name, exc)


def get_collection_info(name: str) -> dict:
    """Fetch stored metadata for a Chroma collection, or `{}` if unavailable."""
    try:
        client = chromadb.PersistentClient(path=str(VECTORSTORE_DIR))
        collection = client.get_collection(name)
        return dict(collection.metadata or {})
    except Exception as exc:
        logger.debug("Could not read metadata for collection '%s': %s", name, exc)
        return {}


def list_collections() -> list[str]:
    """Return all collection names in the local Chroma vectorstore."""
    client = chromadb.PersistentClient(path=str(VECTORSTORE_DIR))
    return [col.name for col in client.list_collections()]


def delete_collection(collection_name: str) -> None:
    """Delete a Chroma collection and clear cached vectorstore handles."""
    client = chromadb.PersistentClient(path=str(VECTORSTORE_DIR))
    client.delete_collection(collection_name)
    load_vectorstore.cache_clear()
    logger.info("Deleted collection: %s", collection_name)
