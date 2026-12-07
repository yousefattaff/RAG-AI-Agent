import re

from langchain_core.documents import Document

from src.ingestion import (
    chunk_documents,
    get_collection_info,
    index_documents,
    load_vectorstore,
    set_collection_info,
    slugify_collection_name,
)

CHROMA_NAME_RE = re.compile(r"^[a-zA-Z0-9][a-zA-Z0-9._-]{1,61}[a-zA-Z0-9]$")


def test_slugify_collection_name_handles_edge_cases():
    cases = [
        "Dr. Insulino!",
        "AI",
        "x" * 100,
        "خبير السكري",
        "___...---",
        "a..b",
    ]
    for raw in cases:
        slug = slugify_collection_name(raw)
        assert CHROMA_NAME_RE.match(slug), f"Invalid slug for {raw!r}: {slug!r}"
        assert ".." not in slug

    assert slugify_collection_name("AI").startswith("expert_")
    assert slugify_collection_name("خبير السكري").startswith("expert_")


def test_reindexing_same_source_replaces_stale_chunks(isolated_vectorstore):
    first_pages = [
        Document(
            page_content="Old version first chunk.", metadata={"source": "doc.pdf", "page": 0}
        ),
        Document(
            page_content="Old version second chunk.", metadata={"source": "doc.pdf", "page": 1}
        ),
    ]
    first_chunks = chunk_documents(first_pages)
    assert index_documents(first_chunks, "test_expert") == 2

    second_pages = [
        Document(
            page_content="Updated single chunk only.", metadata={"source": "doc.pdf", "page": 0}
        ),
    ]
    second_chunks = chunk_documents(second_pages)
    assert index_documents(second_chunks, "test_expert") == 1

    store = load_vectorstore("test_expert")
    stored = store.get(include=["documents"])
    assert len(stored["documents"]) == 1
    assert "Updated single chunk only." in stored["documents"][0]


def test_collection_metadata_roundtrip(isolated_vectorstore):
    chunks = chunk_documents(
        [Document(page_content="Sample medical text.", metadata={"source": "m.pdf", "page": 0})]
    )
    index_documents(chunks, "dr_insulino")
    set_collection_info("dr_insulino", "Dr. Insulino", "diabetes research")

    info = get_collection_info("dr_insulino")
    assert info["display_name"] == "Dr. Insulino"
    assert info["domain"] == "diabetes research"
    assert isinstance(info["schema_version"], int)
