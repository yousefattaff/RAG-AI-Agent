"""Pure RAG helpers with no disk or network I/O."""

from __future__ import annotations

import re
from collections.abc import Iterable, Mapping
from pathlib import Path
from typing import Any

from langchain_core.documents import Document

_SENTENCE_SPLIT = re.compile(r"(?<=[.!?])\s+")
_HEADER_PREFIX = re.compile(r"^\[Document:[^\]]*\]\s*\n?")


def display_page(metadata: Mapping[str, Any]) -> str:
    """Return a 1-based page string from chunk metadata."""
    page_number = metadata.get("page_number")
    if isinstance(page_number, int) and not isinstance(page_number, bool) and page_number > 0:
        return str(page_number)
    if isinstance(page_number, str) and page_number.isdigit() and int(page_number) > 0:
        return page_number

    page = metadata.get("page")
    if isinstance(page, int) and not isinstance(page, bool) and page >= 0:
        return str(page + 1)
    if isinstance(page, str) and page.isdigit():
        return str(int(page) + 1)

    return "?"


def strip_contextual_header(text: str) -> str:
    """Remove a leading `[Document: ... | Page: ...]` prefix if present."""
    return _HEADER_PREFIX.sub("", text, count=1).strip()


def add_contextual_header(doc: Document) -> Document:
    """Prepend filename and 1-based page number to chunk text before embedding."""
    source = doc.metadata.get("source", "unknown")
    page_str = display_page(doc.metadata)
    filename = Path(str(source)).name
    header = f"[Document: {filename} | Page: {page_str}]"
    body = doc.page_content.strip()
    if body.startswith("[Document:"):
        return doc
    headed = doc.model_copy()
    headed.page_content = f"{header}\n{body}"
    return headed


def document_key(doc: Document) -> tuple:
    source = str(doc.metadata.get("source", ""))
    page = doc.metadata.get("page", None)
    seq = doc.metadata.get("seq_index", None)
    if seq is None:
        return (source, page, doc.page_content[:80])
    return (source, page, seq)


def unique_documents(docs: Iterable[Document]) -> list[Document]:
    seen: set[tuple] = set()
    out: list[Document] = []
    for doc in docs:
        key = document_key(doc)
        if key in seen:
            continue
        seen.add(key)
        out.append(doc)
    return out


def unique_keep_order(items: Iterable[str]) -> list[str]:
    seen: set[str] = set()
    out: list[str] = []
    for item in items:
        key = item.strip().lower()
        if not key or key in seen:
            continue
        seen.add(key)
        out.append(item)
    return out


def reciprocal_rank_fusion(
    ranked_lists: list[list[Document]],
    k: int = 60,
) -> list[Document]:
    """Combine multiple ranked document lists using Reciprocal Rank Fusion."""
    scores: dict[tuple, float] = {}
    first_doc: dict[tuple, Document] = {}
    for ranked in ranked_lists:
        for rank, doc in enumerate(ranked, start=1):
            key = document_key(doc)
            first_doc.setdefault(key, doc)
            scores[key] = scores.get(key, 0.0) + 1.0 / (k + rank)
    ordered = sorted(scores, key=lambda doc_key: scores[doc_key], reverse=True)
    return [first_doc[key] for key in ordered]


def _drop_leading_overlap(previous: str, current: str, max_overlap: int = 300) -> str:
    """Drop leading text in `current` that duplicates the tail of `previous`."""
    tail = previous[-max_overlap:]
    head = current[:max_overlap]
    limit = min(len(tail), len(head))
    for overlap_len in range(limit, 15, -1):
        if tail.endswith(head[:overlap_len]):
            return current[overlap_len:].lstrip()
    return current


def _format_page_range(docs: list[Document]) -> str:
    """Format a compact 1-based page label such as '3' or '3–4'."""
    nums: list[int] = []
    for doc in docs:
        p = display_page(doc.metadata)
        if p.isdigit():
            nums.append(int(p))
    if not nums:
        return "?"
    low, high = min(nums), max(nums)
    return str(low) if low == high else f"{low}–{high}"


def expand_with_neighbors(
    hits: list[Document],
    corpus: list[Document],
    num_neighbors: int = 1,
) -> list[Document]:
    """Pad each hit with adjacent chunks from the same file without duplicate headers/overlap."""
    by_source: dict[str, dict[int, Document]] = {}
    for doc in corpus:
        source = str(doc.metadata.get("source", ""))
        seq = doc.metadata.get("seq_index")
        if seq is None:
            continue
        by_source.setdefault(source, {})[int(seq)] = doc

    expanded: list[Document] = []
    for hit in hits:
        source = str(hit.metadata.get("source", ""))
        seq = hit.metadata.get("seq_index")
        index = by_source.get(source, {})
        if seq is None or not index:
            copy = hit.model_copy()
            copy.metadata = {**hit.metadata, "page_label": display_page(hit.metadata)}
            expanded.append(copy)
            continue

        seq = int(seq)
        window_docs = [
            index[i] for i in range(seq - num_neighbors, seq + num_neighbors + 1) if i in index
        ]
        if not window_docs:
            window_docs = [hit]

        parts: list[str] = []
        for neighbor in window_docs:
            body = strip_contextual_header(neighbor.page_content)
            if parts and body:
                body = _drop_leading_overlap(parts[-1], body)
            if body:
                parts.append(body)

        merged = hit.model_copy()
        merged.page_content = (
            "\n\n".join(parts) if parts else strip_contextual_header(hit.page_content)
        )
        merged.metadata = {
            **hit.metadata,
            "page_label": _format_page_range(window_docs),
        }
        expanded.append(merged)
    return unique_documents(expanded)


def compress_chunk(
    query: str,
    text: str,
    max_sentences: int = 10,
    min_chars: int = 0,
) -> str:
    """Trim long chunks to query-relevant sentences while preserving numeric facts."""
    if min_chars > 0 and len(text) < min_chars:
        return text

    sentences = [s.strip() for s in _SENTENCE_SPLIT.split(text) if s.strip()]
    if len(sentences) <= 2:
        return text

    terms = {t.lower() for t in re.findall(r"[A-Za-z0-9]+", query) if len(t) > 2}
    if not terms:
        return text

    scored: list[tuple[int, str]] = []
    numeric_must_keep: set[str] = set()
    for sentence in sentences:
        tokens = {t.lower() for t in re.findall(r"[A-Za-z0-9]+", sentence)}
        overlap = len(terms & tokens)
        if overlap:
            scored.append((overlap, sentence))
            if any(ch.isdigit() for ch in sentence):
                numeric_must_keep.add(sentence)

    if not scored:
        return text

    scored.sort(key=lambda item: item[0], reverse=True)
    kept_set = set(numeric_must_keep)
    for _, sentence in scored:
        if len(kept_set) >= max_sentences and sentence not in kept_set:
            continue
        kept_set.add(sentence)
        if len(kept_set) >= max_sentences and len(kept_set) >= len(numeric_must_keep):
            break

    ordered = [s for s in sentences if s in kept_set]
    return " ".join(ordered)
