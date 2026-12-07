"""Grounded answer generation, streaming, prompt construction, and source formatting."""

from __future__ import annotations

from collections.abc import Iterator
from pathlib import Path

from langchain_core.documents import Document
from langchain_core.messages import AIMessage, BaseMessage, HumanMessage
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder

from config import settings
from src.llm import get_groq_llm
from src.rag_utils import display_page, strip_contextual_header

NOT_FOUND = "I couldn't find this in the provided documents."


def build_prompt() -> ChatPromptTemplate:
    """Build the grounded RAG prompt with safe template variables and history."""
    return ChatPromptTemplate.from_messages(
        [
            (
                "system",
                "You are an expert AI assistant specializing in {domain}.\n\n"
                "Answer ONLY using the retrieved document context below.\n"
                "If the context does not contain enough information, "
                f'respond verbatim with:\n"{NOT_FOUND}"\n\n'
                "Rules:\n"
                "- Never rely on outside or training knowledge.\n"
                "- Cite supporting sources inline as (filename, p. X).\n"
                "- Be concise, accurate, and direct.\n"
                "- Use the conversation history only to resolve follow-up references.\n\n"
                "Context:\n{context}",
            ),
            MessagesPlaceholder("history"),
            ("human", "{question}"),
        ]
    )


def _doc_filename(doc: Document) -> str:
    source = doc.metadata.get("filename") or doc.metadata.get("source") or "unknown"
    return Path(str(source)).name


def _doc_page_label(doc: Document) -> str:
    label = doc.metadata.get("page_label")
    if isinstance(label, str) and label.strip():
        return label.strip()
    return display_page(doc.metadata)


def format_context(docs: list[Document]) -> str:
    """Format retrieved chunks with numbered citations and no scoring noise."""
    blocks: list[str] = []
    for index, doc in enumerate(docs, start=1):
        filename = _doc_filename(doc)
        page_label = _doc_page_label(doc)
        text = strip_contextual_header(doc.page_content)
        blocks.append(f"[Source {index}: {filename} · p. {page_label}]\n{text}")
    return "\n\n---\n\n".join(blocks)


def to_chat_history(
    messages: list[dict] | None,
    turns: int | None = None,
) -> list[BaseMessage]:
    """Convert the most recent chat dicts to LangChain messages, skipping blanks."""
    if not messages:
        return []
    limit = settings.history_turns if turns is None else turns
    if limit <= 0:
        return []

    history: list[BaseMessage] = []
    for msg in messages[-limit:]:
        role = msg.get("role")
        content = str(msg.get("content") or "").strip()
        if not content:
            continue
        if role == "user":
            history.append(HumanMessage(content=content))
        elif role == "assistant":
            history.append(AIMessage(content=content))
    return history


def _answer_chain():
    return build_prompt() | get_groq_llm(temperature=0.1) | StrOutputParser()


def answer(
    question: str,
    docs: list[Document],
    domain: str,
    history: list[dict] | None = None,
) -> str:
    """Generate a grounded answer from retrieved documents or abstain."""
    if not docs:
        return NOT_FOUND
    return _answer_chain().invoke(
        {
            "domain": domain,
            "context": format_context(docs),
            "history": to_chat_history(history),
            "question": question,
        }
    )


def stream_answer(
    question: str,
    docs: list[Document],
    domain: str,
    history: list[dict] | None = None,
) -> Iterator[str]:
    """Stream a grounded answer token by token from retrieved documents."""
    if not docs:
        yield NOT_FOUND
        return
    yield from _answer_chain().stream(
        {
            "domain": domain,
            "context": format_context(docs),
            "history": to_chat_history(history),
            "question": question,
        }
    )


def build_sources(docs: list[Document]) -> list[dict]:
    """Build UI-friendly source citation dictionaries with header-stripped excerpts."""
    sources: list[dict] = []
    for index, doc in enumerate(docs, start=1):
        clean_text = strip_contextual_header(doc.page_content)
        excerpt = clean_text[:240] + ("..." if len(clean_text) > 240 else "")
        sources.append(
            {
                "index": index,
                "filename": _doc_filename(doc),
                "page": _doc_page_label(doc),
                "excerpt": excerpt,
                "rerank_score": doc.metadata.get("rerank_score"),
                "relevance_grade": doc.metadata.get("relevance_grade"),
            }
        )
    return sources
