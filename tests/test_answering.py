from langchain_core.documents import Document
from langchain_core.messages import AIMessage, HumanMessage

from src.answering import (
    NOT_FOUND,
    answer,
    build_prompt,
    build_sources,
    format_context,
    to_chat_history,
)


def test_build_prompt_allows_braces_in_domain():
    prompt = build_prompt()
    formatted = prompt.format_messages(
        domain="clinical {endocrinology} research",
        context="[Source 1: study.pdf · p. 2]\nInsulin lowers glucose.",
        history=[],
        question="What does insulin do?",
    )
    assert "clinical {endocrinology} research" in formatted[0].content


def test_to_chat_history_keeps_trailing_nonempty_turns():
    messages = [
        {"role": "user", "content": "first"},
        {"role": "assistant", "content": ""},
        {"role": "user", "content": "second"},
        {"role": "assistant", "content": "reply two"},
    ]
    history = to_chat_history(messages, turns=3)
    assert len(history) == 2
    assert isinstance(history[0], HumanMessage)
    assert history[0].content == "second"
    assert isinstance(history[1], AIMessage)
    assert history[1].content == "reply two"


def test_format_context_numbers_sources_without_scores():
    docs = [
        Document(
            page_content="[Document: a.pdf | Page: 3]\nBody text here.",
            metadata={"source": "a.pdf", "page_number": 3, "rerank_score": 0.99},
        )
    ]
    ctx = format_context(docs)
    assert "[Source 1: a.pdf · p. 3]" in ctx
    assert "0.99" not in ctx
    assert "[Document:" not in ctx


def test_answer_returns_not_found_when_no_docs():
    assert answer("anything", [], "medicine") == NOT_FOUND


def test_build_sources_strips_header_and_numbers():
    docs = [
        Document(
            page_content="[Document: study.pdf | Page: 5]\nDosage is 500 mg.",
            metadata={"source": "study.pdf", "page_number": 5, "rerank_score": 0.85},
        )
    ]
    sources = build_sources(docs)
    assert len(sources) == 1
    assert sources[0]["index"] == 1
    assert sources[0]["page"] == "5"
    assert not sources[0]["excerpt"].startswith("[Document:")
