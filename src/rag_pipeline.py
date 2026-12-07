"""Multi-stage CRAG retrieval pipeline with per-stage tracing and caching."""

from __future__ import annotations

import logging
import time
from dataclasses import dataclass, field
from functools import lru_cache
from typing import TYPE_CHECKING

from langchain_community.retrievers import BM25Retriever
from langchain_core.documents import Document
from langchain_core.prompts import ChatPromptTemplate
from pydantic import BaseModel, Field

from config import settings
from src.ingestion import get_embeddings, load_vectorstore
from src.llm import get_groq_llm
from src.rag_utils import (
    compress_chunk,
    expand_with_neighbors,
    reciprocal_rank_fusion,
    unique_keep_order,
)

if TYPE_CHECKING:
    from sentence_transformers import CrossEncoder

logger = logging.getLogger(__name__)


class QueryPlan(BaseModel):
    """Structured query expansions generated in a single fast LLM call."""

    rewritten_query: str = Field(description="More specific retrieval query")
    step_back_query: str = Field(description="Broader background query")
    sub_queries: list[str] = Field(
        default_factory=list,
        description="2-3 simpler sub-questions",
    )
    hypothetical_document: str = Field(
        description="Short hypothetical answer passage for HyDE retrieval",
    )


class DocGrades(BaseModel):
    """Per-chunk relevance scores returned by the CRAG grader."""

    scores: list[float] = Field(
        description="Relevance of each numbered chunk to the question, 0 to 1",
    )


@dataclass(frozen=True)
class StageTiming:
    """Wall-clock duration of one pipeline stage in milliseconds."""

    name: str
    ms: float


@dataclass(frozen=True)
class RetrievalTrace:
    """Observable diagnostics for a single retrieval pass."""

    plan: QueryPlan
    queries: list[str]
    candidates: int
    reranked: int
    graded: int
    abstained: bool
    timings: list[StageTiming] = field(default_factory=list)

    def to_dict(self) -> dict:
        """Serialize trace into plain JSON-compatible types for session history."""
        return {
            "rewritten_query": self.plan.rewritten_query,
            "step_back_query": self.plan.step_back_query,
            "sub_queries": list(self.plan.sub_queries),
            "queries": list(self.queries),
            "candidates": self.candidates,
            "reranked": self.reranked,
            "graded": self.graded,
            "abstained": self.abstained,
            "timings": [{"name": t.name, "ms": round(t.ms, 1)} for t in self.timings],
        }


@dataclass(frozen=True)
class RetrievalResult:
    """Retrieved context chunks paired with execution trace."""

    documents: list[Document]
    trace: RetrievalTrace


def _cheap_llm():
    return get_groq_llm(temperature=0.0, model=settings.agent_groq_model)


def plan_query(question: str, history: list[dict] | None = None) -> QueryPlan:
    """Rewrite, step-back, decompose, and invent a HyDE passage in one call."""
    history_block = ""
    if history:
        turns = []
        for msg in history[-settings.history_turns :]:
            role = msg.get("role", "user")
            content = msg.get("content", "")
            if content:
                turns.append(f"{role}: {content}")
        if turns:
            history_block = "Recent conversation:\n" + "\n".join(turns) + "\n\n"

    prompt = ChatPromptTemplate.from_messages(
        [
            (
                "system",
                "You improve retrieval queries for a document RAG system. "
                "Use conversation history if the latest question is a follow-up. "
                "Keep the hypothetical document short (under 800 characters) and "
                "in the style of a textbook passage, not a chatbot answer.",
            ),
            ("human", history_block + "Latest question: {question}"),
        ]
    )
    try:
        chain = prompt | _cheap_llm().with_structured_output(QueryPlan)
        plan = chain.invoke({"question": question})
        if not plan.rewritten_query:
            plan.rewritten_query = question
        plan.sub_queries = [q for q in plan.sub_queries if q.strip()][:3]
        return plan
    except Exception as exc:
        logger.warning("Query planning failed, using original question: %s", exc)
        return QueryPlan(
            rewritten_query=question,
            step_back_query=question,
            sub_queries=[],
            hypothetical_document=question,
        )


@lru_cache(maxsize=16)
def _collection_corpus(collection_name: str) -> tuple[Document, ...]:
    store = load_vectorstore(collection_name)
    data = store.get(include=["metadatas", "documents"])
    documents = data.get("documents") or []
    metadatas = data.get("metadatas") or [{}] * len(documents)
    docs = [
        Document(page_content=text or "", metadata=meta or {})
        for text, meta in zip(documents, metadatas, strict=False)
        if text
    ]
    return tuple(docs)


@lru_cache(maxsize=16)
def _bm25_index(collection_name: str) -> BM25Retriever | None:
    corpus = list(_collection_corpus(collection_name))
    if not corpus:
        return None
    retriever = BM25Retriever.from_documents(corpus)
    retriever.k = settings.retrieval_candidate_k
    return retriever


def clear_retrieval_caches() -> None:
    """Reset cached vectorstore handles, corpora, and BM25 indices."""
    load_vectorstore.cache_clear()
    _collection_corpus.cache_clear()
    _bm25_index.cache_clear()


@lru_cache(maxsize=1)
def load_cross_encoder() -> CrossEncoder:
    """Load and cache the cross-encoder reranker model."""
    from sentence_transformers import CrossEncoder

    logger.info("Loading cross-encoder %s", settings.cross_encoder_model)
    return CrossEncoder(settings.cross_encoder_model)


def warm_up() -> None:
    """Preload local embedding and cross-encoder models."""
    get_embeddings()
    load_cross_encoder()


def _vector_candidates(collection_name: str, query: str, k: int) -> list[Document]:
    store = load_vectorstore(collection_name)
    fetch_k = max(k * 4, settings.retrieval_fetch_k)
    try:
        return store.max_marginal_relevance_search(query, k=k, fetch_k=fetch_k)
    except Exception as exc:
        logger.warning("MMR search failed, falling back to similarity: %s", exc)
        return store.similarity_search(query, k=k)


def _bm25_candidates(collection_name: str, query: str, k: int) -> list[Document]:
    retriever = _bm25_index(collection_name)
    if retriever is None:
        return []
    if k <= retriever.k:
        return retriever.invoke(query)[:k]
    corpus = list(_collection_corpus(collection_name))
    if not corpus:
        return []
    temp = BM25Retriever.from_documents(corpus)
    temp.k = k
    return temp.invoke(query)


def _merge_query_candidates(
    collection_name: str,
    question: str,
    plan: QueryPlan,
    k: int,
) -> tuple[list[Document], list[str]]:
    raw_queries = [question, plan.rewritten_query, plan.step_back_query, *plan.sub_queries]
    queries = unique_keep_order(q for q in raw_queries if q and q.strip())
    ranked_lists: list[list[Document]] = []

    for q in queries:
        ranked_lists.append(_vector_candidates(collection_name, q, k))
        ranked_lists.append(_bm25_candidates(collection_name, q, k))

    if plan.hypothetical_document and plan.hypothetical_document.strip() != question.strip():
        store = load_vectorstore(collection_name)
        ranked_lists.append(store.similarity_search(plan.hypothetical_document, k=k))

    return reciprocal_rank_fusion(ranked_lists), queries


def rerank_cross_encoder(
    query: str,
    docs: list[Document],
    top_n: int,
) -> list[Document]:
    """Re-score candidate chunks with a cross-encoder and keep the top `top_n`."""
    if not docs:
        return []
    if len(docs) == 1:
        return docs[:top_n]
    try:
        model = load_cross_encoder()
        pairs = [[query, doc.page_content[:4000]] for doc in docs]
        scores = model.predict(pairs)
        ranked = sorted(
            zip(docs, scores, strict=False), key=lambda item: float(item[1]), reverse=True
        )
        out: list[Document] = []
        for doc, score in ranked[:top_n]:
            copy = doc.model_copy()
            copy.metadata = {**doc.metadata, "rerank_score": float(score)}
            out.append(copy)
        return out
    except Exception as exc:
        logger.warning("Cross-encoder rerank failed: %s", exc)
        return docs[:top_n]


def grade_documents(query: str, docs: list[Document]) -> list[Document]:
    """Drop chunks scored below `relevance_threshold`; return `[]` to abstain."""
    if not docs:
        return []
    numbered = "\n\n".join(f"[{i}] {doc.page_content[:1200]}" for i, doc in enumerate(docs))
    prompt = ChatPromptTemplate.from_messages(
        [
            (
                "system",
                "Score how relevant each numbered chunk is to the question. "
                "Use 0 for unrelated, 1 for directly useful. "
                "Return one score per chunk, in the same order.",
            ),
            ("human", "Question: {question}\n\nChunks:\n{chunks}"),
        ]
    )
    try:
        chain = prompt | _cheap_llm().with_structured_output(DocGrades)
        grades = chain.invoke({"question": query, "chunks": numbered})
        scores = list(grades.scores)
        kept: list[Document] = []
        for i, doc in enumerate(docs):
            score = float(scores[i]) if i < len(scores) else 0.0
            if score >= settings.relevance_threshold:
                copy = doc.model_copy()
                copy.metadata = {**doc.metadata, "relevance_grade": score}
                kept.append(copy)
        if kept:
            return kept
        if settings.abstain_when_ungrounded:
            return []
        return docs[:1]
    except Exception as exc:
        logger.warning("Document grading failed, failing open with reranked docs: %s", exc)
        return docs


def retrieve(
    question: str,
    collection_name: str,
    history: list[dict] | None = None,
    *,
    plan_override: QueryPlan | None = None,
    enable_grading: bool = True,
) -> RetrievalResult:
    """Run the full multi-stage retrieval pipeline and return docs with trace timings."""
    k = settings.retrieval_candidate_k
    top_k = settings.retrieval_top_k
    timings: list[StageTiming] = []

    t0 = time.perf_counter()
    plan = plan_override if plan_override is not None else plan_query(question, history)
    timings.append(StageTiming("plan", (time.perf_counter() - t0) * 1000))
    logger.info(
        "Query plan rewritten=%r step_back=%r sub=%s",
        plan.rewritten_query,
        plan.step_back_query,
        plan.sub_queries,
    )

    t1 = time.perf_counter()
    fused, queries = _merge_query_candidates(collection_name, question, plan, k)
    timings.append(StageTiming("fusion", (time.perf_counter() - t1) * 1000))

    if not fused:
        trace = RetrievalTrace(
            plan=plan,
            queries=queries,
            candidates=0,
            reranked=0,
            graded=0,
            abstained=True,
            timings=timings,
        )
        return RetrievalResult(documents=[], trace=trace)

    search_query = plan.rewritten_query or question

    t2 = time.perf_counter()
    reranked = rerank_cross_encoder(search_query, fused, top_n=top_k)
    timings.append(StageTiming("rerank", (time.perf_counter() - t2) * 1000))

    t3 = time.perf_counter()
    corpus = list(_collection_corpus(collection_name))
    enriched = expand_with_neighbors(reranked, corpus, num_neighbors=settings.context_neighbors)
    timings.append(StageTiming("neighbors", (time.perf_counter() - t3) * 1000))

    t4 = time.perf_counter()
    graded = grade_documents(search_query, enriched) if enable_grading else enriched
    timings.append(StageTiming("grade", (time.perf_counter() - t4) * 1000))

    abstained = len(graded) == 0
    t5 = time.perf_counter()
    compressed: list[Document] = []
    for doc in graded:
        copy = doc.model_copy()
        copy.page_content = compress_chunk(
            search_query,
            doc.page_content,
            min_chars=settings.compression_min_chars,
        )
        compressed.append(copy)
    timings.append(StageTiming("compress", (time.perf_counter() - t5) * 1000))

    trace = RetrievalTrace(
        plan=plan,
        queries=queries,
        candidates=len(fused),
        reranked=len(reranked),
        graded=len(graded),
        abstained=abstained,
        timings=timings,
    )
    return RetrievalResult(documents=compressed, trace=trace)
