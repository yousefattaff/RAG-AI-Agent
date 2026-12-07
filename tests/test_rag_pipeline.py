from langchain_core.documents import Document

import src.rag_pipeline as rag_pipeline
from src.ingestion import chunk_documents, index_documents
from src.rag_pipeline import QueryPlan, retrieve
from src.rag_utils import (
    add_contextual_header,
    compress_chunk,
    display_page,
    document_key,
    expand_with_neighbors,
    reciprocal_rank_fusion,
    unique_documents,
)


def test_display_page_prefers_page_number_and_converts_zero_based():
    assert display_page({"page_number": 4, "page": 3}) == "4"
    assert display_page({"page": 0}) == "1"
    assert display_page({}) == "?"


def test_contextual_header_prefixes_filename_and_one_based_page():
    doc = Document(
        page_content="Insulin lowers blood glucose.",
        metadata={"source": r"C:\papers\study.pdf", "page": 3},
    )
    headed = add_contextual_header(doc)
    assert headed.page_content.startswith("[Document: study.pdf | Page: 4]")
    assert "Insulin lowers blood glucose." in headed.page_content


def test_document_key_uses_source_page_and_index():
    doc = Document(
        page_content="x",
        metadata={"source": "a.pdf", "page": 1, "seq_index": 4},
    )
    assert document_key(doc) == ("a.pdf", 1, 4)


def test_unique_documents_keeps_first_occurrence():
    a = Document(page_content="same", metadata={"source": "a.pdf", "page": 1, "seq_index": 0})
    b = Document(page_content="same", metadata={"source": "a.pdf", "page": 1, "seq_index": 0})
    c = Document(page_content="other", metadata={"source": "a.pdf", "page": 2, "seq_index": 1})
    result = unique_documents([a, b, c])
    assert len(result) == 2
    assert result[0] is a
    assert result[1] is c


def test_reciprocal_rank_fusion_promotes_docs_in_both_lists():
    shared = Document(page_content="both", metadata={"source": "s.pdf", "page": 1, "seq_index": 0})
    only_vec = Document(page_content="vec", metadata={"source": "s.pdf", "page": 1, "seq_index": 1})
    only_kw = Document(page_content="kw", metadata={"source": "s.pdf", "page": 1, "seq_index": 2})

    fused = reciprocal_rank_fusion([[only_vec, shared], [only_kw, shared]], k=60)
    assert fused[0].page_content == "both"


def test_expand_with_neighbors_strips_headers_dedups_overlap_and_sets_page_label():
    shared_overlap = "shared overlap boundary text between chunks."
    corpus = [
        Document(
            page_content=f"[Document: s.pdf | Page: 1]\nFirst part ends with {shared_overlap}",
            metadata={"source": "s.pdf", "page": 0, "page_number": 1, "seq_index": 0},
        ),
        Document(
            page_content=f"[Document: s.pdf | Page: 2]\n{shared_overlap} Second part continues.",
            metadata={"source": "s.pdf", "page": 1, "page_number": 2, "seq_index": 1},
        ),
    ]
    expanded = expand_with_neighbors([corpus[0]], corpus, num_neighbors=1)
    assert len(expanded) == 1
    assert expanded[0].metadata["page_label"] == "1–2"
    assert "[Document:" not in expanded[0].page_content
    assert expanded[0].page_content.count(shared_overlap) == 1


def test_compress_chunk_respects_min_chars_and_preserves_numeric_facts():
    short_text = "Short note. Another unrelated sentence. Yet another line."
    assert compress_chunk("insulin", short_text, min_chars=200) == short_text

    text = (
        "Intro sentence one without numbers. "
        "Another filler sentence about weather. "
        "Insulin dose is 10 mg daily for adults. "
        "Closing remark with no relevance."
    )
    compressed = compress_chunk("what is insulin", text, max_sentences=1, min_chars=0)
    assert "10 mg daily" in compressed


class _FakeCrossEncoder:
    def predict(self, pairs):
        return [0.9 if "Metformin" in pair[1] else 0.2 for pair in pairs]


def test_retrieve_returns_trace_and_abstains_when_grader_rejects(isolated_vectorstore, monkeypatch):
    pages = [
        Document(
            page_content="Metformin is first-line therapy for type 2 diabetes.",
            metadata={"source": "guide.pdf", "page": 0},
        ),
        Document(
            page_content="Regular HbA1c monitoring helps assess glycemic control.",
            metadata={"source": "guide.pdf", "page": 1},
        ),
    ]
    index_documents(chunk_documents(pages), "med_kb")

    monkeypatch.setattr(
        rag_pipeline,
        "plan_query",
        lambda q, history=None: QueryPlan(
            rewritten_query="Metformin first-line therapy",
            step_back_query="diabetes medications",
            sub_queries=[],
            hypothetical_document="Metformin treats type 2 diabetes.",
        ),
    )
    monkeypatch.setattr(rag_pipeline, "load_cross_encoder", lambda: _FakeCrossEncoder())
    monkeypatch.setattr(rag_pipeline, "grade_documents", lambda q, docs: docs)

    res = retrieve("What is first-line therapy?", "med_kb")
    assert res.documents
    assert res.trace.abstained is False
    assert [t.name for t in res.trace.timings] == [
        "plan",
        "fusion",
        "rerank",
        "neighbors",
        "grade",
        "compress",
    ]

    monkeypatch.setattr(rag_pipeline, "grade_documents", lambda q, docs: [])
    abstained = retrieve("What is the price of gold?", "med_kb")
    assert abstained.documents == []
    assert abstained.trace.abstained is True
    assert abstained.trace.graded == 0


def test_grade_documents_abstains_when_all_scores_below_threshold(monkeypatch):
    from langchain_core.runnables import RunnableLambda

    class _FakeLLM:
        def with_structured_output(self, schema):
            return RunnableLambda(lambda _: rag_pipeline.DocGrades(scores=[0.1, 0.2]))

    monkeypatch.setattr(rag_pipeline, "_cheap_llm", lambda: _FakeLLM())
    docs = [
        Document(page_content="Irrelevant chunk A", metadata={"source": "a.pdf", "page": 0}),
        Document(page_content="Irrelevant chunk B", metadata={"source": "a.pdf", "page": 1}),
    ]
    assert rag_pipeline.grade_documents("unrelated question", docs) == []
