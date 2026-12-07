from langchain_core.documents import Document

from src.evaluation import doc_identifier, hit_rate_at_k, load_eval_cases, mrr


def test_hit_rate_and_mrr_scalar():
    assert hit_rate_at_k([2, 3, 1], 3, k=2) == 1.0
    assert hit_rate_at_k([2, 3, 1], 1, k=2) == 0.0
    assert mrr([2, 3, 1], 3) == 0.5
    assert mrr([2, 3, 1], 9) == 0.0


def test_doc_identifier_and_range_matching():
    doc = Document(
        page_content="x",
        metadata={"filename": "paper.pdf", "page_label": "3–4"},
    )
    ranked = [doc_identifier(doc)]
    assert hit_rate_at_k(ranked, ("paper.pdf", 4), k=1) == 1.0
    assert hit_rate_at_k(ranked, ("paper.pdf", 5), k=1) == 0.0
    assert mrr(ranked, ("paper.pdf", 3)) == 1.0


def test_load_eval_cases_reads_jsonl(tmp_path):
    p = tmp_path / "eval.jsonl"
    p.write_text(
        '{"question": "Q1", "expected_filename": "a.pdf", "expected_page": 2}\n',
        encoding="utf-8",
    )
    cases = load_eval_cases(p)
    assert len(cases) == 1
    assert cases[0].expected_filename == "a.pdf"
    assert cases[0].expected_page == 2
