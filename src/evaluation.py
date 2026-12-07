"""Retrieval evaluation metrics (Hit@k, MRR) and baseline/hybrid/full runners."""

from __future__ import annotations

import json
import time
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

from langchain_core.documents import Document

from src.ingestion import load_vectorstore
from src.rag_pipeline import QueryPlan, retrieve
from src.rag_utils import display_page


@dataclass(frozen=True)
class EvalCase:
    """One labeled retrieval test case expecting a file and 1-based page."""

    question: str
    expected_filename: str
    expected_page: int


@dataclass(frozen=True)
class ModeResult:
    """Aggregated retrieval evaluation scores for one pipeline mode."""

    mode: str
    cases: int
    hit_rate: float
    mrr: float
    abstained: int
    avg_ms: float


def _item_matches(item: object, expected: object) -> bool:
    if (
        isinstance(item, tuple)
        and isinstance(expected, tuple)
        and len(item) == 2
        and len(expected) == 2
    ):
        item_file, item_pages = item
        exp_file, exp_page = expected
        if str(item_file) != str(exp_file):
            return False
        if isinstance(item_pages, (set, frozenset, list, tuple)):
            return exp_page in item_pages
        return item_pages == exp_page
    if isinstance(item, (set, frozenset)):
        return expected in item
    return item == expected


def hit_rate_at_k(ranked_pages: Sequence[object], expected: object, k: int) -> float:
    """Return 1.0 if `expected` appears within the top `k` ranked items, else 0.0."""
    if k <= 0:
        return 0.0
    for item in ranked_pages[:k]:
        if _item_matches(item, expected):
            return 1.0
    return 0.0


def mrr(ranked_pages: Sequence[object], expected: object) -> float:
    """Return reciprocal rank (1 / 1-based position) of first match, or 0.0."""
    for idx, item in enumerate(ranked_pages, start=1):
        if _item_matches(item, expected):
            return 1.0 / idx
    return 0.0


def doc_pages(doc: Document) -> set[int]:
    """Extract all 1-based page integers covered by a retrieved chunk or window."""
    label = doc.metadata.get("page_label")
    if isinstance(label, str) and label.strip():
        parts = [p.strip() for p in label.replace("-", "–").split("–") if p.strip().isdigit()]
        if len(parts) == 2:
            low, high = int(parts[0]), int(parts[1])
            return set(range(min(low, high), max(low, high) + 1))
        if len(parts) == 1:
            return {int(parts[0])}
    page_str = display_page(doc.metadata)
    return {int(page_str)} if page_str.isdigit() else set()


def doc_identifier(doc: Document) -> tuple[str, frozenset[int]]:
    """Return `(filename, pages_set)` for matching against an `EvalCase`."""
    source = doc.metadata.get("filename") or doc.metadata.get("source") or "unknown"
    return (Path(str(source)).name, frozenset(doc_pages(doc)))


def load_eval_cases(dataset_path: Path) -> list[EvalCase]:
    """Load `EvalCase` entries from a JSONL file."""
    cases: list[EvalCase] = []
    for raw_line in dataset_path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        payload = json.loads(line)
        cases.append(
            EvalCase(
                question=str(payload["question"]),
                expected_filename=str(payload["expected_filename"]),
                expected_page=int(payload["expected_page"]),
            )
        )
    return cases


def _run_case(
    mode: str, collection_name: str, question: str, k: int
) -> tuple[list[Document], bool]:
    if mode == "baseline":
        store = load_vectorstore(collection_name)
        docs = store.similarity_search(question, k=k)
        return docs, len(docs) == 0

    if mode == "hybrid":
        no_llm_plan = QueryPlan(
            rewritten_query=question,
            step_back_query="",
            sub_queries=[],
            hypothetical_document="",
        )
        result = retrieve(
            question,
            collection_name,
            plan_override=no_llm_plan,
            enable_grading=False,
        )
        return result.documents[:k], result.trace.abstained

    if mode == "full":
        result = retrieve(question, collection_name)
        return result.documents[:k], result.trace.abstained

    raise ValueError(f"Unknown evaluation mode: {mode}")


def evaluate_modes(
    collection_name: str,
    cases: list[EvalCase],
    modes: Sequence[str] = ("baseline", "hybrid", "full"),
    k: int = 4,
) -> list[ModeResult]:
    """Run all requested retrieval modes over `cases` and compute Hit@k and MRR."""
    summaries: list[ModeResult] = []
    for mode in modes:
        hits = 0.0
        rr_sum = 0.0
        abstained_count = 0
        elapsed_ms = 0.0

        for case in cases:
            t0 = time.perf_counter()
            docs, abstained = _run_case(mode, collection_name, case.question, k)
            elapsed_ms += (time.perf_counter() - t0) * 1000
            if abstained:
                abstained_count += 1

            ranked = [doc_identifier(d) for d in docs]
            expected = (case.expected_filename, case.expected_page)
            hits += hit_rate_at_k(ranked, expected, k)
            rr_sum += mrr(ranked, expected)

        total = len(cases)
        summaries.append(
            ModeResult(
                mode=mode,
                cases=total,
                hit_rate=(hits / total) if total else 0.0,
                mrr=(rr_sum / total) if total else 0.0,
                abstained=abstained_count,
                avg_ms=(elapsed_ms / total) if total else 0.0,
            )
        )
    return summaries


def format_markdown_table(results: Sequence[ModeResult], k: int) -> str:
    """Format evaluation results as a Markdown summary table."""
    lines = [
        f"| Mode | Cases | Hit@{k} | MRR | Abstained | Avg Latency (ms) |",
        "| --- | ---: | ---: | ---: | ---: | ---: |",
    ]
    for row in results:
        lines.append(
            f"| {row.mode} | {row.cases} | {row.hit_rate:.3f} | "
            f"{row.mrr:.3f} | {row.abstained} | {row.avg_ms:.1f} |"
        )
    return "\n".join(lines)
