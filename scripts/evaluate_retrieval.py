"""CLI runner to benchmark baseline, hybrid, and full CRAG retrieval modes."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.evaluation import evaluate_modes, format_markdown_table, load_eval_cases  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser(description="Evaluate RAG-AI-Agent retrieval modes.")
    parser.add_argument("--collection", required=True, help="Chroma collection name to query")
    parser.add_argument(
        "--dataset",
        type=Path,
        default=Path("eval/sample_questions.jsonl"),
        help="Path to JSONL evaluation dataset",
    )
    parser.add_argument(
        "--modes",
        nargs="+",
        default=["baseline", "hybrid", "full"],
        choices=["baseline", "hybrid", "full"],
        help="Retrieval modes to compare",
    )
    parser.add_argument("--k", type=int, default=4, help="Cutoff k for Hit@k")
    args = parser.parse_args()

    cases = load_eval_cases(args.dataset)
    if not cases:
        print(f"No evaluation cases found in {args.dataset}", file=sys.stderr)
        return 1

    results = evaluate_modes(args.collection, cases, modes=args.modes, k=args.k)
    print(format_markdown_table(results, k=args.k))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
