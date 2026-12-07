# Retrieval Evaluation

Use `scripts/evaluate_retrieval.py` to measure **Hit@k** and **MRR** across three retrieval modes on any indexed Chroma collection:

- `baseline`: plain vector similarity search (`top_k`)
- `hybrid`: BM25 + vector MMR fusion + cross-encoder rerank + neighbor window (no LLM calls)
- `full`: complete pipeline including query planning, HyDE, and CRAG grading

## 1. Create a dataset

Copy `eval/sample_questions.jsonl` to your own file (e.g., `eval/my_collection.jsonl`) with one JSON object per line using **1-based** PDF page numbers:

```json
{"question": "What is the recommended starting dose?", "expected_filename": "study.pdf", "expected_page": 3}
```

## 2. Run the benchmark

```bash
uv run python scripts/evaluate_retrieval.py --collection my_expert --dataset eval/my_collection.jsonl --modes baseline hybrid full --k 4
```
