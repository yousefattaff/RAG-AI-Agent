# RAG-AI-Agent

**Grounded PDF question answering with a multi-stage agentic retrieval pipeline: query planning, HyDE, hybrid BM25 + vector fusion, cross-encoder reranking, CRAG grading, and 1-based page citations.**

[![CI](https://github.com/yousefattaff/RAG-AI-Agent/actions/workflows/ci.yml/badge.svg)](https://github.com/yousefattaff/RAG-AI-Agent/actions/workflows/ci.yml)
![Python 3.12](https://img.shields.io/badge/Python-3.12-3776AB?logo=python&logoColor=white)
![Streamlit](https://img.shields.io/badge/UI-Streamlit-FF4B4B?logo=streamlit&logoColor=white)
![LangChain](https://img.shields.io/badge/Orchestration-LangChain-1C3C3C)
![ChromaDB](https://img.shields.io/badge/Vector%20DB-ChromaDB-FF6F00)
![Groq](https://img.shields.io/badge/Inference-Groq-F55036)

![RAG-AI-Agent Interface](ImagesForReadme/raf_dark_page-0001.jpg)

---

## Why I built it

Most PDF chat demos embed raw paragraphs into a vector store, pull the top 3 cosine hits, and let the LLM guess when the answer isn't there. I built **RAG-AI-Agent** to implement production-minded retrieval engineering instead: isolating each expert as its own persistent Chroma collection, combining dense and lexical search, reranking locally, grading relevance before generation, and abstaining rather than hallucinating.

I am **Yousef Alsayed**. Rather than wrapping demo notebooks verbatim, I adapted the techniques that fit a local-first Python + Chroma + Groq stack into clean, modular, testable modules.

---

## What it does

- **Isolated Domain Experts:** Upload one or more text PDFs, give the expert a human-friendly name (safely slugified to Chroma's collection rules) and domain, and index it to disk.
- **Persistent Metadata & Safe Lifecycle:** Expert display names, domains, and schema versions are stored on the Chroma collection itself—loading an expert pre-fills its domain, and deletion requires explicit confirmation.
- **Agentic CRAG Retrieval Pipeline:** Expands follow-up queries with conversation history, runs hybrid MMR + BM25 search with Reciprocal Rank Fusion, reranks locally with a cross-encoder, expands neighbor context, grades chunk relevance, and abstains cleanly when evidence is insufficient.
- **Streaming Grounded Answers & Traceability:** Streams answers token by token with inline `(filename, p. X)` citations, a collapsible **Sources** drawer, and a **How this answer was found** diagnostics drawer (queries, stage counts, and millisecond timings).
- **Optional Neural Voice:** Toggle Edge TTS (`en-US`, `en-GB`, `ar-EG` voices) to read answers aloud.

> **Rebuild older experts:** Schema v2 adds 1-based `page_number` metadata and `seq_index` neighbor linking. Loading an expert indexed before this upgrade displays a warning prompting you to rebuild it for page-accurate citations and neighbor expansion.

---

## Architecture

### Ingestion flow

```mermaid
flowchart TD
    UI["Streamlit Sidebar (Upload PDFs)"] --> Slug["Slugify collection name"]
    UI --> Load["PyPDFLoader (skip empty/scanned pages)"]
    Load --> Chunk["RecursiveCharacterTextSplitter (1000 / 200)"]
    Chunk --> Meta["Add 1-based page_number, seq_index & header"]
    Meta --> Clean["Delete stale chunks matching source path"]
    Clean --> Embed["Embed with all-MiniLM-L6-v2"]
    Embed --> Chroma[("ChromaDB Collection + Metadata")]
```

### Query & CRAG retrieval flow

```mermaid
flowchart TD
    Q["User Question + History"] --> Plan["Query Planner: rewrite, step-back, sub-queries, HyDE"]
    Plan --> Fusion["Hybrid Search: Vector MMR + Cached BM25 + HyDE"]
    Fusion --> RRF["Reciprocal Rank Fusion"]
    RRF --> Rerank["Cross-Encoder Reranker (ms-marco-MiniLM-L-6-v2)"]
    Rerank --> Neighbors["Neighbor Window Expansion + Overlap Deduplication"]
    Neighbors --> Grade{"CRAG Grader >= relevance_threshold?"}
    Grade -- "No chunks pass" --> Abstain["Abstain: return NOT_FOUND (skip LLM)"]
    Grade -- "Chunks pass" --> Compress["Numeric-safe Compression (if >= 2500 chars)"]
    Compress --> Answer["Stream Grounded Answer via Groq (Llama 3.3 70B)"]
    Answer --> Cite["Sources + Trace Drawers + Optional Edge TTS"]
```

---

## Retrieval pipeline

| Stage | Technique | Module / Function | Purpose |
| --- | --- | --- | --- |
| 1. Query Planning | Rewrite, step-back, sub-queries, HyDE | `src/rag_pipeline.py` (`plan_query`) | Resolves conversational follow-ups and vocabulary mismatches in one fast `8B` LLM call |
| 2. Hybrid Retrieval | Dense MMR + Cached BM25 + RRF | `src/rag_pipeline.py` (`_merge_query_candidates`) | Captures exact keywords (e.g., drug names, dosages) alongside semantic meaning |
| 3. Reranking | Local Cross-Encoder (`ms-marco-MiniLM-L-6-v2`) | `src/rag_pipeline.py` (`rerank_cross_encoder`) | Scores `(query, chunk)` pairs jointly to keep the top `4` candidates |
| 4. Context Enrichment | Neighbor window + overlap stripping | `src/rag_utils.py` (`expand_with_neighbors`) | Pads hits with adjacent chunks, removes duplicate headers/overlap, builds `"3–4"` page labels |
| 5. Relevance Grading | CRAG-style structured scoring | `src/rag_pipeline.py` (`grade_documents`) | Drops irrelevant chunks against the rewritten query; triggers abstention if all fail |
| 6. Compression | Thresholded extractive pruning | `src/rag_utils.py` (`compress_chunk`) | Trims only oversized chunks (`>= 2500` chars) while preserving numeric sentences |
| 7. Grounded Generation | Streaming prompt with history | `src/answering.py` (`stream_answer`) | Streams cited `(filename, p. X)` answers without leaking scoring noise to the prompt |

---

## Engineering decisions

- **Idempotent ingestion with stale cleanup:** Re-uploading an updated PDF deletes prior vectors matching `where={"source": source}` before adding new chunks keyed by `source|page|seq_index|normalized_content`, preventing both ghost chunks and collisions on repeated text.
- **Abstention over hallucination:** When every retrieved chunk scores below `relevance_threshold` (with `abstain_when_ungrounded=True`), retrieval returns `[]` and the app responds directly with `"I couldn't find this in the provided documents."` without spending an answer-generation call.
- **Fail-open on grader errors:** If the structured grading call hits a transient API error, `grade_documents` logs a warning and preserves reranked chunks rather than breaking the user's session.
- **Process-level caching & warm-up:** Embeddings, Chroma handles, per-collection BM25 indices, and the cross-encoder are cached in memory (`@lru_cache` + `@st.cache_resource` warm-up on expert activation) so repeated queries avoid reloading models or rebuilding BM25 corpora.
- **1-based page labels everywhere:** Converts PyPDF's 0-based page indices at chunk time and computes `"X"` or `"X–Y"` ranges across expanded neighbor windows so citations match what a human sees in a PDF viewer.

---

## Evaluation

Use `scripts/evaluate_retrieval.py` to benchmark **Hit@k** and **MRR** across `baseline` (vector similarity), `hybrid` (BM25 + MMR fusion + cross-encoder + neighbors, zero LLM calls), and `full` (complete CRAG pipeline) on your own labeled JSONL dataset:

```bash
uv run python scripts/evaluate_retrieval.py --collection my_expert --dataset eval/my_questions.jsonl --modes baseline hybrid full --k 4
```

See [eval/README.md](eval/README.md) and the template in [eval/sample_questions.jsonl](eval/sample_questions.jsonl) for the JSONL format. Retrieval scores depend on your target documents and ground-truth questions.

---

## Quickstart

### Prerequisites

- Python 3.12+
- [`uv`](https://docs.astral.sh/uv/)
- A `GROQ_API_KEY` from [Groq Console](https://console.groq.com/)

### Install & run

```bash
uv sync --all-groups
```

Create `.env` in the repository root:

```env
GROQ_API_KEY=your_groq_api_key
```

Launch the app:

```bash
uv run streamlit run app.py
```

Open [http://localhost:8501](http://localhost:8501).

---

## Configuration

| Key | Source | Default | Description |
| --- | --- | --- | --- |
| `GROQ_API_KEY` | `.env` / env | required | Groq API credential (`SecretStr`) |
| `MODEL_GPT_GROQ` | `.env` / env | `llama-3.3-70b-versatile` | Answer generation model |
| `MODEL_AGENT_GROQ` | `.env` / env | `llama-3.1-8b-instant` | Query planning & CRAG grading model |
| `retrieval_top_k` | `config.py` | `4` | Chunks kept after cross-encoder reranking |
| `retrieval_candidate_k` | `config.py` | `12` | Per-query candidates from vector MMR and BM25 |
| `retrieval_fetch_k` | `config.py` | `24` | MMR candidate pool size |
| `context_neighbors` | `config.py` | `1` | Adjacent chunks added on each side of a hit |
| `relevance_threshold` | `config.py` | `0.35` | Minimum CRAG score (0–1) to keep a chunk |
| `abstain_when_ungrounded` | `config.py` | `true` | Return `NOT_FOUND` when all chunks fail grading |
| `compression_min_chars` | `config.py` | `2500` | Minimum chunk length before sentence pruning |
| `history_turns` | `config.py` | `6` | Trailing conversation messages passed to planner/answering |
| `chunk_size` / `chunk_overlap` | `config.py` | `1000` / `200` | Character splitter window and overlap |
| `ingestion_schema_version` | `config.py` | `2` | Collection metadata version for migration checks |

---

## Project layout

```text
RAG-AI-Agent/
├── app.py                        # Modular Streamlit UI + retrieval trace drawers
├── config.py                     # Pydantic settings (SecretStr + RAG knobs)
├── pyproject.toml                # Trimmed dependencies & Ruff configuration
├── src/
│   ├── ingestion.py              # PDF loading, 1-based chunking, Chroma metadata & upserts
│   ├── rag_utils.py              # Pure helpers: headers, RRF, neighbor overlap, compression
│   ├── rag_pipeline.py           # Query plan, hybrid fusion, cross-encoder, CRAG grading, traces
│   ├── answering.py              # Safe prompt template, streaming answers, source cards
│   ├── evaluation.py             # Hit@k, MRR, and baseline/hybrid/full benchmark runners
│   ├── llm.py                    # ChatGroq client factory
│   └── tts.py                    # Edge TTS audio synthesis
├── scripts/
│   └── evaluate_retrieval.py     # CLI benchmark script
├── eval/                         # Evaluation dataset template & instructions
├── tests/                        # Unit, pipeline, evaluation, and Streamlit AppTest suite
└── .github/workflows/ci.yml      # Ruff lint/format + Pytest CI
```

---

## Testing & CI

```bash
uv run ruff check .
uv run ruff format --check .
uv run pytest -q
```

GitHub Actions (`.github/workflows/ci.yml`) runs Ruff lint, Ruff format checks, and the full offline test suite (using deterministic fake embeddings and `streamlit.testing.v1.AppTest`) on pushes and pull requests.

---

## Screenshots

*(Captured from the dark-mode interface)*

![Dark interface](ImagesForReadme/raf_dark_page-0001.jpg)
![RAG example](ImagesForReadme/rag_cv_page-0001.jpg)
![Insulino example](ImagesForReadme/dr%20insulino_page-0001.jpg)

---

## Limitations

- **Text-only PDFs:** Scanned / image-only pages are detected and skipped rather than OCR'd.
- **Local single-node storage:** ChromaDB persists on local disk (`vectorstore/`); multi-user hosted deployments should swap in a managed vector service.
- **Cold start:** The first run downloads `all-MiniLM-L6-v2` and `cross-encoder/ms-marco-MiniLM-L-6-v2` to the HuggingFace cache.

## Roadmap

- Web-search fallback tool when CRAG abstains on out-of-corpus queries.
- Optional OCR ingestion path for scanned PDFs.
- Answer-level faithfulness and groundedness evaluation (RAGAS-style).
- Containerized deployment (Docker / Hugging Face Spaces).

---

## Credits

Retrieval techniques adapted from [Nir Diamant's RAG_Techniques](https://github.com/NirDiamant/RAG_Techniques).

**Author:** **Yousef Alsayed** — [github.com/yousefattaff](https://github.com/yousefattaff)
