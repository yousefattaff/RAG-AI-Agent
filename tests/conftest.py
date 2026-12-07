"""Shared pytest configuration and offline vectorstore fixtures."""

from __future__ import annotations

import os

os.environ.setdefault("GROQ_API_KEY", "test-key-not-used")

import pytest  # noqa: E402
from langchain_core.embeddings import DeterministicFakeEmbedding  # noqa: E402

import config  # noqa: E402
import src.ingestion as ingestion  # noqa: E402
import src.rag_pipeline as rag_pipeline  # noqa: E402


@pytest.fixture
def isolated_vectorstore(tmp_path, monkeypatch):
    """Redirect Chroma and embeddings to a temp directory with deterministic vectors."""
    vs_dir = tmp_path / "vectorstore"
    papers_dir = tmp_path / "papers"
    vs_dir.mkdir(parents=True, exist_ok=True)
    papers_dir.mkdir(parents=True, exist_ok=True)

    monkeypatch.setattr(config, "VECTORSTORE_DIR", vs_dir)
    monkeypatch.setattr(config, "PAPERS_DIR", papers_dir)
    monkeypatch.setattr(ingestion, "VECTORSTORE_DIR", vs_dir)

    fake_embeddings = DeterministicFakeEmbedding(size=64)
    monkeypatch.setattr(ingestion, "get_embeddings", lambda: fake_embeddings)
    monkeypatch.setattr(rag_pipeline, "get_embeddings", lambda: fake_embeddings)

    rag_pipeline.clear_retrieval_caches()
    yield vs_dir
    rag_pipeline.clear_retrieval_caches()
