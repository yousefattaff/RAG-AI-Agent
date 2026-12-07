"""Application configuration loaded from environment variables and `.env`."""

from pathlib import Path

from pydantic import Field, SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
PAPERS_DIR = DATA_DIR / "papers"
VECTORSTORE_DIR = BASE_DIR / "vectorstore"


class Settings(BaseSettings):
    """Runtime settings for Groq LLMs, local embeddings/reranking, and RAG tuning."""

    # Groq LLM credentials and model routing
    groq_api_key: SecretStr = Field(..., validation_alias="GROQ_API_KEY")
    groq_model: str = Field("llama-3.3-70b-versatile", validation_alias="MODEL_GPT_GROQ")
    agent_groq_model: str = Field("llama-3.1-8b-instant", validation_alias="MODEL_AGENT_GROQ")

    # Local embedding and cross-encoder reranking models
    embedding_model: str = "all-MiniLM-L6-v2"
    cross_encoder_model: str = "cross-encoder/ms-marco-MiniLM-L-6-v2"

    # Retrieval, neighbor enrichment, CRAG grading, and compression
    retrieval_top_k: int = 4
    retrieval_candidate_k: int = 12
    retrieval_fetch_k: int = 24
    context_neighbors: int = 1
    relevance_threshold: float = 0.35
    abstain_when_ungrounded: bool = True
    compression_min_chars: int = 2500
    history_turns: int = 6

    # Ingestion chunking and schema tracking
    chunk_size: int = 1000
    chunk_overlap: int = 200
    ingestion_schema_version: int = 2

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )


settings = Settings()

PAPERS_DIR.mkdir(parents=True, exist_ok=True)
VECTORSTORE_DIR.mkdir(parents=True, exist_ok=True)
