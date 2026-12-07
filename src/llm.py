"""Groq LLM client factory."""

from langchain_groq import ChatGroq

from config import settings


def get_groq_llm(
    temperature: float = 0.1,
    model: str | None = None,
) -> ChatGroq:
    """Return a configured ChatGroq client."""
    return ChatGroq(
        api_key=settings.groq_api_key.get_secret_value(),
        model=model or settings.groq_model,
        temperature=temperature,
    )
