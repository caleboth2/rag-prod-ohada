from functools import lru_cache
from typing import Literal

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    # Application
    app_env: str = "development"
    log_level: str = "INFO"

    # Qdrant
    qdrant_url: str = "http://localhost:6333"
    qdrant_api_key: str | None = None
    qdrant_collection: str = "ohada_rag_prod"

    # LLM (vLLM / OpenAI-Compatible)
    llm_base_url: str
    llm_api_key: str = "EMPTY"
    llm_model: str
    llm_temperature: float = 0.0
    llm_max_tokens: int = 1024

    # Embeddings (vLLM / HF TEI / OpenAI-Compatible)
    embedding_base_url: str
    embedding_api_key: str = "EMPTY"
    embedding_model: str
    embedding_dimensions: int = 1024

    # Reranker (HF TEI / vLLM / Jina / Cohere / FastEmbed local)
    reranker_base_url: str
    reranker_api_key: str = "EMPTY"
    reranker_model: str
    reranker_provider: Literal["auto", "tei", "standard", "local"] = "auto"

    # Paramètres Retrieval & Reranking
    retrieval_prefetch_limit: int = 20
    retrieval_rrf_limit: int = 20
    rerank_top_n: int = 5
    rerank_score_threshold: float = 0.25


@lru_cache
def get_settings() -> Settings:
    return Settings()
