from pydantic import BaseModel, Field

from src.retrieval.retriever import RetrievalMode


class QueryRequest(BaseModel):
    """Requête entrante sur l'API RAG."""

    question: str = Field(
        ...,
        min_length=5,
        max_length=1000,
        description="Question juridique ou comptable posée sur le corpus OHADA",
        examples=["Quel est le délai de mise en demeure avant l'action sociale ?"],
    )
    mode: RetrievalMode = Field(
        default=RetrievalMode.HYBRID_RERANK,
        description="Stratégie de recherche : dense, hybrid ou hybrid_rerank",
    )
    top_n: int | None = Field(
        default=None,
        ge=1,
        le=20,
        description="Nombre maximal de passages retenus après retrieval/reranking",
    )
    doc_filter: str | None = Field(
        default=None,
        description="Filtre optionnel sur un fichier PDF précis (ex. AUSCGIE-2014_fr.pdf)",
    )


class HealthResponse(BaseModel):
    """État de santé des dépendances critiques du service."""

    status: str
    environment: str
    qdrant_connected: bool
    qdrant_collection: str
    indexed_chunks_count: int
    llm_model: str
    embedding_model: str
    reranker_model: str
