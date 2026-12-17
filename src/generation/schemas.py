from enum import Enum

from pydantic import BaseModel, Field


class ConfidenceStatus(str, Enum):
    ANSWERED = "answered"
    INSUFFICIENT_CONTEXT = "insufficient_context"


class LLMRawCitation(BaseModel):
    """Citation brute produite par le LLM avant vérification déterministe."""

    chunk_id: str = Field(
        ...,
        description="Identifiant exact du chunk source fourni dans le contexte (ex. UUID)",
    )
    quote: str = Field(
        ...,
        min_length=8,
        description="Extrait littéral copié depuis le texte du chunk source justifiant la réponse",
    )


class LLMRawOutput(BaseModel):
    """Contrat JSON imposé au LLM via vLLM guided_json / OpenAI Structured Outputs."""

    confidence_status: ConfidenceStatus = Field(
        ...,
        description=(
            "Utiliser 'answered' uniquement si le contexte fourni permet de répondre "
            "avec certitude ; sinon 'insufficient_context'."
        ),
    )
    answer: str = Field(
        ...,
        min_length=5,
        description=(
    "Réponse synthétique, précise et exclusivement fondée sur les "
    "extraits fournis."
),
    )
    citations: list[LLMRawCitation] = Field(
        default_factory=list,
        description="Liste des citations exactes tirées des chunks sources utilisés.",
    )


class VerifiedCitation(BaseModel):
    """Citation auditée et certifiée par rapport aux métadonnées Qdrant."""

    chunk_id: str
    doc_name: str
    page_number: int
    section_title: str
    article_ref: str | None = None
    quote: str
    rerank_score: float | None = None


class RAGResponse(BaseModel):
    """Réponse finale certifiée du moteur RAG."""

    question: str
    confidence_status: ConfidenceStatus
    answer: str
    citations: list[VerifiedCitation] = Field(default_factory=list)
    rejected_citations_count: int = Field(
        default=0,
        description="Nombre de citations invalides ou inventées bloquées par le validateur",
    )
    retrieval_latency_ms: float = 0.0
    generation_latency_ms: float = 0.0
