import math

from pydantic import BaseModel, Field

from evals.schema import GoldenQuestion, QuestionCategory
from src.core.inference import IndustrialInferenceClient
from src.generation.schemas import ConfidenceStatus, RAGResponse
from src.retrieval.retriever import RetrievalMode, RetrievedChunk

JUDGE_SYSTEM_PROMPT = """Tu es un auditeur juridique strict chargé d'évaluer la fidélité \
(Faithfulness) d'une réponse générée par un système RAG.
RÈGLES D'ÉVALUATION :
1. Compare la RÉPONSE GÉNÉRÉE uniquement aux EXTRAITS SOURCES FOURNIS.
2. Si chaque fait, chiffre, délai et condition de la réponse est directement soutenu par \
les extraits fournis (sans ajout externe ni extrapolation), attribue `score = 1.0`.
3. Si une partie de la réponse est soutenue mais qu'un détail mineur est extrapolé, attribue \
`score = 0.5`.
4. Si la réponse affirme un fait contredit ou totalement absent des extraits, attribue \
`score = 0.0`.
5. Sois concis dans `reasoning` (1 à 2 phrases maximum)."""


class FaithfulnessVerdict(BaseModel):
    """Sortie structurée du LLM-as-a-Judge."""

    score: float = Field(..., ge=0.0, le=1.0, description="Score de fidélité : 0.0, 0.5 ou 1.0")
    reasoning: str = Field(..., min_length=5, description="Justification courte du verdict")


class QuestionEvalRecord(BaseModel):
    """Résultat d'évaluation détaillé pour une question et un mode de retrieval."""

    question_id: str
    category: QuestionCategory
    mode: RetrievalMode
    hit_at_5: float | None = None
    recall_at_5: float | None = None
    refusal_correct: bool | None = None
    citation_grounded: bool | None = None
    faithfulness_score: float | None = None
    faithfulness_reason: str | None = None
    confidence_status: ConfidenceStatus
    total_latency_ms: float
    predicted_answer: str


class ModeBenchmarkSummary(BaseModel):
    """Synthèse statistique agrégée pour une architecture donnée."""

    mode: RetrievalMode
    total_questions: int
    hit_rate_at_5: float
    recall_at_5: float
    multi_hop_recall_at_5: float
    out_of_scope_refusal_rate: float
    citation_grounding_rate: float
    avg_faithfulness: float | None = None
    latency_p50_ms: float
    latency_p95_ms: float


def compute_retrieval_scores(
    question: GoldenQuestion,
    retrieved_chunks: list[RetrievedChunk],
) -> tuple[float | None, float | None]:
    """
    Calcule (hit_at_5, recall_at_5) sur les questions répondables.
    Retourne (None, None) pour les questions out_of_scope.
    """
    if question.category == QuestionCategory.OUT_OF_SCOPE or not question.expected_citations:
        return None, None

    expected_pairs = {
        (cit.doc_name, cit.page_number) for cit in question.expected_citations
    }
    retrieved_pairs = {
        (chunk.doc_name, chunk.page_number) for chunk in retrieved_chunks[:5]
    }

    matched = expected_pairs.intersection(retrieved_pairs)
    hit_at_5 = 1.0 if len(matched) > 0 else 0.0
    recall_at_5 = len(matched) / len(expected_pairs)
    return hit_at_5, recall_at_5


def compute_percentile(values: list[float], percentile: float) -> float:
    """Calcule un centile (ex. 50 ou 95) par interpolation linéaire."""
    if not values:
        return 0.0
    ordered = sorted(values)
    if len(ordered) == 1:
        return round(ordered[0], 2)

    rank = (percentile / 100.0) * (len(ordered) - 1)
    low = math.floor(rank)
    high = math.ceil(rank)
    if low == high:
        return round(ordered[low], 2)
    weight = rank - low
    interpolated = ordered[low] * (1.0 - weight) + ordered[high] * weight
    return round(interpolated, 2)


async def evaluate_faithfulness(
    inference_client: IndustrialInferenceClient,
    question: str,
    answer: str,
    retrieved_chunks: list[RetrievedChunk],
) -> FaithfulnessVerdict:
    """Appelle le LLM-as-a-Judge pour vérifier l'absence d'hallucination dans la réponse."""
    if not retrieved_chunks:
        return FaithfulnessVerdict(
            score=0.0,
            reasoning="Réponse générée sans aucun extrait source disponible.",
        )

    context_lines = [
        f"[{c.doc_name} | p.{c.page_number} | {c.article_ref or 'N/A'}] {c.raw_text}"
        for c in retrieved_chunks
    ]
    user_prompt = (
        f"QUESTION :\n{question}\n\n"
        f"EXTRAITS SOURCES FOURNIS :\n" + "\n".join(context_lines) + "\n\n"
        f"RÉPONSE GÉNÉRÉE À AUDITER :\n{answer}"
    )

    return await inference_client.generate_structured(
        system_prompt=JUDGE_SYSTEM_PROMPT,
        user_prompt=user_prompt,
        response_schema=FaithfulnessVerdict,
    )


def summarize_mode_results(
    mode: RetrievalMode,
    records: list[QuestionEvalRecord],
) -> ModeBenchmarkSummary:
    """Agrège l'ensemble des métriques d'évaluation pour un mode donné."""
    answerable = [r for r in records if r.category != QuestionCategory.OUT_OF_SCOPE]
    multi_hop = [r for r in records if r.category == QuestionCategory.MULTI_HOP]
    out_of_scope = [r for r in records if r.category == QuestionCategory.OUT_OF_SCOPE]

    hit_rate = (
        sum(r.hit_at_5 or 0.0 for r in answerable) / len(answerable)
        if answerable
        else 0.0
    )
    recall = (
        sum(r.recall_at_5 or 0.0 for r in answerable) / len(answerable)
        if answerable
        else 0.0
    )
    mh_recall = (
        sum(r.recall_at_5 or 0.0 for r in multi_hop) / len(multi_hop)
        if multi_hop
        else 0.0
    )
    refusal_rate = (
        sum(1.0 for r in out_of_scope if r.refusal_correct) / len(out_of_scope)
        if out_of_scope
        else 0.0
    )

    answered_preds = [r for r in records if r.confidence_status == ConfidenceStatus.ANSWERED]
    grounding_rate = (
        sum(1.0 for r in answered_preds if r.citation_grounded) / len(answered_preds)
        if answered_preds
        else 1.0
    )

    faithfulness_vals = [
        r.faithfulness_score for r in records if r.faithfulness_score is not None
    ]
    avg_faithfulness = (
        round(sum(faithfulness_vals) / len(faithfulness_vals), 4)
        if faithfulness_vals
        else None
    )

    latencies = [r.total_latency_ms for r in records]

    return ModeBenchmarkSummary(
        mode=mode,
        total_questions=len(records),
        hit_rate_at_5=round(hit_rate, 4),
        recall_at_5=round(recall, 4),
        multi_hop_recall_at_5=round(mh_recall, 4),
        out_of_scope_refusal_rate=round(refusal_rate, 4),
        citation_grounding_rate=round(grounding_rate, 4),
        avg_faithfulness=avg_faithfulness,
        latency_p50_ms=compute_percentile(latencies, 50.0),
        latency_p95_ms=compute_percentile(latencies, 95.0),
    )


def evaluate_single_prediction(
    item: GoldenQuestion,
    mode: RetrievalMode,
    retrieved_chunks: list[RetrievedChunk],
    rag_response: RAGResponse,
    faithfulness: FaithfulnessVerdict | None = None,
) -> QuestionEvalRecord:
    """Construit l'enregistrement d'évaluation complet d'une question."""
    hit_at_5, recall_at_5 = compute_retrieval_scores(item, retrieved_chunks)

    refusal_correct: bool | None = None
    if item.category == QuestionCategory.OUT_OF_SCOPE:
        refusal_correct = rag_response.confidence_status == ConfidenceStatus.INSUFFICIENT_CONTEXT

    citation_grounded: bool | None = None
    if rag_response.confidence_status == ConfidenceStatus.ANSWERED:
        citation_grounded = (
            len(rag_response.citations) > 0 and rag_response.rejected_citations_count == 0
        )

    total_ms = round(
        rag_response.retrieval_latency_ms + rag_response.generation_latency_ms,
        2,
    )

    return QuestionEvalRecord(
        question_id=item.id,
        category=item.category,
        mode=mode,
        hit_at_5=hit_at_5,
        recall_at_5=recall_at_5,
        refusal_correct=refusal_correct,
        citation_grounded=citation_grounded,
        faithfulness_score=faithfulness.score if faithfulness else None,
        faithfulness_reason=faithfulness.reasoning if faithfulness else None,
        confidence_status=rag_response.confidence_status,
        total_latency_ms=total_ms,
        predicted_answer=rag_response.answer,
    )
