import logging
import re
import time
import unicodedata

from src.core.config import Settings
from src.core.inference import IndustrialInferenceClient
from src.generation.schemas import (
    ConfidenceStatus,
    LLMRawOutput,
    RAGResponse,
    VerifiedCitation,
)
from src.retrieval.retriever import RetrievalResult, RetrievedChunk

logger = logging.getLogger(__name__)

INSUFFICIENT_CONTEXT_MESSAGE = (
    "Information non présente dans les documents fournis. "
    "Les extraits disponibles ne permettent pas de répondre avec certitude à cette question."
)

SYSTEM_PROMPT = """Tu es un assistant juridique spécialisé dans le droit OHADA.
RÈGLES ABSOLUES ET NON NÉGOCIABLES :
1. Réponds EXCLUSIVEMENT à partir des extraits documentaires fournis ci-dessous.
2. N'utilise JAMAIS tes connaissances générales, externes ou antérieures.
3. Si les extraits ne contiennent pas explicitement la réponse complète à la question, \
définis `confidence_status` à "insufficient_context", laisse `citations` vide `[]`, et indique \
que l'information n'est pas présente dans les documents fournis.
4. Lorsque tu réponds (`confidence_status` = "answered"), cite OBLIGATOIREMENT chaque source \
utilisée en recopiant son `chunk_id` exact et un extrait littéral (`quote`) mot pour mot issu \
du texte de ce chunk.
5. Ne fabrique jamais d'article, de délai ou de citation."""


def _normalize_for_match(text: str) -> str:
    """Normalise la ponctuation, les apostrophes et les espaces pour la vérification."""
    normalized = unicodedata.normalize("NFKC", text)
    normalized = normalized.replace("’", "'").replace("‘", "'")
    normalized = normalized.replace("“", '"').replace("”", '"')
    normalized = re.sub(r"\s+", " ", normalized).strip().lower()
    return normalized


def _is_quote_grounded(quote: str, source_raw_text: str, min_token_overlap: float = 0.75) -> bool:
    """
    Vérifie déterministement qu'une citation provient réellement du texte source :
    1. Correspondance directe par sous-chaîne normalisée.
    2. À défaut, recouvrement lexical >= 75% des mots significatifs (gère les césures PDF).
    """
    norm_quote = _normalize_for_match(quote)
    norm_source = _normalize_for_match(source_raw_text)

    if not norm_quote or len(norm_quote) < 8:
        return False

    if norm_quote in norm_source:
        return True

    quote_tokens = [tok for tok in re.findall(r"\w+", norm_quote) if len(tok) >= 2]
    if len(quote_tokens) < 3:
        return False

    source_token_set = set(re.findall(r"\w+", norm_source))
    matched = sum(1 for tok in quote_tokens if tok in source_token_set)
    overlap_ratio = matched / len(quote_tokens)
    return overlap_ratio >= min_token_overlap


def verify_and_sanitize_output(
    question: str,
    raw_output: LLMRawOutput,
    retrieved_chunks: list[RetrievedChunk],
    retrieval_latency_ms: float = 0.0,
    generation_latency_ms: float = 0.0,
) -> RAGResponse:
    """
    Pare-feu post-génération :
    - Vérifie chaque citation par code contre les chunks réellement injectés.
    - Réinjecte les métadonnées autoritaires (doc_name, page_number, article_ref) depuis Qdrant.
    - Force le basculement vers `insufficient_context` si aucune citation valide ne subsiste.
    """
    if raw_output.confidence_status == ConfidenceStatus.INSUFFICIENT_CONTEXT:
        return RAGResponse(
            question=question,
            confidence_status=ConfidenceStatus.INSUFFICIENT_CONTEXT,
            answer=INSUFFICIENT_CONTEXT_MESSAGE,
            citations=[],
            rejected_citations_count=len(raw_output.citations),
            retrieval_latency_ms=retrieval_latency_ms,
            generation_latency_ms=generation_latency_ms,
        )

    chunks_by_id = {chunk.chunk_id: chunk for chunk in retrieved_chunks}
    verified_citations: list[VerifiedCitation] = []
    seen_pairs: set[tuple[str, str]] = set()
    rejected_count = 0

    for raw_cit in raw_output.citations:
        matched_chunk = chunks_by_id.get(raw_cit.chunk_id.strip())
        if matched_chunk is None:
            logger.warning("Citation rejetée : chunk_id inconnu '%s'", raw_cit.chunk_id)
            rejected_count += 1
            continue

        if not _is_quote_grounded(raw_cit.quote, matched_chunk.raw_text):
            logger.warning(
                "Citation rejetée : extrait non trouvé dans chunk '%s' -> '%s'",
                matched_chunk.chunk_id,
                raw_cit.quote[:60],
            )
            rejected_count += 1
            continue

        dedup_key = (matched_chunk.chunk_id, _normalize_for_match(raw_cit.quote))
        if dedup_key in seen_pairs:
            continue
        seen_pairs.add(dedup_key)

        verified_citations.append(
            VerifiedCitation(
                chunk_id=matched_chunk.chunk_id,
                doc_name=matched_chunk.doc_name,
                page_number=matched_chunk.page_number,
                section_title=matched_chunk.section_title,
                article_ref=matched_chunk.article_ref,
                quote=raw_cit.quote.strip(),
                rerank_score=matched_chunk.rerank_score,
            )
        )

    # Garde-fou critique : jamais de statut 'answered' sans au moins 1 citation vérifiée
    if not verified_citations:
        logger.warning(
            "Escalade fail-safe vers 'insufficient_context' (0 citation vérifiée sur %d).",
            len(raw_output.citations),
        )
        return RAGResponse(
            question=question,
            confidence_status=ConfidenceStatus.INSUFFICIENT_CONTEXT,
            answer=INSUFFICIENT_CONTEXT_MESSAGE,
            citations=[],
            rejected_citations_count=rejected_count,
            retrieval_latency_ms=retrieval_latency_ms,
            generation_latency_ms=generation_latency_ms,
        )

    return RAGResponse(
        question=question,
        confidence_status=ConfidenceStatus.ANSWERED,
        answer=raw_output.answer.strip(),
        citations=verified_citations,
        rejected_citations_count=rejected_count,
        retrieval_latency_ms=retrieval_latency_ms,
        generation_latency_ms=generation_latency_ms,
    )


class GroundedRAGGenerator:
    """Orchestre la génération contrainte par schéma Pydantic et l'audit des citations."""

    def __init__(
        self,
        inference_client: IndustrialInferenceClient,
        settings: Settings,
    ) -> None:
        self.inference_client = inference_client
        self.settings = settings

    @staticmethod
    def _format_context(chunks: list[RetrievedChunk]) -> str:
        blocks: list[str] = []
        for idx, chunk in enumerate(chunks, start=1):
            article = chunk.article_ref or "Non précisé"
            blocks.append(
                f"--- EXTRAIT #{idx} ---\n"
                f"chunk_id: {chunk.chunk_id}\n"
                f"document: {chunk.doc_name}\n"
                f"page: {chunk.page_number}\n"
                f"section: {chunk.section_title}\n"
                f"article: {article}\n"
                f"texte: {chunk.raw_text}\n"
            )
        return "\n".join(blocks)

    async def generate(
        self,
        question: str,
        retrieval_result: RetrievalResult,
    ) -> RAGResponse:
        # Court-circuit déterministe : aucun chunk pertinent -> zéro appel LLM
        if not retrieval_result.chunks:
            return RAGResponse(
                question=question,
                confidence_status=ConfidenceStatus.INSUFFICIENT_CONTEXT,
                answer=INSUFFICIENT_CONTEXT_MESSAGE,
                citations=[],
                rejected_citations_count=0,
                retrieval_latency_ms=retrieval_result.latency_ms,
                generation_latency_ms=0.0,
            )

        context_block = self._format_context(retrieval_result.chunks)
        user_prompt = (
            f"CONTEXTE DOCUMENTAIRE :\n{context_block}\n\n"
            f"QUESTION DE L'UTILISATEUR :\n{question}"
        )

        t0 = time.perf_counter()
        raw_output = await self.inference_client.generate_structured(
            system_prompt=SYSTEM_PROMPT,
            user_prompt=user_prompt,
            response_schema=LLMRawOutput,
        )
        gen_ms = round((time.perf_counter() - t0) * 1000, 2)

        return verify_and_sanitize_output(
            question=question,
            raw_output=raw_output,
            retrieved_chunks=retrieval_result.chunks,
            retrieval_latency_ms=retrieval_result.latency_ms,
            generation_latency_ms=gen_ms,
        )
