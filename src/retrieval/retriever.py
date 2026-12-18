import logging
import time
from enum import Enum

from pydantic import BaseModel, Field
from qdrant_client import models

from src.core.config import Settings
from src.core.inference import IndustrialInferenceClient
from src.retrieval.query_expansion import expand_ohada_query
from src.retrieval.vector_store import OhadaVectorStore

logger = logging.getLogger(__name__)


class RetrievalMode(str, Enum):
    DENSE_ONLY = "dense"
    HYBRID_RRF = "hybrid"
    HYBRID_RERANK = "hybrid_rerank"


class RetrievedChunk(BaseModel):
    chunk_id: str
    doc_name: str
    page_number: int
    section_title: str
    article_ref: str | None = None
    raw_text: str
    text: str
    retrieval_score: float = Field(..., description="Score cosinus ou RRF issu de Qdrant")
    rerank_score: float | None = Field(
        default=None,
        description="Score Cross-Encoder calibré (présent uniquement en mode hybrid_rerank)",
    )


class RetrievalResult(BaseModel):
    query: str
    mode: RetrievalMode
    chunks: list[RetrievedChunk]
    filtered_out_count: int = 0
    latency_ms: float


class HybridRerankRetriever:
    """
    Orchestrateur Two-Stage Retrieval :
    1. Rappel hybride Qdrant (Dense + Sparse BM25 fusionnés par RRF -> Top 20)
    2. Précision Cross-Encoder (/rerank -> Top 5) avec seuil de rejet anti-bruit
    """

    def __init__(
        self,
        vector_store: OhadaVectorStore,
        inference_client: IndustrialInferenceClient,
        settings: Settings,
    ) -> None:
        self.vector_store = vector_store
        self.inference_client = inference_client
        self.settings = settings

    @staticmethod
    def _point_to_chunk(
        point: models.ScoredPoint,
        rerank_score: float | None = None,
    ) -> RetrievedChunk:
        payload = point.payload or {}
        return RetrievedChunk(
            chunk_id=str(payload.get("chunk_id", point.id)),
            doc_name=str(payload.get("doc_name", "unknown")),
            page_number=int(payload.get("page_number", 1)),
            section_title=str(payload.get("section_title", "")),
            article_ref=payload.get("article_ref"),
            raw_text=str(payload.get("raw_text", "")),
            text=str(payload.get("text", "")),
            retrieval_score=float(point.score or 0.0),
            rerank_score=rerank_score,
        )

    async def retrieve(
        self,
        query: str,
        mode: RetrievalMode = RetrievalMode.HYBRID_RERANK,
        top_n: int | None = None,
        score_threshold: float | None = None,
        doc_filter: str | None = None,
    ) -> RetrievalResult:
        t0 = time.perf_counter()
        final_top_n = top_n if top_n is not None else self.settings.rerank_top_n
        threshold = (
            score_threshold
            if score_threshold is not None
            else self.settings.rerank_score_threshold
        )

        # Mode 1 : Baseline vectorielle pure (requête brute non modifiée)
        if mode == RetrievalMode.DENSE_ONLY:
            points = await self.vector_store.search_dense(
                query=query,
                limit=final_top_n,
                doc_filter=doc_filter,
            )
            chunks = [self._point_to_chunk(pt) for pt in points]
            elapsed_ms = (time.perf_counter() - t0) * 1000
            return RetrievalResult(
                query=query,
                mode=mode,
                chunks=chunks,
                latency_ms=round(elapsed_ms, 2),
            )

        # Expansion déterministe des sigles OHADA pour aligner BM25 et Cross-Encoder
        effective_query = expand_ohada_query(query)
        if effective_query != query:
            logger.debug("Requête enrichie : '%s' -> '%s'", query, effective_query)

        # Mode 2 : Recherche hybride RRF seule
        if mode == RetrievalMode.HYBRID_RRF:
            points = await self.vector_store.search_hybrid_rrf(
                query=effective_query,
                limit=final_top_n,
                prefetch_limit=self.settings.retrieval_prefetch_limit,
                doc_filter=doc_filter,
            )
            chunks = [self._point_to_chunk(pt) for pt in points]
            elapsed_ms = (time.perf_counter() - t0) * 1000
            return RetrievalResult(
                query=query,
                mode=mode,
                chunks=chunks,
                latency_ms=round(elapsed_ms, 2),
            )

        # Mode 3 : Pipeline complet Hybride RRF (Top 20) + Cross-Encoder (Top 5)
        candidate_points = await self.vector_store.search_hybrid_rrf(
            query=effective_query,
            limit=self.settings.retrieval_rrf_limit,
            prefetch_limit=self.settings.retrieval_prefetch_limit,
            doc_filter=doc_filter,
        )

        if not candidate_points:
            elapsed_ms = (time.perf_counter() - t0) * 1000
            return RetrievalResult(
                query=query,
                mode=mode,
                chunks=[],
                latency_ms=round(elapsed_ms, 2),
            )

        documents_to_rerank = [
            str((pt.payload or {}).get("text", "")) for pt in candidate_points
        ]

        reranked_hits = await self.inference_client.rerank(
            query=effective_query,
            documents=documents_to_rerank,
            top_n=final_top_n,
        )

        selected_chunks: list[RetrievedChunk] = []
        filtered_out = 0

        for hit in reranked_hits:
            if hit.index < 0 or hit.index >= len(candidate_points):
                logger.warning("Index reranker hors limites ignoré : %d", hit.index)
                continue

            if hit.score < threshold:
                filtered_out += 1
                continue

            point = candidate_points[hit.index]
            selected_chunks.append(
                self._point_to_chunk(point, rerank_score=hit.score)
            )

        elapsed_ms = (time.perf_counter() - t0) * 1000
        return RetrievalResult(
            query=query,
            mode=mode,
            chunks=selected_chunks,
            filtered_out_count=filtered_out,
            latency_ms=round(elapsed_ms, 2),
        )
