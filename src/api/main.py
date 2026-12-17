import json
import logging
import time
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

import httpx
from fastapi import Depends, FastAPI, HTTPException, Request, status
from openai import OpenAIError
from src.generation.generator import GroundedRAGGenerator
from src.generation.schemas import RAGResponse

from src.api.schemas import HealthResponse, QueryRequest
from src.core.config import Settings, get_settings
from src.core.inference import IndustrialInferenceClient
from src.retrieval.retriever import HybridRerankRetriever
from src.retrieval.vector_store import OhadaVectorStore

logger = logging.getLogger("rag_api")


def configure_structured_logging(level: str = "INFO") -> None:
    logging.basicConfig(
        level=getattr(logging, level.upper(), logging.INFO),
        format="%(message)s",
    )


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    """Initialise et ferme proprement les clients Qdrant et vLLM/TEI."""
    settings = get_settings()
    configure_structured_logging(settings.log_level)

    inference_client = IndustrialInferenceClient(settings)
    vector_store = OhadaVectorStore(settings=settings, inference_client=inference_client)
    retriever = HybridRerankRetriever(
        vector_store=vector_store,
        inference_client=inference_client,
        settings=settings,
    )
    generator = GroundedRAGGenerator(
        inference_client=inference_client,
        settings=settings,
    )

    app.state.settings = settings
    app.state.inference_client = inference_client
    app.state.vector_store = vector_store
    app.state.retriever = retriever
    app.state.generator = generator

    logger.info(
        json.dumps(
            {
                "event": "startup",
                "environment": settings.app_env,
                "collection": settings.qdrant_collection,
                "llm_model": settings.llm_model,
            }
        )
    )
    try:
        yield
    finally:
        await vector_store.close()
        await inference_client.close()
        logger.info(json.dumps({"event": "shutdown"}))


app = FastAPI(
    title="OHADA Industrial RAG API",
    description=(
        "Moteur RAG hybride (Qdrant Dense + BM25 + Cross-Encoder) "
        "compatible vLLM / HF TEI avec vérification déterministe des citations."
    ),
    version="0.1.0",
    lifespan=lifespan,
)


def get_app_settings(request: Request) -> Settings:
    return request.app.state.settings


def get_vector_store(request: Request) -> OhadaVectorStore:
    return request.app.state.vector_store


def get_retriever(request: Request) -> HybridRerankRetriever:
    return request.app.state.retriever


def get_generator(request: Request) -> GroundedRAGGenerator:
    return request.app.state.generator


@app.get("/health", response_model=HealthResponse, tags=["System"])
async def health_check(
    settings: Settings = Depends(get_app_settings),
    vector_store: OhadaVectorStore = Depends(get_vector_store),
) -> HealthResponse:
    """Vérifie la disponibilité de Qdrant et expose la configuration active."""
    try:
        points_count = await vector_store.count_points()
        qdrant_ok = True
    except Exception as exc:
        logger.error(json.dumps({"event": "healthcheck_error", "error": str(exc)}))
        points_count = 0
        qdrant_ok = False

    return HealthResponse(
        status="ok" if qdrant_ok else "degraded",
        environment=settings.app_env,
        qdrant_connected=qdrant_ok,
        qdrant_collection=settings.qdrant_collection,
        indexed_chunks_count=points_count,
        llm_model=settings.llm_model,
        embedding_model=settings.embedding_model,
        reranker_model=settings.reranker_model,
    )


@app.post("/api/v1/query", response_model=RAGResponse, tags=["RAG"])
async def query_rag(
    payload: QueryRequest,
    retriever: HybridRerankRetriever = Depends(get_retriever),
    generator: GroundedRAGGenerator = Depends(get_generator),
) -> RAGResponse:
    """Exécute la recherche hybride, le reranking et la génération avec citations certifiées."""
    t_start = time.perf_counter()

    try:
        retrieval_result = await retriever.retrieve(
            query=payload.question,
            mode=payload.mode,
            top_n=payload.top_n,
            doc_filter=payload.doc_filter,
        )
        rag_response = await generator.generate(
            question=payload.question,
            retrieval_result=retrieval_result,
        )
    except (httpx.HTTPError, OpenAIError) as exc:
        logger.error(
            json.dumps(
                {
                    "event": "inference_upstream_error",
                    "error_type": type(exc).__name__,
                    "detail": str(exc),
                }
            )
        )
        raise HTTPException(
            status_code=status.HTTP_502_BAD_GATEWAY,
            detail=(
                "Erreur de communication avec le serveur d'inférence "
                "(LLM / Embedding / Rerank)."
            ),
        ) from exc
    except Exception as exc:
        logger.error(
            json.dumps(
                {
                    "event": "rag_pipeline_error",
                    "error_type": type(exc).__name__,
                    "detail": str(exc),
                }
            )
        )
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Service RAG temporairement indisponible.",
        ) from exc

    total_ms = round((time.perf_counter() - t_start) * 1000, 2)

    # Télémétrie structurée JSON pour monitoring de production
    logger.info(
        json.dumps(
            {
                "event": "rag_query",
                "mode": payload.mode.value,
                "question_chars": len(payload.question),
                "chunks_retrieved": len(retrieval_result.chunks),
                "chunks_filtered_out": retrieval_result.filtered_out_count,
                "confidence_status": rag_response.confidence_status.value,
                "citations_verified": len(rag_response.citations),
                "citations_rejected": rag_response.rejected_citations_count,
                "retrieval_latency_ms": rag_response.retrieval_latency_ms,
                "generation_latency_ms": rag_response.generation_latency_ms,
                "total_latency_ms": total_ms,
            }
        )
    )

    return rag_response
