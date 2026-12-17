import json

import httpx
import pytest
from src.generation.generator import INSUFFICIENT_CONTEXT_MESSAGE
from src.generation.schemas import ConfidenceStatus, RAGResponse, VerifiedCitation

from src.api.main import (
    app,
    get_app_settings,
    get_generator,
    get_retriever,
    get_vector_store,
)
from src.core.config import Settings
from src.retrieval.retriever import RetrievalMode, RetrievalResult, RetrievedChunk


class _FakeVectorStore:
    async def count_points(self) -> int:
        return 1324


class _FakeRetriever:
    async def retrieve(
        self,
        query: str,
        mode: RetrievalMode = RetrievalMode.HYBRID_RERANK,
        top_n: int | None = None,
        doc_filter: str | None = None,
    ) -> RetrievalResult:
        if "cryptomonnaies" in query.lower():
            return RetrievalResult(
                query=query,
                mode=mode,
                chunks=[],
                filtered_out_count=5,
                latency_ms=14.2,
            )
        chunk = RetrievedChunk(
            chunk_id="11111111-2222-3333-4444-555555555555",
            doc_name="AUSCGIE-2014_fr.pdf",
            page_number=37,
            section_title="Titre 2 - Action sociale",
            article_ref="Article 167",
            raw_text="Délai de trente (30) jours après mise en demeure.",
            text="[AUSCGIE-2014_fr.pdf | Article 167] Délai de trente (30) jours...",
            retrieval_score=0.032,
            rerank_score=0.95,
        )
        return RetrievalResult(
            query=query,
            mode=mode,
            chunks=[chunk],
            filtered_out_count=4,
            latency_ms=28.4,
        )


class _FakeGenerator:
    async def generate(self, question: str, retrieval_result: RetrievalResult) -> RAGResponse:
        if not retrieval_result.chunks:
            return RAGResponse(
                question=question,
                confidence_status=ConfidenceStatus.INSUFFICIENT_CONTEXT,
                answer=INSUFFICIENT_CONTEXT_MESSAGE,
                citations=[],
                retrieval_latency_ms=retrieval_result.latency_ms,
                generation_latency_ms=0.0,
            )
        chunk = retrieval_result.chunks[0]
        return RAGResponse(
            question=question,
            confidence_status=ConfidenceStatus.ANSWERED,
            answer="Le délai légal est de 30 jours après mise en demeure.",
            citations=[
                VerifiedCitation(
                    chunk_id=chunk.chunk_id,
                    doc_name=chunk.doc_name,
                    page_number=chunk.page_number,
                    section_title=chunk.section_title,
                    article_ref=chunk.article_ref,
                    quote="Délai de trente (30) jours après mise en demeure.",
                    rerank_score=chunk.rerank_score,
                )
            ],
            retrieval_latency_ms=retrieval_result.latency_ms,
            generation_latency_ms=310.5,
        )


class _FailingRetriever:
    async def retrieve(self, **kwargs) -> RetrievalResult:
        raise httpx.ConnectError("Connexion refusée vers serveur d'embeddings")


@pytest.fixture
def override_dependencies():
    test_cfg = Settings(
        app_env="test",
        qdrant_collection="ohada_rag_prod_hybrid",
        llm_base_url="http://mock-vllm:8001/v1",
        llm_model="Qwen/Qwen2.5-14B-Instruct",
        embedding_base_url="http://mock-tei:8002/v1",
        embedding_model="BAAI/bge-m3",
        reranker_base_url="http://mock-rerank:8003/rerank",
        reranker_model="BAAI/bge-reranker-v2-m3",
    )
    app.dependency_overrides[get_app_settings] = lambda: test_cfg
    app.dependency_overrides[get_vector_store] = lambda: _FakeVectorStore()
    app.dependency_overrides[get_retriever] = lambda: _FakeRetriever()
    app.dependency_overrides[get_generator] = lambda: _FakeGenerator()
    yield
    app.dependency_overrides.clear()


async def test_health_endpoint_returns_collection_metrics(override_dependencies):
    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
        resp = await client.get("/health")

    assert resp.status_code == 200
    data = resp.json()
    assert data["status"] == "ok"
    assert data["qdrant_connected"] is True
    assert data["indexed_chunks_count"] == 1324


async def test_query_endpoint_returns_verified_citation_and_logs(
    override_dependencies, caplog: pytest.LogCaptureFixture
):
    caplog.set_level("INFO", logger="rag_api")
    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
        resp = await client.post(
            "/api/v1/query",
            json={
                "question": "Quel est le délai de mise en demeure avant action sociale ?",
                "mode": "hybrid_rerank",
            },
        )

    assert resp.status_code == 200
    body = resp.json()
    assert body["confidence_status"] == "answered"
    assert len(body["citations"]) == 1
    assert body["citations"][0]["page_number"] == 37
    assert body["citations"][0]["article_ref"] == "Article 167"

    # Vérifie que le log JSON structuré contient bien les métriques clés
    json_logs = [json.loads(rec.message) for rec in caplog.records if rec.message.startswith("{")]
    assert any(
        entry.get("event") == "rag_query" and entry.get("citations_verified") == 1
        for entry in json_logs
    )


async def test_query_endpoint_handles_out_of_scope_and_upstream_errors(override_dependencies):
    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
        # 1. Question hors corpus -> 200 OK avec statut insufficient_context
        resp_oos = await client.post(
            "/api/v1/query",
            json={"question": "Quel est le taux d'imposition sur les cryptomonnaies ?"},
        )
        assert resp_oos.status_code == 200
        assert resp_oos.json()["confidence_status"] == "insufficient_context"
        assert resp_oos.json()["citations"] == []

        # 2. Panne du serveur d'inférence -> 502 Bad Gateway propre
        app.dependency_overrides[get_retriever] = lambda: _FailingRetriever()
        resp_err = await client.post(
            "/api/v1/query",
            json={"question": "Quelle est la durée d'une société commerciale ?"},
        )
        assert resp_err.status_code == 502
