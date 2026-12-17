import json

import httpx
import pytest
import respx

from src.core.config import Settings
from src.core.inference import IndustrialInferenceClient
from src.generation.generator import INSUFFICIENT_CONTEXT_MESSAGE, GroundedRAGGenerator
from src.generation.schemas import ConfidenceStatus
from src.retrieval.retriever import RetrievalMode, RetrievalResult, RetrievedChunk


@pytest.fixture
def test_settings() -> Settings:
    return Settings(
        llm_base_url="http://mock-vllm:8001/v1",
        llm_api_key="test-key",
        llm_model="Qwen/Qwen2.5-14B-Instruct",
        embedding_base_url="http://mock-tei-embed:8002/v1",
        embedding_api_key="test-key",
        embedding_model="BAAI/bge-m3",
        reranker_base_url="http://mock-tei-rerank:8003/rerank",
        reranker_api_key="test-key",
        reranker_model="BAAI/bge-reranker-v2-m3",
    )


def _sample_chunk() -> RetrievedChunk:
    return RetrievedChunk(
        chunk_id="11111111-2222-3333-4444-555555555555",
        doc_name="AUSCGIE-2014_fr.pdf",
        page_number=37,
        section_title="Titre 2 - Action sociale",
        article_ref="Article 167",
        raw_text=(
            "Un ou plusieurs associés peuvent intenter l'action sociale après une mise en "
            "demeure des organes compétents non suivie d'effet dans le délai de trente (30) jours."
        ),
        text="[AUSCGIE-2014_fr.pdf | Article 167] Un ou plusieurs associés...",
        retrieval_score=0.032,
        rerank_score=0.94,
    )


@respx.mock
async def test_empty_retrieval_short_circuits_llm_call(test_settings: Settings):
    llm_route = respx.post("http://mock-vllm:8001/v1/chat/completions")

    empty_retrieval = RetrievalResult(
        query="Quel est le taux d'imposition des cryptomonnaies ?",
        mode=RetrievalMode.HYBRID_RERANK,
        chunks=[],
        filtered_out_count=5,
        latency_ms=18.5,
    )

    async with IndustrialInferenceClient(test_settings) as client:
        generator = GroundedRAGGenerator(inference_client=client, settings=test_settings)
        response = await generator.generate(
            question=empty_retrieval.query,
            retrieval_result=empty_retrieval,
        )

    assert llm_route.call_count == 0
    assert response.confidence_status == ConfidenceStatus.INSUFFICIENT_CONTEXT
    assert response.answer == INSUFFICIENT_CONTEXT_MESSAGE
    assert response.citations == []


@respx.mock
async def test_valid_citation_is_verified_and_enriched(test_settings: Settings):
    chunk = _sample_chunk()
    llm_payload = {
        "confidence_status": "answered",
        "answer": "Le délai légal après mise en demeure est de 30 jours.",
        "citations": [
            {
                "chunk_id": chunk.chunk_id,
                "quote": (
                    "mise en demeure des organes compétents non suivie d'effet "
                    "dans le délai de trente (30) jours"
                ),
            }
        ],
    }

    respx.post("http://mock-vllm:8001/v1/chat/completions").mock(
        return_value=httpx.Response(
            200,
            json={
                "choices": [{"message": {"content": json.dumps(llm_payload)}}],
            },
        )
    )

    retrieval = RetrievalResult(
        query="Quel est le délai de mise en demeure pour l'action sociale ?",
        mode=RetrievalMode.HYBRID_RERANK,
        chunks=[chunk],
        latency_ms=25.0,
    )

    async with IndustrialInferenceClient(test_settings) as client:
        generator = GroundedRAGGenerator(inference_client=client, settings=test_settings)
        response = await generator.generate(question=retrieval.query, retrieval_result=retrieval)

    assert response.confidence_status == ConfidenceStatus.ANSWERED
    assert len(response.citations) == 1
    assert response.citations[0].doc_name == "AUSCGIE-2014_fr.pdf"
    assert response.citations[0].page_number == 37
    assert response.citations[0].article_ref == "Article 167"
    assert response.rejected_citations_count == 0


@respx.mock
async def test_hallucinated_citation_triggers_fail_safe_refusal(test_settings: Settings):
    chunk = _sample_chunk()
    hallucinated_payload = {
        "confidence_status": "answered",
        "answer": "Le délai est de 90 jours selon l'article 999.",
        "citations": [
            {
                "chunk_id": "99999999-0000-0000-0000-000000000000",
                "quote": "Le délai de prescription est fixé à quatre-vingt-dix jours.",
            },
            {
                "chunk_id": chunk.chunk_id,
                "quote": "Une amende pénale de dix millions de francs CFA est applicable.",
            },
        ],
    }

    respx.post("http://mock-vllm:8001/v1/chat/completions").mock(
        return_value=httpx.Response(
            200,
            json={
                "choices": [{"message": {"content": json.dumps(hallucinated_payload)}}],
            },
        )
    )

    retrieval = RetrievalResult(
        query="Quelle est l'amende pénale prévue ?",
        mode=RetrievalMode.HYBRID_RERANK,
        chunks=[chunk],
        latency_ms=22.0,
    )

    async with IndustrialInferenceClient(test_settings) as client:
        generator = GroundedRAGGenerator(inference_client=client, settings=test_settings)
        response = await generator.generate(question=retrieval.query, retrieval_result=retrieval)

    assert response.confidence_status == ConfidenceStatus.INSUFFICIENT_CONTEXT
    assert response.answer == INSUFFICIENT_CONTEXT_MESSAGE
    assert response.citations == []
    assert response.rejected_citations_count == 2
