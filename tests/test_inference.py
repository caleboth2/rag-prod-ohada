import json

import httpx
import pytest
import respx
from pydantic import BaseModel

from src.core.config import Settings
from src.core.inference import IndustrialInferenceClient


class MockCitationResponse(BaseModel):
    answer: str
    page: int
    is_answerable: bool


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


@respx.mock
async def test_embed_texts_preserves_order(test_settings: Settings):
    # Simule un serveur renvoyant les embeddings dans le désordre (index 1 puis 0)
    respx.post("http://mock-tei-embed:8002/v1/embeddings").mock(
        return_value=httpx.Response(
            200,
            json={
                "object": "list",
                "data": [
                    {"object": "embedding", "index": 1, "embedding": [0.9, 0.8]},
                    {"object": "embedding", "index": 0, "embedding": [0.1, 0.2]},
                ],
                "model": "BAAI/bge-m3",
            },
        )
    )

    async with IndustrialInferenceClient(test_settings) as client:
        vectors = await client.embed_texts(["Premier texte", "Second texte"])

    assert vectors == [[0.1, 0.2], [0.9, 0.8]]


@respx.mock
async def test_generate_structured_uses_response_format_without_guided_json(
    test_settings: Settings,
):
    expected_payload = {
        "answer": "Le délai de prescription est de 5 ans.",
        "page": 42,
        "is_answerable": True,
    }

    route = respx.post("http://mock-vllm:8001/v1/chat/completions").mock(
        return_value=httpx.Response(
            200,
            json={
                "id": "chatcmpl-123",
                "object": "chat.completion",
                "choices": [
                    {
                        "index": 0,
                        "message": {
                            "role": "assistant",
                            "content": json.dumps(expected_payload),
                        },
                        "finish_reason": "stop",
                    }
                ],
            },
        )
    )

    async with IndustrialInferenceClient(test_settings) as client:
        result = await client.generate_structured(
            system_prompt="Tu es un assistant juridique.",
            user_prompt="Quel est le délai de prescription ?",
            response_schema=MockCitationResponse,
        )

    sent_body = json.loads(route.calls.last.request.content)
    assert "guided_json" not in sent_body
    assert sent_body["response_format"]["type"] == "json_schema"
    assert sent_body["response_format"]["json_schema"]["name"] == "MockCitationResponse"
    assert sent_body["response_format"]["json_schema"]["strict"] is True
    assert result.page == 42
    assert result.is_answerable is True


@respx.mock
async def test_rerank_supports_hf_tei_and_vllm_formats(test_settings: Settings):
    # Test 1 : Contrat Hugging Face TEI (requête 'texts', réponse liste directe)
    tei_route = respx.post("http://mock-tei-rerank:8003/rerank").mock(
        return_value=httpx.Response(
            200,
            json=[
                {"index": 2, "score": 0.94},
                {"index": 0, "score": 0.41},
            ],
        )
    )

    async with IndustrialInferenceClient(test_settings) as client:
        results_tei = await client.rerank("article 309", ["doc0", "doc1", "doc2"], top_n=2)

    tei_body = json.loads(tei_route.calls.last.request.content)
    assert tei_body == {
        "query": "article 309",
        "texts": ["doc0", "doc1", "doc2"],
        "truncate": True,
    }
    assert results_tei[0].index == 2
    assert results_tei[0].score == pytest.approx(0.94)

    # Test 2 : Contrat vLLM / Cohere / Jina (requête 'documents', réponse {"results": [...]})
    vllm_settings = test_settings.model_copy(
        update={
            "reranker_base_url": "http://mock-vllm-rerank:8003/rerank",
            "reranker_provider": "standard",
        }
    )
    vllm_route = respx.post("http://mock-vllm-rerank:8003/rerank").mock(
        return_value=httpx.Response(
            200,
            json={
                "results": [
                    {"index": 1, "relevance_score": 0.88},
                    {"index": 0, "relevance_score": 0.12},
                ]
            },
        )
    )

    async with IndustrialInferenceClient(vllm_settings) as client:
        results_vllm = await client.rerank("article 309", ["doc0", "doc1"], top_n=2)

    vllm_body = json.loads(vllm_route.calls.last.request.content)
    assert vllm_body == {
        "model": "BAAI/bge-reranker-v2-m3",
        "query": "article 309",
        "documents": ["doc0", "doc1"],
        "top_n": 2,
    }
    assert results_vllm[0].index == 1
    assert results_vllm[0].score == pytest.approx(0.88)
