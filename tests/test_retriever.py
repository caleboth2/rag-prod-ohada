import json
from dataclasses import dataclass

import httpx
import numpy as np
import pytest
import respx
from qdrant_client import AsyncQdrantClient

from src.core.config import Settings
from src.core.inference import IndustrialInferenceClient
from src.ingestion.models import DocumentChunk
from src.retrieval.retriever import HybridRerankRetriever, RetrievalMode
from src.retrieval.vector_store import OhadaVectorStore


@dataclass
class _FakeSparseEmbedding:
    indices: np.ndarray
    values: np.ndarray


class FakeSparseEmbedder:
    """Encodeur lexical déterministe léger pour tests CI sans téléchargement ONNX."""

    def embed(self, texts: list[str]):
        for text in texts:
            tokens = set(text.lower().split())
            indices = np.array(sorted({abs(hash(tok)) % 10000 for tok in tokens}), dtype=np.int64)
            values = np.ones(len(indices), dtype=np.float32)
            yield _FakeSparseEmbedding(indices=indices, values=values)


@pytest.fixture
def test_settings() -> Settings:
    return Settings(
        qdrant_url="http://localhost:6333",
        qdrant_collection="test_ohada_retriever",
        llm_base_url="http://mock-vllm:8001/v1",
        llm_api_key="test-key",
        llm_model="Qwen/Qwen2.5-14B-Instruct",
        embedding_base_url="http://mock-tei-embed:8002/v1",
        embedding_api_key="test-key",
        embedding_model="BAAI/bge-m3",
        embedding_dimensions=4,
        reranker_base_url="http://mock-tei-rerank:8003/rerank",
        reranker_api_key="test-key",
        reranker_model="BAAI/bge-reranker-v2-m3",
        retrieval_prefetch_limit=10,
        retrieval_rrf_limit=10,
        rerank_top_n=2,
        rerank_score_threshold=0.30,
    )


def _mock_embeddings(request: httpx.Request) -> httpx.Response:
    payload = json.loads(request.content)
    data = [
        {"object": "embedding", "index": idx, "embedding": [0.5, 0.5, 0.0, 0.0]}
        for idx, _ in enumerate(payload["input"])
    ]
    return httpx.Response(200, json={"object": "list", "data": data, "model": "BAAI/bge-m3"})


@respx.mock
async def test_hybrid_rerank_promotes_exact_article_and_filters_noise(test_settings: Settings):
    respx.post("http://mock-tei-embed:8002/v1/embeddings").mock(side_effect=_mock_embeddings)

    def _mock_rerank(request: httpx.Request) -> httpx.Response:
        payload = json.loads(request.content)
        assert "documents" not in payload
        assert payload.get("truncate") is True
        docs: list[str] = payload["texts"]
        results = []
        for idx, doc in enumerate(docs):
            score = 0.92 if "trente (30) jours" in doc else 0.10
            results.append({"index": idx, "score": score})
        return httpx.Response(200, json=results)

    respx.post("http://mock-tei-rerank:8003/rerank").mock(side_effect=_mock_rerank)

    chunks = [
        DocumentChunk.create(
            doc_name="AUSCGIE-2014_fr.pdf",
            page_number=36,
            section_title="Action individuelle",
            article_ref="Article 164",
            raw_text=(
                "L'action individuelle se prescrit par trois ans à compter du fait dommageable."
            ),
            chunk_index=0,
        ),
        DocumentChunk.create(
            doc_name="AUSCGIE-2014_fr.pdf",
            page_number=37,
            section_title="Action sociale",
            article_ref="Article 167",
            raw_text=(
                "Les associés peuvent intenter l'action sociale après une mise en demeure "
                "non suivie d'effet dans le délai de trente (30) jours."
            ),
            chunk_index=1,
        ),
    ]

    async with IndustrialInferenceClient(test_settings) as inference_client:
        store = OhadaVectorStore(
            settings=test_settings,
            inference_client=inference_client,
            qdrant_client=AsyncQdrantClient(":memory:"),
            sparse_embedder=FakeSparseEmbedder(),
        )
        await store.ensure_collection(vector_size=4)
        await store.upsert_chunks(chunks, batch_size=2)

        retriever = HybridRerankRetriever(
            vector_store=store,
            inference_client=inference_client,
            settings=test_settings,
        )

        result = await retriever.retrieve(
            query="Quel est le délai de mise en demeure pour l'action sociale ?",
            mode=RetrievalMode.HYBRID_RERANK,
        )

        assert len(result.chunks) == 1
        assert result.filtered_out_count == 1
        assert result.chunks[0].article_ref == "Article 167"
        assert result.chunks[0].page_number == 37
        assert result.chunks[0].rerank_score == pytest.approx(0.92)

        await store.close()


@respx.mock
async def test_out_of_scope_query_returns_empty_chunks_below_threshold(test_settings: Settings):
    respx.post("http://mock-tei-embed:8002/v1/embeddings").mock(side_effect=_mock_embeddings)

    def _mock_low_rerank(request: httpx.Request) -> httpx.Response:
        payload = json.loads(request.content)
        assert "documents" not in payload
        assert payload.get("truncate") is True
        assert "documents" not in payload
        results = [{"index": idx, "score": 0.04} for idx in range(len(payload["texts"]))]
        return httpx.Response(200, json=results)

    respx.post("http://mock-tei-rerank:8003/rerank").mock(side_effect=_mock_low_rerank)

    chunks = [
        DocumentChunk.create(
            doc_name="AUSCGIE-2014_fr.pdf",
            page_number=10,
            section_title="Constitution",
            article_ref="Article 10",
            raw_text="Les statuts sont établis par acte notarié ou par acte sous seing privé.",
            chunk_index=0,
        )
    ]

    async with IndustrialInferenceClient(test_settings) as inference_client:
        store = OhadaVectorStore(
            settings=test_settings,
            inference_client=inference_client,
            qdrant_client=AsyncQdrantClient(":memory:"),
            sparse_embedder=FakeSparseEmbedder(),
        )
        await store.ensure_collection(vector_size=4)
        await store.upsert_chunks(chunks, batch_size=2)

        retriever = HybridRerankRetriever(
            vector_store=store,
            inference_client=inference_client,
            settings=test_settings,
        )

        result = await retriever.retrieve(
            query="Quel est le taux d'imposition sur les cryptomonnaies au Cameroun ?",
            mode=RetrievalMode.HYBRID_RERANK,
        )

        assert result.chunks == []
        assert result.filtered_out_count == 1

        await store.close()
