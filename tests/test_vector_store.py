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
        qdrant_collection="test_ohada_hybrid",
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
    )


@respx.mock
async def test_ohada_vector_store_upsert_idempotency_and_search(test_settings: Settings):
    def _mock_embed_handler(request: httpx.Request) -> httpx.Response:
        payload = json.loads(request.content)
        data = []
        for idx, text in enumerate(payload["input"]):
            vec = [0.9, 0.1, 0.0, 0.0] if "prescri" in text.lower() else [0.0, 0.1, 0.9, 0.0]
            data.append({"object": "embedding", "index": idx, "embedding": vec})
        return httpx.Response(200, json={"object": "list", "data": data, "model": "BAAI/bge-m3"})

    embed_route = respx.post("http://mock-tei-embed:8002/v1/embeddings").mock(
        side_effect=_mock_embed_handler
    )

    chunks = [
        DocumentChunk.create(
            doc_name="AUSCGIE-2014_fr.pdf",
            page_number=37,
            section_title="Action individuelle",
            article_ref="Article 164",
            raw_text=(
                "L'action individuelle se prescrit par trois ans à compter du fait dommageable."
            ),
            chunk_index=0,
        ),
        DocumentChunk.create(
            doc_name="AUDCIF-2017_fr.pdf",
            page_number=15,
            section_title="Immobilisations",
            article_ref="Article 38",
            raw_text=(
                "La durée d'utilité d'une immobilisation corporelle est révisée périodiquement."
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

        # 1er upsert : insère 2 points et appelle /v1/embeddings 1 fois
        inserted_1 = await store.upsert_chunks(chunks, batch_size=2, skip_existing=True)
        assert inserted_1 == 2
        assert embed_route.call_count == 1

        # 2e upsert identique : skip_existing=True ignore les 2 points sans appel API
        inserted_2 = await store.upsert_chunks(chunks, batch_size=2, skip_existing=True)
        assert inserted_2 == 0
        assert embed_route.call_count == 1
        assert await store.count_points() == 2

        # Recherche Dense pure
        dense_res = await store.search_dense("délai de prescription action", limit=1)
        assert len(dense_res) == 1
        assert dense_res[0].payload["article_ref"] == "Article 164"

        # Recherche Sparse BM25 pure avec filtre sur document
        sparse_res = await store.search_sparse(
            "immobilisation corporelle",
            limit=1,
            doc_filter="AUDCIF-2017_fr.pdf",
        )
        assert len(sparse_res) == 1
        assert sparse_res[0].payload["page_number"] == 15

        # Recherche Hybride RRF
        hybrid_res = await store.search_hybrid_rrf(
            "prescription action individuelle",
            limit=2,
            prefetch_limit=2,
        )
        assert len(hybrid_res) == 2

        await store.close()
